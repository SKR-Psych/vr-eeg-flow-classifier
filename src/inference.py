import json
import time
from dataclasses import dataclass, asdict
from typing import Optional, Union
import numpy as np
import torch

from src.eegnet import (
    EEGNet,
    MS_SE_EEGNet,
    EEGMoEClassifier,
    compute_eeg_signal_quality_features
)
from src.classifier import load_eegnet_checkpoint


SCHEMA_VERSION = "1.0"


@dataclass
class FlowPrediction:
    """
    Standardized JSON-serializable output contract for downstream VR game deterministic agents
    (Unity / Firebase Realtime DB / WebSocket / UDP / Goofi-Pipe).
    """
    schema_version: str
    timestamp: float
    flow_probability: float
    raw_flow_probability: float
    flow_state: str
    active_expert: str
    gate_weight_msse: float
    calibrated: bool
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class FlowInferenceEngine:
    """
    Production runtime wrapper for EEGNet, MS-SE-EEGNet, and Bidirectional EEGMoEClassifier.

    Provides:
    1. Locked JSON output contract (`FlowPrediction`) for downstream VR game agents.
    2. Automatic buffer orientation, cropping/padding, and channel-wise z-score standardization.
    3. Per-user / per-headset seated resting baseline calibration (`calibrate_baseline`) that
       adapts channel normalization AND shifts the MoE gate's clean reference without collapsing
       sensitivity to tremor, gait, or VR head-strap artifacts.
    4. Stateful 7-second bidirectional MoE routing + recursive Bayesian temporal smoothing.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        norm_mean: torch.Tensor,
        norm_std: torch.Tensor,
        smoothing_alpha: float = 0.6,
        flow_threshold: float = 0.5,
        sfreq: float = 500.0,
        device: Optional[torch.device] = None,
        metadata: Optional[dict] = None
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()

        self.norm_mean = norm_mean.to(self.device).clone()
        self.norm_std = norm_std.to(self.device).clone()
        self.smoothing_alpha = float(smoothing_alpha)
        self.flow_threshold = float(flow_threshold)
        self.sfreq = float(sfreq)
        self.metadata = metadata or {}

        self.expected_channels = int(getattr(self.model, "channels", self.norm_mean.shape[2]))
        self.expected_samples = int(getattr(self.model, "samples", 350))
        self.is_moe = isinstance(self.model, EEGMoEClassifier)

        # Preserve original checkpoint calibration so sessions can revert cleanly
        self._orig_norm_mean = self.norm_mean.clone()
        self._orig_norm_std = self.norm_std.clone()
        self._orig_gate_feat_mean = (
            self.model.gate_feat_mean.clone() if self.is_moe else None
        )

        self.is_calibrated = False
        self.smoothed_prob = 0.5
        self.reset_session()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        smoothing_alpha: float = 0.6,
        flow_threshold: float = 0.5,
        device: Optional[torch.device] = None
    ) -> "FlowInferenceEngine":
        """Instantiates FlowInferenceEngine directly from a calibrated .pt checkpoint."""
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, norm_mean, norm_std, meta = load_eegnet_checkpoint(checkpoint_path, device=dev)
        sfreq = float(meta.get("sfreq", 500.0))
        return cls(
            model=model,
            norm_mean=norm_mean,
            norm_std=norm_std,
            smoothing_alpha=smoothing_alpha,
            flow_threshold=flow_threshold,
            sfreq=sfreq,
            device=dev,
            metadata=meta
        )

    def reset_session(self):
        """Resets temporal smoothing and the MoE 7-second rolling context buffer."""
        self.smoothed_prob = 0.5
        if self.is_moe:
            self.model.reset_stream_state()

    def reset_calibration(self):
        """Reverts channel normalization and MoE gate reference back to original checkpoint values."""
        self.norm_mean.copy_(self._orig_norm_mean)
        self.norm_std.copy_(self._orig_norm_std)
        if self.is_moe and self._orig_gate_feat_mean is not None:
            self.model.gate_feat_mean.copy_(self._orig_gate_feat_mean)
        self.is_calibrated = False
        self.reset_session()

    def _prepare_single_window(self, eeg_window: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Formats a 2D (C, T) or (T, C) window into a 4D tensor (1, 1, C, expected_samples) in uV."""
        if isinstance(eeg_window, torch.Tensor):
            arr = eeg_window.detach().cpu().numpy()
        else:
            arr = np.asarray(eeg_window, dtype=np.float32)

        if arr.ndim == 4:
            arr = arr[0, 0]
        elif arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim != 2:
            raise ValueError(f"Expected 2D EEG window (channels, samples), got shape {arr.shape}")

        # Auto-transpose if passed as (samples, channels)
        if arr.shape[0] != self.expected_channels and arr.shape[1] == self.expected_channels:
            arr = arr.T

        if arr.shape[0] != self.expected_channels:
            raise ValueError(
                f"Channel count mismatch: expected {self.expected_channels} channels, got {arr.shape[0]}"
            )

        # Crop or edge-pad temporal dimension to expected_samples
        if arr.shape[1] > self.expected_samples:
            arr = arr[:, -self.expected_samples:]
        elif arr.shape[1] < self.expected_samples:
            pad_width = self.expected_samples - arr.shape[1]
            arr = np.pad(arr, ((0, 0), (pad_width, 0)), mode="edge")

        return torch.tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)

    def calibrate_baseline(
        self,
        rest_data: Union[np.ndarray, torch.Tensor],
        update_channel_norm: bool = True,
        update_gate_reference: bool = True
    ) -> dict:
        """
        Performs per-user / per-headset seated resting baseline calibration (e.g., 30-60s calm sitting).

        Accepts either:
        - Continuous 2D resting EEG array of shape (channels, total_samples) in microvolts (uV),
          which is automatically segmented into non-overlapping `expected_samples` windows; OR
        - Pre-segmented 3D/4D resting windows of shape (N, channels, samples) or (N, 1, channels, samples).

        For EEGMoEClassifier, applies a shift-preserving update to `gate_feat_mean` so calm sitting
        on a new headset or participant maps to the trained clean regime without erasing sensitivity
        to tremor, gait, or VR head-strap artifacts.

        Returns
        -------
        summary : dict
            Calibration diagnostics (n_windows, mean_rest_g_msse_before, mean_rest_g_msse_after).
        """
        if isinstance(rest_data, torch.Tensor):
            raw_np = rest_data.detach().cpu().numpy().astype(np.float32)
        else:
            raw_np = np.asarray(rest_data, dtype=np.float32)

        if raw_np.ndim == 2:
            if raw_np.shape[0] != self.expected_channels and raw_np.shape[1] == self.expected_channels:
                raw_np = raw_np.T
            if raw_np.shape[0] != self.expected_channels:
                raise ValueError(f"Expected {self.expected_channels} channels, got {raw_np.shape[0]}")
            n_win = raw_np.shape[1] // self.expected_samples
            if n_win < 1:
                raise ValueError(
                    f"Resting recording too short ({raw_np.shape[1]} samples); "
                    f"need at least {self.expected_samples} samples."
                )
            trimmed = raw_np[:, :n_win * self.expected_samples]
            windows = trimmed.reshape(self.expected_channels, n_win, self.expected_samples).transpose(1, 0, 2)
            X_rest = torch.tensor(windows, dtype=torch.float32, device=self.device).unsqueeze(1)
        elif raw_np.ndim == 3:
            X_rest = torch.tensor(raw_np, dtype=torch.float32, device=self.device).unsqueeze(1)
        elif raw_np.ndim == 4:
            X_rest = torch.tensor(raw_np, dtype=torch.float32, device=self.device)
        else:
            raise ValueError(f"Unsupported rest_data shape {raw_np.shape}; expected 2D, 3D, or 4D.")

        if X_rest.shape[2] != self.expected_channels:
            raise ValueError(f"Expected {self.expected_channels} channels, got {X_rest.shape[2]}")

        with torch.no_grad():
            g_before = None
            if self.is_moe:
                X_before = (X_rest - self.norm_mean) / self.norm_std
                _, info_before = self.model(X_before, update_gate_state=False, return_gate_info=True)
                g_before = float(info_before["g_msse"].mean().item())

            if update_channel_norm:
                new_mean = X_rest.mean(dim=(0, 3), keepdim=True)
                new_std = X_rest.std(dim=(0, 3), keepdim=True) + 1e-6
                self.norm_mean.copy_(new_mean)
                self.norm_std.copy_(new_std)

            X_norm = (X_rest - self.norm_mean) / self.norm_std
            g_after = None

            if self.is_moe and update_gate_reference:
                rest_sig_feats = compute_eeg_signal_quality_features(X_norm, sfreq=self.sfreq)
                new_clean_mean = rest_sig_feats.mean(dim=0, keepdim=True)

                # Determine the model's expected clean feature center from training
                if bool(self.model.has_clean_ref.item()):
                    ref_clean_mean = self.model.gate_clean_ref_mean
                else:
                    # Fallback for legacy checkpoints without gate_clean_ref_mean:
                    # clean training distribution sits ~0.75 std below the clean+noisy midpoint
                    ref_clean_mean = self._orig_gate_feat_mean - 0.75 * self.model.gate_feat_std

                shift = new_clean_mean - ref_clean_mean
                self.model.gate_feat_mean.copy_(self._orig_gate_feat_mean + shift)

                _, info_after = self.model(X_norm, update_gate_state=False, return_gate_info=True)
                g_after = float(info_after["g_msse"].mean().item())

        self.is_calibrated = True
        self.reset_session()
        return {
            "n_windows": int(X_rest.shape[0]),
            "calibrated": True,
            "mean_rest_g_msse_before": g_before,
            "mean_rest_g_msse_after": g_after
        }

    def predict_window(
        self,
        eeg_window: Union[np.ndarray, torch.Tensor],
        timestamp: Optional[float] = None,
        update_state: bool = True
    ) -> FlowPrediction:
        """
        Runs single-window real-time inference on a preprocessed EEG buffer (in uV) and returns
        a standardized FlowPrediction payload for downstream VR game agents.
        """
        t0 = time.perf_counter()
        ts = float(time.time() if timestamp is None else timestamp)

        tensor = self._prepare_single_window(eeg_window)
        tensor = (tensor - self.norm_mean) / self.norm_std

        with torch.no_grad():
            if self.is_moe:
                _, gate_info = self.model(
                    tensor,
                    update_gate_state=update_state,
                    return_gate_info=True
                )
                probs = gate_info["combined_probs"].cpu().numpy()[0]
                raw_flow_prob = float(probs[1])
                g_msse = float(gate_info["g_msse"].cpu().item())
                active_expert = "MS_SE_EEGNet" if g_msse >= 0.5 else "EEGNet"
            else:
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                raw_flow_prob = float(probs[1])
                g_msse = 1.0 if isinstance(self.model, MS_SE_EEGNet) else 0.0
                active_expert = self.model.__class__.__name__

        if update_state:
            self.smoothed_prob = (
                self.smoothing_alpha * raw_flow_prob
                + (1.0 - self.smoothing_alpha) * self.smoothed_prob
            )
            out_prob = self.smoothed_prob
        else:
            out_prob = raw_flow_prob

        flow_state = "Flow" if out_prob >= self.flow_threshold else "Disrupted"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return FlowPrediction(
            schema_version=SCHEMA_VERSION,
            timestamp=round(ts, 4),
            flow_probability=round(float(out_prob), 4),
            raw_flow_probability=round(float(raw_flow_prob), 4),
            flow_state=flow_state,
            active_expert=active_expert,
            gate_weight_msse=round(float(g_msse), 4),
            calibrated=self.is_calibrated,
            latency_ms=round(float(latency_ms), 3)
        )
