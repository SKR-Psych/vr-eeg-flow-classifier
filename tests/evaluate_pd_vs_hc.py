import os
import sys
import glob
import time
import warnings
import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.loader import load_bids_data
from src.eegnet import (
    EEGNet,
    MS_SE_EEGNet,
    EEGMoEClassifier,
    compute_eeg_signal_quality_features
)
from src.classifier import generate_synthetic_eeg_artifacts


def get_common_channel_mapping(
    vr_bids_root: str = "data/ds003846",
    pd_bids_root: str = "data/ds007526_pd_test"
) -> tuple:
    """
    Finds the exact intersection of 10-20 EEG channels between ds003846 (VR Reach-to-Touch)
    and ds007526 (PD Resting & Walking) so both datasets share identical electrode topography.
    """
    raw_vr = load_bids_data("02", "Visual", vr_bids_root)
    raw_vr.pick(picks="eeg")
    vr_chs = list(raw_vr.ch_names)

    sample_pd_file = sorted(glob.glob(os.path.join(pd_bids_root, "sub-*", "eeg", "*task-rest*.set")))[0]
    raw_pd = mne.io.read_raw_eeglab(sample_pd_file, preload=False, verbose=False)
    pd_chs = set(raw_pd.ch_names)

    common_chs = [ch for ch in vr_chs if ch in pd_chs]
    vr_indices = [vr_chs.index(ch) for ch in common_chs]
    return common_chs, vr_indices


def extract_pd_windows(
    set_path: str,
    common_chs: list,
    target_sfreq: float = 500.0,
    window_samples: int = 351,
    n_windows: int = 40
) -> torch.Tensor:
    """
    Loads a ds007526 EEGLAB .set recording, picks the 51 common 10-20 channels in exact order,
    applies zero-phase 0.5-45 Hz Butterworth IIR filtering, resamples 250 Hz -> 500 Hz,
    and extracts n_windows non-overlapping 700ms (351-sample) epochs in microvolts (uV).
    """
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    raw.pick(common_chs)
    raw.reorder_channels(common_chs)

    # Zero-phase 0.5 - 45.0 Hz bandpass (matching src/preprocessing.py)
    raw.filter(
        l_freq=0.5,
        h_freq=45.0,
        method="iir",
        iir_params=dict(order=4, ftype="butter"),
        phase="zero",
        verbose=False
    )

    if abs(raw.info["sfreq"] - target_sfreq) > 1e-3:
        raw.resample(target_sfreq, verbose=False)

    data_uv = raw.get_data(units="uV")  # (C, T_total)
    total_samples = data_uv.shape[1]

    # Skip first and last 5 seconds to avoid filter/boundary edge transients
    margin = int(5.0 * target_sfreq)
    usable_start = min(margin, total_samples // 6)
    usable_end = max(total_samples - margin, total_samples - usable_start)
    usable_len = usable_end - usable_start

    max_possible = usable_len // window_samples
    k = min(n_windows, max_possible)
    if k <= 0:
        return None

    starts = np.linspace(usable_start, usable_end - window_samples, num=k, dtype=int)
    epochs = np.stack([data_uv[:, s:s + window_samples] for s in starts], axis=0)  # (K, C, T)
    return torch.tensor(epochs, dtype=torch.float32).unsqueeze(1)  # (K, 1, C, T)


def load_all_pd_test_data(
    pd_bids_root: str,
    common_chs: list,
    window_samples: int = 351,
    n_windows: int = 40
) -> tuple:
    """
    Loads and preprocesses all 20 downloaded subjects (10 HC, 10 PD) across task-rest and task-walk.
    Each subject's recordings are standardized using that subject's own task-rest baseline mean/std
    (matching realistic closed-loop VR calibration), while also keeping raw microvolt RMS stats.
    """
    df_meta = pd.read_csv(os.path.join(pd_bids_root, "participants.tsv"), sep="\t")
    subs = sorted([os.path.basename(d) for d in glob.glob(os.path.join(pd_bids_root, "sub-*")) if os.path.isdir(d)])

    recordings = []
    pools = {"HC_rest": [], "HC_walk": [], "PD_rest": [], "PD_walk": []}

    print(f"[*] Loading & preprocessing {len(subs)} subjects from {pd_bids_root} ({len(common_chs)} common channels)...", flush=True)
    for sub in subs:
        meta_row = df_meta.loc[df_meta["participant_id"] == sub].iloc[0]
        group = str(meta_row["group"])
        updrs3 = float(meta_row["updrs_part_iii"]) if pd.notna(meta_row["updrs_part_iii"]) else np.nan
        td_score = float(meta_row["td_score"]) if pd.notna(meta_row["td_score"]) else np.nan
        pigd_score = float(meta_row["pigd_score"]) if pd.notna(meta_row["pigd_score"]) else np.nan
        age = float(meta_row["age"]) if pd.notna(meta_row["age"]) else np.nan

        rest_files = glob.glob(os.path.join(pd_bids_root, sub, "eeg", "*task-rest*.set"))
        walk_files = glob.glob(os.path.join(pd_bids_root, sub, "eeg", "*task-walk*.set"))

        if not rest_files:
            continue

        X_rest_uv = extract_pd_windows(rest_files[0], common_chs, window_samples=window_samples, n_windows=n_windows)
        if X_rest_uv is None:
            continue

        # Baseline calibration mean & std from calm sitting rest (shape: 1, 1, C, 1)
        rest_mean = X_rest_uv.mean(dim=(0, 3), keepdim=True)
        rest_std = X_rest_uv.std(dim=(0, 3), keepdim=True) + 1e-6

        X_rest_norm = (X_rest_uv - rest_mean) / rest_std
        pools[f"{group}_rest"].append(X_rest_norm)
        recordings.append({
            "subject_id": sub,
            "group": group,
            "task": "rest",
            "updrs_part_iii": updrs3,
            "td_score": td_score,
            "pigd_score": pigd_score,
            "age": age,
            "raw_rms_uv": float(torch.sqrt(torch.mean(X_rest_uv ** 2)).item()),
            "X_norm": X_rest_norm
        })

        if walk_files:
            X_walk_uv = extract_pd_windows(walk_files[0], common_chs, window_samples=window_samples, n_windows=n_windows)
            if X_walk_uv is not None:
                # Normalize walk relative to subject's calm resting calibration
                X_walk_norm = (X_walk_uv - rest_mean) / rest_std
                pools[f"{group}_walk"].append(X_walk_norm)
                recordings.append({
                    "subject_id": sub,
                    "group": group,
                    "task": "walk",
                    "updrs_part_iii": updrs3,
                    "td_score": td_score,
                    "pigd_score": pigd_score,
                    "age": age,
                    "raw_rms_uv": float(torch.sqrt(torch.mean(X_walk_uv ** 2)).item()),
                    "X_norm": X_walk_norm
                })

    pooled_tensors = {k: torch.cat(v, dim=0) for k, v in pools.items() if len(v) > 0}
    print(f"[+] Loaded {len(recordings)} recordings across {len(subs)} subjects:", flush=True)
    for k, v in pooled_tensors.items():
        print(f"    - {k:<8}: {v.shape[0]} windows of shape {tuple(v.shape[1:])}", flush=True)
    return recordings, pooled_tensors


def train_models_on_common_channels(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: np.ndarray,
    max_epochs_single: int = 25,
    max_epochs_moe: int = 18,
    batch_size: int = 64,
    seed: int = 42
) -> tuple:
    """
    Trains Vanilla EEGNet, Artifact-Augmented MS-SE-EEGNet, and Bidirectional EEGMoEClassifier
    on the 51 common 10-20 channels.
    """
    _, _, channels, samples = X_train.shape
    device = torch.device("cpu")

    n_0 = (y_train == 0).sum().item()
    n_1 = (y_train == 1).sum().item()
    w0 = len(y_train) / (2.0 * max(n_0, 1))
    w1 = len(y_train) / (2.0 * max(n_1, 1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed)
    X_train_noisy_bank, _ = generate_synthetic_eeg_artifacts(
        X_train, artifact_mode="mixed", severity=1.05, rng=rng
    )

    def _fit_single(model, augment=False):
        torch.manual_seed(seed)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        opt = optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-3)
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
        ds = TensorDataset(X_train, X_train_noisy_bank, y_train)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        best_acc, best_state = -1.0, None
        for _ in range(max_epochs_single):
            model.train()
            for bx_c, bx_n, by in loader:
                if augment:
                    half = len(bx_c) // 2
                    scale = 0.80 + 0.45 * torch.rand(len(bx_c) - half, 1, 1, 1)
                    bx = torch.cat([bx_c[:half], bx_c[half:] + scale * (bx_n[half:] - bx_c[half:])], dim=0)
                else:
                    bx = bx_c
                opt.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                preds = torch.argmax(model(X_val), dim=1).numpy()
                acc = balanced_accuracy_score(y_val, preds)
                if acc >= best_acc or best_state is None:
                    best_acc = acc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                sched.step(acc)
        model.load_state_dict(best_state)
        model.eval()
        return model

    eegnet = _fit_single(EEGNet(n_classes=2, channels=channels, samples=samples, dropout_rate=0.25), augment=False)
    msse = _fit_single(MS_SE_EEGNet(n_classes=2, channels=channels, samples=samples, dropout_rate=0.25), augment=True)

    # Joint MoE warm-started from both experts + calibrated gate
    torch.manual_seed(seed)
    moe = EEGMoEClassifier(n_classes=2, channels=channels, samples=samples, dropout_rate=0.25).to(device)
    moe.expert_eegnet.load_state_dict(eegnet.state_dict())
    moe.expert_msse.load_state_dict(msse.state_dict())

    with torch.no_grad():
        f_clean = compute_eeg_signal_quality_features(X_train)
        f_noisy = compute_eeg_signal_quality_features(X_train_noisy_bank)
        f_all = torch.cat([f_clean, f_noisy], dim=0)
        moe.gate_feat_mean.copy_(f_all.mean(dim=0, keepdim=True))
        moe.gate_feat_std.copy_(f_all.std(dim=0, keepdim=True) + 1e-5)

    task_crit = nn.CrossEntropyLoss(weight=class_weights)
    gate_crit = nn.CrossEntropyLoss()
    opt = optim.Adam([
        {"params": moe.expert_eegnet.parameters(), "lr": 5e-4},
        {"params": moe.expert_msse.parameters(), "lr": 5e-4},
        {"params": moe.gate.parameters(), "lr": 3e-3},
        {"params": [moe.log_temp_eegnet, moe.log_temp_msse], "lr": 5e-3}
    ], weight_decay=1e-3)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    ds = TensorDataset(X_train, X_train_noisy_bank, y_train)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    X_val_noisy, _ = generate_synthetic_eeg_artifacts(X_val, artifact_mode="mixed", severity=1.0, rng=np.random.default_rng(seed + 77))

    best_score, best_state = -1.0, None
    for _ in range(max_epochs_moe):
        moe.train()
        for bx_c, bx_nb, by in loader:
            bsz = bx_c.size(0)
            scale = 0.80 + 0.45 * torch.rand(bsz, 1, 1, 1)
            bx_n = bx_c + scale * (bx_nb - bx_c)
            opt.zero_grad()
            logits_all, info_all = moe(torch.cat([bx_c, bx_n], dim=0), return_gate_info=True)
            loss_mix = 0.5 * (task_crit(logits_all[:bsz], by) + task_crit(logits_all[bsz:], by))
            loss_exp = 0.5 * (
                task_crit(info_all["logits_eegnet"][:bsz], by)
                + 0.65 * task_crit(info_all["logits_msse"][bsz:], by)
                + 0.35 * task_crit(info_all["logits_msse"][:bsz], by)
            )
            gate_y = torch.cat([torch.zeros(bsz, dtype=torch.long), torch.ones(bsz, dtype=torch.long)], dim=0)
            loss_gate = gate_crit(info_all["gate_logits"], gate_y)
            loss_align = F.mse_loss(info_all["probs_eegnet"][:bsz], info_all["probs_msse"][:bsz])
            loss = loss_mix + loss_exp + 0.5 * loss_gate + 1.2 * loss_align
            loss.backward()
            opt.step()

        moe.eval()
        with torch.no_grad():
            _, ivc = moe(X_val, return_gate_info=True)
            _, ivn = moe(X_val_noisy, return_gate_info=True)
            ac = balanced_accuracy_score(y_val, np.argmax(ivc["combined_probs"].numpy(), axis=1))
            an = balanced_accuracy_score(y_val, np.argmax(ivn["combined_probs"].numpy(), axis=1))
            ga = 0.5 * (
                float((ivc["selected_expert"] == 0).float().mean().item())
                + float((ivn["selected_expert"] == 1).float().mean().item())
            )
            sc = 0.50 * ac + 0.35 * an + 0.15 * ga
            if sc >= best_score or best_state is None:
                best_score = sc
                best_state = {k: v.clone() for k, v in moe.state_dict().items()}
            sched.step(sc)

    moe.load_state_dict(best_state)
    moe.eval()
    return eegnet, msse, moe


def mix_real_clinical_background(
    X_vr_clean: torch.Tensor,
    clinical_pool: torch.Tensor,
    mix_weight: float = 0.55,
    seed: int = 42
) -> torch.Tensor:
    """
    Superimposes real clinical EEG segments (from ds007526 HC/PD rest or walk) onto held-out
    ds003846 VR-EEG epochs (which have known Flow/Disrupted ground truth) to test Flow detection
    accuracy under real Parkinson's disease & walking EEG background dynamics.
    """
    rng = np.random.default_rng(seed)
    n_trials = len(X_vr_clean)
    idx = rng.integers(0, len(clinical_pool), size=n_trials)
    bg = clinical_pool[idx]
    return X_vr_clean + mix_weight * bg


def eval_models_on_condition(
    eegnet: nn.Module,
    msse: nn.Module,
    moe: EEGMoEClassifier,
    X: torch.Tensor,
    y: np.ndarray
) -> dict:
    with torch.no_grad():
        p_eeg = F.softmax(eegnet(X), dim=-1)[:, 1].numpy()
        p_msse = F.softmax(msse(X), dim=-1)[:, 1].numpy()
        _, info = moe(X, return_gate_info=True)
        p_moe = info["combined_probs"][:, 1].numpy()
        g_msse = info["g_msse"].numpy()
        route_msse = float((info["selected_expert"] == 1).float().mean().item())
        uncal_drift = float(np.mean(np.abs(p_eeg - p_msse)))
        cal_drift = float(torch.abs(info["probs_eegnet"][:, 1] - info["probs_msse"][:, 1]).mean().item())

    return {
        "eegnet_bal_acc": balanced_accuracy_score(y, (p_eeg >= 0.5).astype(int)),
        "msse_bal_acc": balanced_accuracy_score(y, (p_msse >= 0.5).astype(int)),
        "moe_bal_acc": balanced_accuracy_score(y, (p_moe >= 0.5).astype(int)),
        "eegnet_f1": f1_score(y, (p_eeg >= 0.5).astype(int), zero_division=0),
        "msse_f1": f1_score(y, (p_msse >= 0.5).astype(int), zero_division=0),
        "moe_f1": f1_score(y, (p_moe >= 0.5).astype(int), zero_division=0),
        "eegnet_auc": roc_auc_score(y, p_eeg) if len(np.unique(y)) > 1 else 0.5,
        "msse_auc": roc_auc_score(y, p_msse) if len(np.unique(y)) > 1 else 0.5,
        "moe_auc": roc_auc_score(y, p_moe) if len(np.unique(y)) > 1 else 0.5,
        "moe_mean_g_msse": float(np.mean(g_msse)),
        "moe_route_msse_pct": route_msse,
        "uncal_prob_drift": uncal_drift,
        "cal_moe_prob_drift": cal_drift
    }


def main():
    t_start = time.time()
    vr_bids_root = "data/ds003846"
    vr_deriv_dir = os.path.join(vr_bids_root, "derivatives")
    pd_bids_root = "data/ds007526_pd_test"
    pd_deriv_dir = os.path.join(pd_bids_root, "derivatives")
    os.makedirs(pd_deriv_dir, exist_ok=True)

    print("=" * 90, flush=True)
    print("PARKINSON'S DISEASE (ds007526) vs. HEALTHY CONTROLS & VR-FLOW (ds003846) EVALUATION", flush=True)
    print("=" * 90, flush=True)

    # 1. Exact 51-channel 10-20 montage alignment
    common_chs, vr_indices = get_common_channel_mapping(vr_bids_root, pd_bids_root)
    print(f"[+] Aligned {len(common_chs)} exact common 10-20 EEG channels between ds003846 and ds007526.", flush=True)

    # 2. Load & preprocess 10 HC + 10 PD subjects from ds007526_pd_test
    pd_recordings, pd_pools = load_all_pd_test_data(pd_bids_root, common_chs, window_samples=351, n_windows=40)

    # 3. Load cached ds003846 subjects (sub-02 to sub-06), slice to 51 common channels
    vr_subjects = ["sub-02", "sub-03", "sub-04", "sub-05", "sub-06"]
    pooled_X_tr, pooled_y_tr, pooled_X_va, pooled_y_va = [], [], [], []
    per_sub_eval_rows = []
    stream_metrics = []

    print("\n" + "=" * 90, flush=True)
    print("EXPERIMENT 1: FLOW DETECTION UNDER REAL PD vs. HC EEG (5 VR Subjects x 5 Conditions)", flush=True)
    print("=" * 90, flush=True)

    for sub_id in vr_subjects:
        cache_path = os.path.join(vr_deriv_dir, f"{sub_id}_benchmark_epochs_cache.pt")
        if not os.path.exists(cache_path):
            continue

        cache = torch.load(cache_path, weights_only=False)
        X_raw_51 = cache["X_raw"][:, :, vr_indices, :]  # (N, 1, 51, 351)
        labels = cache["labels"]

        split_idx = int(len(labels) * 0.8)
        X_tr_raw = X_raw_51[:split_idx]
        mean = X_tr_raw.mean(dim=(0, 3), keepdim=True)
        std = X_tr_raw.std(dim=(0, 3), keepdim=True) + 1e-6

        X_tr = (X_tr_raw - mean) / std
        y_tr = torch.tensor(labels[:split_idx], dtype=torch.long)
        X_va = (X_raw_51[split_idx:] - mean) / std
        y_va = labels[split_idx:]

        pooled_X_tr.append(X_tr)
        pooled_y_tr.append(y_tr)
        pooled_X_va.append(X_va)
        pooled_y_va.append(y_va)

        t0 = time.time()
        print(f"\n---> Training 51-ch models on {sub_id} (Train={len(X_tr)}, Val={len(X_va)})...", flush=True)
        eegnet, msse, moe = train_models_on_common_channels(X_tr, y_tr, X_va, y_va, seed=42)

        conditions = {
            "Clean_VR_ds003846": X_va,
            "VR_plus_HC_Rest": mix_real_clinical_background(X_va, pd_pools["HC_rest"], mix_weight=0.55, seed=101),
            "VR_plus_HC_Walk": mix_real_clinical_background(X_va, pd_pools["HC_walk"], mix_weight=0.55, seed=102),
            "VR_plus_PD_Rest": mix_real_clinical_background(X_va, pd_pools["PD_rest"], mix_weight=0.55, seed=103),
            "VR_plus_PD_Walk": mix_real_clinical_background(X_va, pd_pools["PD_walk"], mix_weight=0.55, seed=104),
        }

        for cond_name, X_cond in conditions.items():
            m = eval_models_on_condition(eegnet, msse, moe, X_cond, y_va)
            m["subject_id"] = sub_id
            m["condition"] = cond_name
            per_sub_eval_rows.append(m)
            print(
                f"    {cond_name:<18} | EEGNet: {m['eegnet_bal_acc']:.2%} | MS-SE: {m['msse_bal_acc']:.2%} | "
                f"MoE: {m['moe_bal_acc']:.2%} (Gain vs EEGNet: {m['moe_bal_acc'] - m['eegnet_bal_acc']:+.2%}) | "
                f"Route->MS-SE: {m['moe_route_msse_pct']:.1%}",
                flush=True
            )

        # Real-Data Bidirectional Intermittent Stream: Clean -> Real PD Walk -> Clean -> Real HC Walk -> Clean
        n_v = len(X_va)
        p_len = n_v // 5
        X_stream = X_va.clone()
        phases = []
        regimes = np.zeros(n_v, dtype=int)
        rng_s = np.random.default_rng(42)
        for i in range(n_v):
            if i < p_len:
                phases.append("P1:Clean")
                regimes[i] = 0
            elif i < 2 * p_len:
                phases.append("P2:Real_PD_Walk")
                regimes[i] = 1
                bg = pd_pools["PD_walk"][rng_s.integers(0, len(pd_pools["PD_walk"]))]
                X_stream[i] = X_va[i] + 0.55 * bg
            elif i < 3 * p_len:
                phases.append("P3:Clean_Rec1")
                regimes[i] = 0
            elif i < 4 * p_len:
                phases.append("P4:Real_PD_Rest")
                regimes[i] = 1
                bg = pd_pools["PD_rest"][rng_s.integers(0, len(pd_pools["PD_rest"]))]
                X_stream[i] = X_va[i] + 0.55 * bg
            else:
                phases.append("P5:Clean_Rec2")
                regimes[i] = 0

        moe.reset_stream_state()
        g_vals, s_probs = [], []
        with torch.no_grad():
            for i in range(n_v):
                _, info = moe(X_stream[i:i + 1], update_gate_state=True, return_gate_info=True)
                g_vals.append(float(info["g_msse"].item()))
                s_probs.append(float(info["combined_probs"][0, 1].item()))
        g_arr = np.array(g_vals)
        p_arr = np.array(s_probs)
        rec_mask = np.isin(phases, ["P3:Clean_Rec1", "P5:Clean_Rec2"])
        pd_walk_mask = np.array([p == "P2:Real_PD_Walk" for p in phases])
        stream_metrics.append({
            "subject_id": sub_id,
            "stream_flow_bal_acc": balanced_accuracy_score(y_va, (p_arr >= 0.5).astype(int)),
            "pd_walk_route_msse": float((g_arr[pd_walk_mask] >= 0.5).mean()),
            "clean_recovery_eegnet": float((g_arr[rec_mask] < 0.5).mean()),
            "elapsed_s": round(time.time() - t0, 1)
        })
        print(
            f"    [Real-PD Stream]   Flow Acc: {stream_metrics[-1]['stream_flow_bal_acc']:.2%} | "
            f"PD-Walk->MS-SE: {stream_metrics[-1]['pd_walk_route_msse']:.1%} | "
            f"Post-PD Clean Recovery->EEGNet: {stream_metrics[-1]['clean_recovery_eegnet']:.1%} ({stream_metrics[-1]['elapsed_s']}s)",
            flush=True
        )

    df_flow_pd = pd.DataFrame(per_sub_eval_rows)
    df_flow_pd.to_csv(os.path.join(pd_deriv_dir, "flow_detection_under_real_pd_vs_hc.csv"), index=False)

    # 4. Experiment 2: Zero-Shot Audit on REAL ds007526 (10 HC vs 10 PD, Rest vs Walk) using Pooled Cross-Subject MoE
    print("\n" + "=" * 90, flush=True)
    print("EXPERIMENT 2: ZERO-SHOT AUDIT ON REAL ds007526 (10 HC vs. 10 PD | REST vs. WALK)", flush=True)
    print("=" * 90, flush=True)

    X_pool_tr = torch.cat(pooled_X_tr, dim=0)
    y_pool_tr = torch.cat(pooled_y_tr, dim=0)
    X_pool_va = torch.cat(pooled_X_va, dim=0)
    y_pool_va = np.concatenate(pooled_y_va)
    print(f"[*] Training pooled cross-subject 51-ch MoE on {len(X_pool_tr)} VR trials...", flush=True)
    pool_eegnet, pool_msse, pool_moe = train_models_on_common_channels(
        X_pool_tr, y_pool_tr, X_pool_va, y_pool_va, max_epochs_single=15, max_epochs_moe=12, batch_size=128, seed=42
    )

    # Evaluate pooled MoE on held-out ds003846 reference for direct comparison
    ref_ds003846 = eval_models_on_condition(pool_eegnet, pool_msse, pool_moe, X_pool_va, y_pool_va)
    with torch.no_grad():
        vr_ref_feats = compute_eeg_signal_quality_features(X_pool_va).mean(dim=0).numpy()
    print(
        f"[+] Pooled Cross-Subject ds003846 Ref: EEGNet={ref_ds003846['eegnet_bal_acc']:.2%}, "
        f"MS-SE={ref_ds003846['msse_bal_acc']:.2%}, MoE={ref_ds003846['moe_bal_acc']:.2%}, "
        f"g(MS-SE)={ref_ds003846['moe_mean_g_msse']:.3f}, Drift={ref_ds003846['cal_moe_prob_drift']:.4f}",
        flush=True
    )

    audit_rows = []
    for rec in pd_recordings:
        X_rec = rec["X_norm"]
        with torch.no_grad():
            p_eeg = F.softmax(pool_eegnet(X_rec), dim=-1)[:, 1].numpy()
            p_msse = F.softmax(pool_msse(X_rec), dim=-1)[:, 1].numpy()
            _, info = pool_moe(X_rec, return_gate_info=True)
            p_moe = info["combined_probs"][:, 1].numpy()
            g_msse = info["g_msse"].numpy()
            sig_feats = info["signal_quality_features"].mean(dim=0).numpy()
            cal_drift = float(torch.abs(info["probs_eegnet"][:, 1] - info["probs_msse"][:, 1]).mean().item())
            uncal_drift = float(np.mean(np.abs(p_eeg - p_msse)))

        audit_rows.append({
            "subject_id": rec["subject_id"],
            "group": rec["group"],
            "task": rec["task"],
            "updrs_part_iii": rec["updrs_part_iii"],
            "td_score": rec["td_score"],
            "pigd_score": rec["pigd_score"],
            "age": rec["age"],
            "raw_rms_uv": round(rec["raw_rms_uv"], 2),
            "mean_g_msse": round(float(np.mean(g_msse)), 4),
            "route_msse_pct": round(float((g_msse >= 0.5).mean()), 4),
            "mean_p_flow_moe": round(float(np.mean(p_moe)), 4),
            "std_p_flow_moe": round(float(np.std(p_moe)), 4),
            "uncal_switch_drift": round(uncal_drift, 4),
            "cal_moe_drift": round(cal_drift, 4),
            "feat_rms_jerk": round(float(sig_feats[0]), 4),
            "feat_max_ch_jerk": round(float(sig_feats[1]), 4),
            "feat_hf_emg": round(float(sig_feats[2]), 4),
            "feat_max_ptp": round(float(sig_feats[3]), 4),
            "feat_spatial_cv": round(float(sig_feats[4]), 4),
            "feat_kurtosis": round(float(sig_feats[5]), 4),
            "feat_tremor_4_12_pow": round(float(sig_feats[6]), 4),
            "feat_tremor_crest": round(float(sig_feats[7]), 4)
        })

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(os.path.join(pd_deriv_dir, "pd_vs_hc_subject_metrics.csv"), index=False)

    # Print Summaries
    print("\n--- EXPERIMENT 1 SUMMARY: FLOW DETECTION ACCURACY (5-Subject Mean) ---", flush=True)
    summary_exp1 = df_flow_pd.groupby("condition", sort=False)[[
        "eegnet_bal_acc", "msse_bal_acc", "moe_bal_acc", "moe_auc",
        "moe_route_msse_pct", "uncal_prob_drift", "cal_moe_prob_drift"
    ]].mean()
    print(summary_exp1.to_string(), flush=True)

    print("\n--- EXPERIMENT 2 SUMMARY: REAL ds007526 AUDIT (Group x Task Mean) ---", flush=True)
    summary_exp2 = df_audit.groupby(["group", "task"])[[
        "raw_rms_uv", "mean_g_msse", "route_msse_pct", "cal_moe_drift",
        "feat_rms_jerk", "feat_hf_emg", "feat_tremor_4_12_pow", "feat_tremor_crest", "feat_kurtosis"
    ]].mean()
    print(summary_exp2.to_string(), flush=True)

    # Statistical tests (PD vs HC on Walk & Rest; Walk vs Rest; Correlation with UPDRS-III / TD score)
    pd_walk = df_audit[(df_audit["group"] == "PD") & (df_audit["task"] == "walk")]
    hc_walk = df_audit[(df_audit["group"] == "HC") & (df_audit["task"] == "walk")]
    pd_rest = df_audit[(df_audit["group"] == "PD") & (df_audit["task"] == "rest")]
    hc_rest = df_audit[(df_audit["group"] == "HC") & (df_audit["task"] == "rest")]

    print("\n--- STATISTICAL COMPARISONS & CLINICAL CORRELATIONS ---", flush=True)
    for col in ["mean_g_msse", "feat_rms_jerk", "feat_hf_emg", "feat_tremor_4_12_pow", "feat_kurtosis"]:
        u_w, p_w = mannwhitneyu(pd_walk[col], hc_walk[col], alternative="two-sided")
        u_r, p_r = mannwhitneyu(pd_rest[col], hc_rest[col], alternative="two-sided")
        print(f"  {col:<22} | Walk PD={pd_walk[col].mean():.3f} vs HC={hc_walk[col].mean():.3f} (p={p_w:.4f}) | Rest PD={pd_rest[col].mean():.3f} vs HC={hc_rest[col].mean():.3f} (p={p_r:.4f})", flush=True)

    # Clinical correlations in PD walk & rest
    for task_name, sub_df in [("PD_rest", pd_rest), ("PD_walk", pd_walk)]:
        r_updrs, p_updrs = spearmanr(sub_df["updrs_part_iii"], sub_df["mean_g_msse"], nan_policy="omit")
        r_td, p_td = spearmanr(sub_df["td_score"], sub_df["feat_tremor_4_12_pow"], nan_policy="omit")
        print(f"  [{task_name}] Spearman(UPDRS-III, g_msse): r={r_updrs:+.3f} (p={p_updrs:.4f}) | Spearman(TD_score, 4-12Hz_pow): r={r_td:+.3f} (p={p_td:.4f})", flush=True)

    df_stream_sum = pd.DataFrame(stream_metrics)
    print("\n--- REAL-PD INTERMITTENT STREAM RECOVERY (5 VR Subjects) ---", flush=True)
    print(df_stream_sum.to_string(index=False), flush=True)
    print(f"Mean Stream Flow Acc: {df_stream_sum['stream_flow_bal_acc'].mean():.2%} | Mean PD-Walk->MS-SE: {df_stream_sum['pd_walk_route_msse'].mean():.1%} | Mean Clean Recovery->EEGNet: {df_stream_sum['clean_recovery_eegnet'].mean():.1%}", flush=True)
    print(f"\n[+] Total evaluation completed in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
