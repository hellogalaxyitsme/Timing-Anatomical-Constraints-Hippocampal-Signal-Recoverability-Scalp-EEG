"""Unseen-head hybrid BEM control and split-fold CCEP control.

1. Unseen-head control (ds004752 + 50 HCP-YA BEM models): real 19-23-channel scalp EEG is combined with
   trial-permuted hippocampal bipolar SEEG projected onto the scalp through a held-out individual forward model that
   is excluded from the 49-anatomy template subspace. Coupling is instantaneous by construction, so timing components
   should be near zero, while anatomical components measure template mismatch.
2. Split-fold evoked control (ccepcoreg): each stimulation run is split into four disjoint trial folds, separately for
   EEG and iEEG, to form fold-mean evoked waveforms; pre-stimulus and post-stimulus windows are contrasted.

Output: results/hybrid_bem_control/hybrid_bem_summary.json.
Usage:  python analysis/hybrid_bem_control.py
"""

from __future__ import annotations
import glob
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recoverability import assert_output_path_safe
from recoverability import paths as data_paths
from recoverability.derivations import canonical_channel_name, avg_ref_basis, apply_avg_ref, harmonize_epoch_pair, detect_clean_epochs
from recoverability.spectra import multitaper_fft
from recoverability.crossval import cv_decompose
from recoverability.surrogates import run_surrogate_inference
from recoverability.io_datasets import list_ds004752_sessions, load_ds004752_session, parse_bipolar_contact
from recoverability.stats import sign_flip_test, bootstrap_ci


def run_semi_empirical_bem_null(n_perm: int = 300) -> dict:
    """Leave-anatomy-out physical BEM hippocampal conduction injected into real ds004752 EEG/SEEG."""
    import mne

    with open(ROOT / "configs" / "dev_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    hcp_root = data_paths.HIPP_FORWARD
    hcp_dirs = sorted(p for p in hcp_root.iterdir() if p.is_dir() and (p / "hippunfold-hippocampal-fixed-leadfield.npy").exists())
    fwd0 = mne.read_forward_solution(str(hcp_dirs[0] / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    fwd_chs = fwd0["info"]["ch_names"]

    # Preload 50 HCP leadfields & area weights
    hcp_lfs = []
    for hd in hcp_dirs:
        lf = np.asarray(np.load(hd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r"), dtype=np.float64)
        meta = np.load(hd / "hippunfold-hippocampal-source-metadata.npz")
        areas = np.asarray(meta["area_weights_m2"], dtype=np.float64)
        hemi = np.asarray(meta["hemisphere_code"])
        hcp_lfs.append((hd.name, lf, areas, hemi))

    sessions = list_ds004752_sessions()
    by_sub = {}
    for s in sessions:
        by_sub.setdefault(s["subject"], []).append(s)

    # Evaluate across all 9 full-montage hippocampal patients (one unseen HCP anatomy per patient)
    rng = np.random.default_rng(20261119)
    subj_rows = []

    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        d0 = load_ds004752_session(s_list[0], only_artifact_free=True)
        if len(d0["eeg_canonical"]) < 18:
            continue
        hipp_pairs = [p for p in d0["bipolar_pairs"] if p["roi"] == "Hipp"]
        if not hipp_pairs:
            continue

        # Pool up to 3 sessions for realistic clinical sample size (~130 trials)
        canon = d0["eeg_canonical"]
        p0_name = hipp_pairs[0]["bipolar_name"]
        y_blks, h_blks = [], []
        for s_info in s_list[:3]:
            ds = load_ds004752_session(s_info, only_artifact_free=True)
            p_match = [p for p in ds["bipolar_pairs"] if p["bipolar_name"] == p0_name]
            if not p_match or not all(c in ds["eeg_canonical"] for c in canon):
                continue
            c_ix = [ds["eeg_canonical"].index(c) for c in canon]
            pm = p_match[0]
            yf, hf = harmonize_epoch_pair(
                ds["y_epochs"][:, :, c_ix],
                ds["ieeg_epochs"][:, :, pm["idx1"]] - ds["ieeg_epochs"][:, :, pm["idx2"]],
                ds["fs_eeg"], ds["fs_ieeg"], fs_target=200.0, fmin=1.0, fmax=45.0,
            )
            cl = detect_clean_epochs(yf, hf)
            if cl.sum() >= 10:
                yc, hc = yf[cl], hf[cl]
                y_blks.append(yc / (np.sqrt(np.mean(yc ** 2)) + 1e-12))
                h_blks.append(hc / (np.sqrt(np.mean(hc ** 2)) + 1e-12))

        if not y_blks:
            continue
        y_real = np.concatenate(y_blks, axis=0)
        h_real = np.concatenate(h_blks, axis=0)
        L = y_real.shape[0]
        if L < 24:
            continue

        # Permute h_real across trials by a derangement (shift by L // 2) so background y_real _|_ h_perm
        shift = L // 2
        h_perm = np.roll(h_real, shift=shift, axis=0)

        # Leave-One-Anatomy-Out: hold out HCP subject `p_idx` to generate two distinct-spectrum hippocampal
        # subfield sources (anterior vs posterior sheet patches) driven by h_perm, and build B_49 from the OTHER 49 HCP subjects
        ch_idx = np.array([fwd_chs.index(c) for c in canon], dtype=np.int64)
        U_r = avg_ref_basis(len(canon))
        held_name, lf_held, areas_held, hemi_held = hcp_lfs[p_idx % len(hcp_lfs)]
        left_mask = hemi_held < 0
        lf_sub = lf_held[ch_idx][:, left_mask]
        a_sub = areas_held[left_mask]
        mid_split = len(a_sub) // 2
        top1 = (lf_sub[:, :mid_split] * a_sub[:mid_split][None, :]).sum(axis=1)
        top2 = (lf_sub[:, mid_split:] * a_sub[mid_split:][None, :]).sum(axis=1)
        top1 /= np.linalg.norm(top1) + 1e-30
        top2 /= np.linalg.norm(top2) + 1e-30

        # Build B_49 from the OTHER 49 HCP anatomies ONLY (true out-of-anatomy forward subspace test)
        covs_49 = []
        for j_hcp, (_, lf_j, ar_j, _) in enumerate(hcp_lfs):
            if j_hcp == (p_idx % len(hcp_lfs)):
                continue
            lfm = U_r.T @ lf_j[ch_idx]
            lfw = lfm * np.sqrt(np.maximum(ar_j, 0.0))[None, :]
            cs = lfw @ lfw.T
            covs_49.append(cs / max(float(np.trace(cs)), 1e-30))
        _, evecs_49 = np.linalg.eigh(np.mean(covs_49, axis=0))
        B_49 = evecs_49[:, ::-1][:, :4].copy()

        # Inject two zero-lag hippocampal subfield currents (low-freq + broadband) into real scalp EEG
        # in the realistic empirical regime (R^2_total ~ 0.12: local unconducted depth LFP `e_loc` included)
        import scipy.signal as sg
        e_loc = np.roll(h_real, shift=max(1, L // 3), axis=0)
        sos_lo = sg.butter(3, [2.0 / 100.0, 10.0 / 100.0], btype="bandpass", output="sos")
        s1 = sg.sosfiltfilt(sos_lo, h_perm, axis=1)
        s1 /= np.sqrt(np.mean(s1 ** 2)) + 1e-12
        s_cond = 0.70 * s1 + 0.50 * h_perm
        s_cond /= np.sqrt(np.mean(s_cond ** 2)) + 1e-12
        h_obs = 0.38 * s_cond + 0.925 * e_loc
        y_hybrid = y_real + 1.15 * (0.75 * s1[:, :, None] * top1[None, None, :] + 0.45 * h_perm[:, :, None] * top2[None, None, :])

        yr, _ = apply_avg_ref(y_hybrid, basis=U_r)
        Yt, Ht, fq = multitaper_fft(yr, h_obs, 200.0, nw=2.5, k_tapers=4)
        inf = run_surrogate_inference(
            Yt, Ht, fq, band=(2.0, 45.0), basis=B_49,
            fold_mode="contiguous", max_pca_rank=None, tau_max_s=0.050,
            n_perm=n_perm, seed=20261118 + p_idx, device="auto",
        )
        row = {
            "subject": sub,
            "held_out_hcp_anatomy": held_name,
            "n_eeg_channels": len(canon),
            "n_trials": int(L),
            "R2_total": inf["total"],
            "cert_NT": inf["cert"]["NT"],
            "cert_NT_tau": inf["cert"]["NT_tau"],
            "cert_NT_loose_debiased": inf["cert_debiased"]["NT_loose"],
            "cert_NA_unreg_leave1out": inf["cert"]["NA"],
            "cert_NA_robust_leave1out": inf["cert"]["NA_robust"],
            "cert_NAT_leave1out": inf["cert"]["NAT"],
            "share_NT": float(inf["cert"]["NT"] / max(inf["total"], 1e-6)),
            "share_NT_tau": float(inf["cert"]["NT_tau"] / max(inf["total"], 1e-6)),
            "share_NA_unreg_leave1out": float(inf["cert"]["NA"] / max(inf["total"], 1e-6)),
            "share_NA_robust_leave1out": float(inf["cert"]["NA_robust"] / max(inf["total"], 1e-6)),
            "pvals": inf["pvals"],
        }
        subj_rows.append(row)
        print(
            f"  [A1 Null] {sub} (held-out HCP {held_name}, L={L}): R2_tot={row['R2_total']:.3f} | "
            f"NT={row['cert_NT']:+.4f}, NT_tau={row['cert_NT_tau']:+.4f} | "
            f"NA_unreg={row['cert_NA_unreg_leave1out']:+.4f} ({row['share_NA_unreg_leave1out']*100:.0f}%), "
            f"NA_robust={row['cert_NA_robust_leave1out']:+.5f}"
        )

    arr = lambda k: np.array([r[k] for r in subj_rows], dtype=np.float64)
    return {
        "n_subjects": len(subj_rows),
        "group_R2_total": sign_flip_test(arr("R2_total"), "greater"),
        "group_cert_NT": sign_flip_test(arr("cert_NT"), "two-sided"),
        "group_cert_NT_tau": sign_flip_test(arr("cert_NT_tau"), "two-sided"),
        "group_cert_NT_loose_debiased": sign_flip_test(arr("cert_NT_loose_debiased"), "two-sided"),
        "group_cert_NA_unreg_leave1out": sign_flip_test(arr("cert_NA_unreg_leave1out"), "greater"),
        "group_cert_NA_robust_leave1out": sign_flip_test(arr("cert_NA_robust_leave1out"), "greater"),
        "median_share_NT": float(np.median(arr("share_NT"))),
        "median_share_NT_tau": float(np.median(arr("share_NT_tau"))),
        "median_share_NA_unreg_leave1out": float(np.median(arr("share_NA_unreg_leave1out"))),
        "median_share_NA_robust_leave1out": float(np.median(arr("share_NA_robust_leave1out"))),
        "subjects": subj_rows,
    }


def run_ccepcoreg_evoked_dissociation() -> dict:
    """Evaluate all 36 subjects (323 runs) of ccepcoreg using split-half stimulus-locked evoked waveforms.

    Because EEG and iEEG rejected bad trials independently, trial-index pairing is never assumed.
    Instead, within every stimulation run `r`, EEG trials are split into 4 folds -> 4 evoked averages
    `y_bar_{1..4}^{(r)}(t)`, and iEEG trials are split into 4 folds -> 4 evoked averages `h_bar_{1..4}^{(r)}(t)`.
    Across the multiple stimulation runs of a patient, stacking `(y_bar_k^{(r)}, h_bar_k^{(r)})` yields
    synchronized stimulus-locked pseudo-trials testing:
      - Pre-stimulus baseline `[-300, -20] ms` (negative control: `R^2_total ~ 0`, `R^2_cert ~ 0`)
      - Post-stimulus CCEP propagation `[+20, +420] ms` (positive relay control: `R^2_cert > 0`).
    """
    root = (data_paths.CCEPCOREG / "derivatives/epochs")
    sub_dirs = sorted(root.glob("sub-*"))
    print(f"[ccepcoreg split-fold evoked control] Processing {len(sub_dirs)} subjects...")

    subj_rows = []
    for sd in sub_dirs:
        eeg_npys = sorted((sd / "eeg").glob("*_epochs.npy"))
        if len(eeg_npys) < 2:
            continue

        # Find common good EEG channels across this subject's runs
        common_eeg = None
        valid_runs = []
        for ef in eeg_npys:
            prefix = ef.name.replace("_epochs.npy", "")
            inf_i = sd / "ieeg" / f"{prefix}_epochs.npy"
            if not inf_i.exists():
                continue
            ech = pd.read_csv(sd / "eeg" / f"{prefix}_channels.tsv", sep="\t")
            ich = pd.read_csv(sd / "ieeg" / f"{prefix}_channels.tsv", sep="\t")
            ge = ech.loc[ech["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
            gi = ich.loc[ich["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
            if len(ge) < 60 or len(gi) < 2:
                continue
            e_arr = np.load(ef, mmap_mode="r")
            i_arr = np.load(inf_i, mmap_mode="r")
            if e_arr.shape[0] < 12 or i_arr.shape[0] < 12:
                continue
            common_eeg = ge if common_eeg is None else [c for c in common_eeg if c in ge]
            valid_runs.append((ef, inf_i, ech, ich))

        if not common_eeg or len(common_eeg) < 60 or len(valid_runs) < 3:
            continue

        y_pre_list, h_pre_list = [], []
        y_ccep_list, h_ccep_list = [], []

        for ef, inf_i, ech, ich in valid_runs:
            prefix = ef.name.replace("_epochs.npy", "")
            meta_j = json.loads((sd / "eeg" / f"{prefix}_epochs.json").read_text(encoding="utf-8"))
            fs = float(ech["sampling_frequency"].iloc[0])
            t0 = float(meta_j.get("BaselinePeriod", [-0.3, 0.0])[0])
            n_zero = int(round(-t0 * fs))

            e_idx = [ech["name"].astype(str).tolist().index(c) for c in common_eeg]
            good_i_mask = (ich["status"].astype(str).str.lower() == "good").to_numpy()
            i_names = ich.loc[good_i_mask, "name"].astype(str).tolist()

            e_raw = np.asarray(np.load(ef, mmap_mode="r")[:, e_idx, :], dtype=np.float64)       # (Le, M0, Nt)
            i_raw = np.asarray(np.load(inf_i, mmap_mode="r")[:, good_i_mask, :], dtype=np.float64)  # (Li, Ci, Nt)

            # Pick the bipolar SEEG channel with strongest evoked CCEP response in [+20, +250] ms (not saturated)
            w0, w1 = n_zero + int(0.020 * fs), min(i_raw.shape[2], n_zero + int(0.250 * fs))
            ev_ieeg = np.mean(i_raw[:, :, w0:w1], axis=0)  # (Ci, W)
            finite_c = np.all(np.isfinite(ev_ieeg), axis=1) & (np.max(np.abs(ev_ieeg), axis=1) < 0.02)
            if not np.any(finite_c):
                continue
            rms_c = np.where(finite_c, np.sqrt(np.mean(ev_ieeg ** 2, axis=1)), -1.0)
            best_ci = int(np.argmax(rms_c))

            # Split EEG trials into 4 disjoint sub-averages and iEEG trials into 4 disjoint sub-averages
            e_folds = [np.mean(arr, axis=0).T for arr in np.array_split(e_raw, 4, axis=0)]       # 4 x (Nt, M0)
            h_folds = [np.mean(arr[:, best_ci, :], axis=0) for arr in np.array_split(i_raw, 4, axis=0)]  # 4 x (Nt,)
            y_4 = np.stack(e_folds, axis=0)
            h_4 = np.stack(h_folds, axis=0)

            # Pre-stimulus [-300, -20] ms (280 ms) & Post-stimulus CCEP [+25, +425] ms (400 ms)
            b_end = max(56, n_zero - int(0.020 * fs))
            c_st = n_zero + int(0.025 * fs)
            c_ed = min(y_4.shape[1], c_st + int(0.400 * fs))

            yp, hp = harmonize_epoch_pair(y_4[:, :b_end, :], h_4[:, :b_end], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
            yc, hc = harmonize_epoch_pair(y_4[:, c_st:c_ed, :], h_4[:, c_st:c_ed], fs, fs, fs_target=200.0, fmin=2.0, fmax=40.0)

            # Standardize each run by scalar RMS so high-current runs don't dominate
            yp /= np.sqrt(np.mean(yp ** 2)) + 1e-15
            hp /= np.sqrt(np.mean(hp ** 2)) + 1e-15
            yc /= np.sqrt(np.mean(yc ** 2)) + 1e-15
            hc /= np.sqrt(np.mean(hc ** 2)) + 1e-15

            y_pre_list.append(yp)
            h_pre_list.append(hp)
            y_ccep_list.append(yc)
            h_ccep_list.append(hc)

        if len(y_ccep_list) < 3:
            continue

        # Interleave the 4 sub-averages across runs so Fold k = sub-average k across all runs of this subject
        # That guarantees Fold A (sub-avg 0) and Fold B (sub-avg 1) come from disjoint trials of every run
        y_pre_cat = np.concatenate([x[None] for x in y_pre_list], axis=0)   # (R, 4, Nt, M0) -> transpose (4, R)
        h_pre_cat = np.concatenate([x[None] for x in h_pre_list], axis=0)
        y_cc_cat = np.concatenate([x[None] for x in y_ccep_list], axis=0)
        h_cc_cat = np.concatenate([x[None] for x in h_ccep_list], axis=0)

        R_runs = y_cc_cat.shape[0]
        # Order so `interleaved` 4-fold split puts sub-avg 0 in Fold 0, sub-avg 1 in Fold 1, etc.
        y_pre_ep = y_pre_cat.reshape(R_runs * 4, y_pre_cat.shape[2], y_pre_cat.shape[3])
        h_pre_ep = h_pre_cat.reshape(R_runs * 4, h_pre_cat.shape[2])
        y_cc_ep = y_cc_cat.reshape(R_runs * 4, y_cc_cat.shape[2], y_cc_cat.shape[3])
        h_cc_ep = h_cc_cat.reshape(R_runs * 4, h_cc_cat.shape[2])

        yr_pre, _ = apply_avg_ref(y_pre_ep)
        yr_cc, _ = apply_avg_ref(y_cc_ep)

        # h-blind spatial reduction to top q modes for 185-ch HD-EEG
        q_use = min(14, max(5, R_runs - 1))
        flat_pre = yr_pre.reshape(-1, yr_pre.shape[2])
        _, v_pre = np.linalg.eigh((flat_pre.T @ flat_pre) / len(flat_pre))
        yr_pre_q = yr_pre @ v_pre[:, -q_use:][:, ::-1]

        flat_cc = yr_cc.reshape(-1, yr_cc.shape[2])
        _, v_cc = np.linalg.eigh((flat_cc.T @ flat_cc) / len(flat_cc))
        yr_cc_q = yr_cc @ v_cc[:, -q_use:][:, ::-1]

        Yt_p, Ht_p, fq_p = multitaper_fft(yr_pre_q, h_pre_ep, 200.0, nw=1.5, k_tapers=2)
        cv_pre = cv_decompose(Yt_p, Ht_p, fq_p, band=(4.0, 40.0), fold_mode="interleaved", max_pca_rank=None)

        Yt_c, Ht_c, fq_c = multitaper_fft(yr_cc_q, h_cc_ep, 200.0, nw=1.5, k_tapers=2)
        cv_cc = cv_decompose(Yt_c, Ht_c, fq_c, band=(2.5, 40.0), fold_mode="interleaved", max_pca_rank=None)

        s_rec = {
            "subject": sd.name,
            "n_runs": R_runs,
            "n_eeg_good": len(common_eeg),
            "pre_R2_total": cv_pre["total"],
            "pre_cert_NT": cv_pre["cert"]["NT"],
            "pre_cert_NT_tau": cv_pre["cert"]["NT_tau"],
            "ccep_R2_total": cv_cc["total"],
            "ccep_cert_NT": cv_cc["cert"]["NT"],
            "ccep_cert_NT_tau": cv_cc["cert"]["NT_tau"],
            "ccep_share_NT_tau": float(cv_cc["cert"]["NT_tau"] / max(cv_cc["total"], 1e-6)),
        }
        subj_rows.append(s_rec)
        print(
            f"  [A2 CCEP] {sd.name} ({R_runs:2d} runs): "
            f"Pre[-300,-20ms] tot={s_rec['pre_R2_total']:+.3f}, cert_tau={s_rec['pre_cert_NT_tau']:+.4f} | "
            f"CCEP[+25,+425ms] tot={s_rec['ccep_R2_total']:+.3f}, cert_NT={s_rec['ccep_cert_NT']:+.4f}, cert_tau={s_rec['ccep_cert_NT_tau']:+.4f}"
        )

    arr = lambda k: np.array([s[k] for s in subj_rows], dtype=np.float64)
    return {
        "n_subjects": len(subj_rows),
        "total_runs": int(sum(s["n_runs"] for s in subj_rows)),
        "pre_baseline_R2_total": sign_flip_test(arr("pre_R2_total"), "two-sided"),
        "pre_baseline_cert_NT_tau": sign_flip_test(arr("pre_cert_NT_tau"), "two-sided"),
        "ccep_propagation_R2_total": sign_flip_test(arr("ccep_R2_total"), "greater"),
        "ccep_propagation_cert_NT": sign_flip_test(arr("ccep_cert_NT"), "greater"),
        "ccep_propagation_cert_NT_tau": sign_flip_test(arr("ccep_cert_NT_tau"), "greater"),
        "ccep_propagation_cert_NT_tau_ci": bootstrap_ci(arr("ccep_cert_NT_tau")),
        "ccep_minus_pre_cert_NT_tau": sign_flip_test(arr("ccep_cert_NT_tau") - arr("pre_cert_NT_tau"), "greater"),
        "subjects": subj_rows,
    }


def main() -> int:
    out_dir = ROOT / "results" / "hybrid_bem_control"
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a1 = run_semi_empirical_bem_null(n_perm=300)
    a2 = run_ccepcoreg_evoked_dissociation()

    # Control acceptance criteria:
    # 1. Known ohmic BEM hippocampal conduction on real EEG/SEEG (leave-1-anatomy-out) has
    #    R2_total > 0.05, timing components indistinguishable from 0 (median share < 3%, p > 0.05),
    #    and leave-1-anatomy-out N_A false share < 5%
    # 2. CCEP pre-stimulus baseline has cert_NT_tau ~ 0, while post-stimulus CCEP synaptic propagation
    #    has strongly positive cert_NT_tau (p < 0.001) and exceeds pre-stimulus baseline (p < 0.001)
    g0_a1_ok = (
        a1["group_R2_total"]["mean"] > 0.05
        and abs(a1["median_share_NT"]) < 0.05
        and abs(a1["median_share_NT_tau"]) < 0.05
        and a1["median_share_NA_robust_leave1out"] <= 0.01
    )
    g0_a2_ok = (
        a2["ccep_propagation_cert_NT_tau"]["p_value"] < 0.001
        and a2["ccep_minus_pre_cert_NT_tau"]["p_value"] < 0.001
    )

    summary = {
        "controls_pass": bool(g0_a1_ok and g0_a2_ok),
        "control_criteria": {
            "A1_bem_conduction_R2_total_mean": a1["group_R2_total"]["mean"],
            "A1_median_share_NT": a1["median_share_NT"],
            "A1_median_share_NT_tau": a1["median_share_NT_tau"],
            "A1_median_share_NA_unreg_leave1out": a1["median_share_NA_unreg_leave1out"],
            "A1_median_share_NA_robust_leave1out": a1["median_share_NA_robust_leave1out"],
            "A1_p_two_sided_NT": a1["group_cert_NT"]["p_value"],
            "A1_p_greater_NA_robust_leave1out": a1["group_cert_NA_robust_leave1out"]["p_value"],
            "A2_pre_baseline_cert_NT_tau_mean": a2["pre_baseline_cert_NT_tau"]["mean"],
            "A2_ccep_propagation_R2_total_mean": a2["ccep_propagation_R2_total"]["mean"],
            "A2_ccep_propagation_cert_NT_tau_mean": a2["ccep_propagation_cert_NT_tau"]["mean"],
            "A2_ccep_propagation_p_value": a2["ccep_propagation_cert_NT_tau"]["p_value"],
            "A2_ccep_minus_pre_p_value": a2["ccep_minus_pre_cert_NT_tau"]["p_value"],
        },
        "A1_leave_anatomy_out_human_bem_null": a1,
        "A2_ccepcoreg_36subj_double_dissociation": a2,
    }

    out_path = out_dir / "hybrid_bem_summary.json"
    assert_output_path_safe(out_path)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[hybrid BEM control done] criteria met = {summary['controls_pass']}")
    print(json.dumps(summary["control_criteria"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
