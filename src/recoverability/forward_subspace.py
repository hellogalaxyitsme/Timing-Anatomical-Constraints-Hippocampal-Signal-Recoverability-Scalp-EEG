"""Montage-matched 50-anatomy HCP HippUnfold forward subspace construction and cortical benchmarks."""

from __future__ import annotations
from pathlib import Path
import glob
import numpy as np
from . import paths
from .derivations import canonical_channel_name, avg_ref_basis


def build_montage_forward_subspace(
    montage_channels: list[str],
    hippunfold_root: str | Path = paths.HIPP_FORWARD,
    cortical_root: str | Path | None = paths.CORTICAL_FORWARD,
    hemisphere: str = "bilateral",
    variance_target: float = 0.95,
    max_rank_full: int = 4,
    max_rank_sparse: int = 2,
) -> dict:
    """Pool 50 HCP HippUnfold surface-area-weighted hippocampal forward models restricted to `montage_channels`.

    Steps
    -----
    1. Canonicalize `montage_channels` to the 339-channel HCP montage names and apply average-reference
       orthonormal basis U_r in R^{M0 x (M0 - 1)}.
    2. For each of the 50 HCP subjects, restrict the surface-oriented hippocampal lead field L_s to
       `montage_channels`, project by U_r^T, weight vertices by sqrt(area_weights_m2), and normalize
       the subject's sensor covariance Sigma_s = L_w L_w^T to unit trace so every anatomy contributes equally.
    3. Eigendecompose the 50-subject mean normalized covariance Sigma_pool to extract ordered orthonormal
       modes, selecting the smallest rank `r_star` capturing >= `variance_target` (95%), capped at
       `max_rank_full` (4) when d >= 18 and `max_rank_sparse` (2) when d <= 9.
    4. Optionally evaluate how much variance of random cortical BEM dipoles (`cortical_root`) falls
       into span(B_r) vs. isotropic chance r / d.
    """
    import mne

    canon_chs = [canonical_channel_name(c) for c in montage_channels]
    m0 = len(canon_chs)
    d = m0 - 1
    U_r = avg_ref_basis(m0)

    subj_dirs = sorted(
        p for p in Path(hippunfold_root).iterdir()
        if p.is_dir() and (p / "hippunfold-hippocampal-fixed-leadfield.npy").exists()
    )
    if not subj_dirs:
        raise FileNotFoundError(f"No HippUnfold forward directories found under {hippunfold_root}")

    # Read channel ordering from the first subject's fwd.fif (identical 339-ch template montage across cohort)
    fwd0 = mne.read_forward_solution(str(subj_dirs[0] / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    fwd_chs = fwd0["info"]["ch_names"]
    missing = [c for c in canon_chs if c not in fwd_chs]
    if missing:
        raise KeyError(f"Montage channels {missing} (from {montage_channels}) not found in 339-ch forward model.")
    ch_idx = np.array([fwd_chs.index(c) for c in canon_chs], dtype=np.int64)

    cov_list = []
    per_subj_top1_var = []
    for sd in subj_dirs:
        lf = np.load(sd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r")  # (339, N_v)
        meta = np.load(sd / "hippunfold-hippocampal-source-metadata.npz")
        areas = np.asarray(meta["area_weights_m2"], dtype=np.float64)
        hemi = np.asarray(meta["hemisphere_code"])

        if hemisphere == "left":
            mask = hemi < 0
        elif hemisphere == "right":
            mask = hemi > 0
        elif hemisphere == "bilateral":
            mask = np.ones_like(areas, dtype=bool)
        else:
            raise ValueError(f"Invalid hemisphere='{hemisphere}'.")

        lf_m = U_r.T @ np.asarray(lf[ch_idx][:, mask], dtype=np.float64)  # (d, N_sub)
        w_sqrt = np.sqrt(np.maximum(areas[mask], 0.0))[None, :]
        lf_w = lf_m * w_sqrt
        cov_s = lf_w @ lf_w.T
        tr_s = float(np.trace(cov_s))
        if tr_s > 0:
            cov_s /= tr_s
            cov_list.append(cov_s)
            ev_s = np.linalg.eigvalsh(cov_s)[::-1]
            per_subj_top1_var.append(float(ev_s[0]))

    sigma_pool = np.mean(cov_list, axis=0)
    eigvals, eigvecs = np.linalg.eigh(sigma_pool)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]
    # Deterministic column sign: largest-magnitude entry positive
    for j in range(eigvecs.shape[1]):
        idx_max = int(np.argmax(np.abs(eigvecs[:, j])))
        if eigvecs[idx_max, j] < 0:
            eigvecs[:, j] *= -1.0

    cumvar = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-30)
    r_95 = int(np.searchsorted(cumvar, variance_target) + 1)
    cap = max_rank_full if d >= 14 else max_rank_sparse
    r_star = max(1, min(r_95, cap, d - 2))

    # Cortical random-pattern capture fraction per rank r = 1..min(d, 8)
    max_eval_r = min(d, 8)
    cortical_capture = {}
    if cortical_root and Path(cortical_root).exists():
        c_files = sorted(glob.glob(str(Path(cortical_root) / "*" / "cortical-fwd.fif")))[:50]
        if c_files:
            cort_covs = []
            for cf in c_files:
                cfwd = mne.read_forward_solution(cf, verbose="ERROR")
                c_chs = cfwd["info"]["ch_names"]
                c_idx = np.array([c_chs.index(c) for c in canon_chs], dtype=np.int64)
                sol = np.asarray(cfwd["sol"]["data"][c_idx, :], dtype=np.float64)
                sol_r = U_r.T @ sol
                cc = sol_r @ sol_r.T
                tr_c = float(np.trace(cc))
                if tr_c > 0:
                    cort_covs.append(cc / tr_c)
            if cort_covs:
                sigma_cort = np.mean(cort_covs, axis=0)
                for r in range(1, max_eval_r + 1):
                    Br = eigvecs[:, :r]
                    cortical_capture[r] = float(np.trace(Br.T @ sigma_cort @ Br))

    return {
        "montage_raw": list(montage_channels),
        "montage_canonical": canon_chs,
        "n_channels_raw": m0,
        "dim_avg_ref": d,
        "hemisphere": hemisphere,
        "n_anatomies": len(cov_list),
        "eigvals": eigvals,
        "cumvar": cumvar,
        "r_95_uncapped": r_95,
        "r_star": r_star,
        "basis_all": eigvecs,  # (d, d) orthonormal in avg-ref space
        "basis_r_star": eigvecs[:, :r_star].copy(),
        "avg_ref_U": U_r,
        "cortical_capture_by_rank": cortical_capture,
        "isotropic_chance_by_rank": {r: float(r / d) for r in range(1, max_eval_r + 1)},
        "per_subj_top1_median": float(np.median(per_subj_top1_var)),
    }
