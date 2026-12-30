"""Sensitivity sweeps and physical control simulations.

Implements delay-bound sweeps (tau_max in [0, 200] ms), bandwidth restriction (2-30 Hz),
intracranial referencing comparisons (bipolar, shaft CAR, monopolar), sensor-chain
complex transfer and phase-jitter stress tests, linear phase-slope discrimination,
high-density EEG spatial PCA rank sweeps, and 10^6-draw product-null group inference.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime as _dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sg

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import primary_analyses as V
from relaycert import assert_output_path_safe
from recoverability.crossval import compute_debiased_metric, cv_decompose, make_folds
from recoverability.derivations import (
    apply_avg_ref,
    avg_ref_basis,
    detect_clean_epochs,
    harmonize_epoch_pair,
    parse_seeg_contact,
)
from recoverability.nulls import (
    fit_smooth_delay_params,
    inner_product,
    project_NA,
    project_NAT,
    project_NAT_loose,
    project_NT_smooth_delay,
)
from recoverability.spectra import cross_spectra_from_tapers, multitaper_fft
from recoverability.stats import bootstrap_ci, holm_bonferroni, sign_flip_test

TAU_GRID_MS = (0, 5, 10, 20, 35, 50, 75, 100, 150, 200)
TAU_SURR_MS = (0, 20, 50, 100, 150, 200)
PCA_Q_GRID = (2, 4, 6, 8, 10, 12, 14, 18, 24)


def _fine_n_coarse(tau_max_s: float) -> int:
    if tau_max_s <= 0:
        return 1
    # <= 0.5 ms grid spacing across [-tau_max_s, +tau_max_s] so 45 Hz oscillations are never aliased
    return max(201, int(round(2.0 * tau_max_s / 0.0005)) + 1)


def cv_nt_tau_sweep_fast(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    folds: list[np.ndarray],
    tau_grid_ms: tuple[int, ...],
) -> dict:
    """Vectorized exact cross-fitted N_{T,tau} across all tau_max values in one Syy_cd/W_cd pass."""
    from scipy.optimize import minimize_scalar

    fold_Syh = [cross_spectra_from_tapers(Y_b, H_b, ix)[1] for ix in folds]
    max_tau_s = max(tau_grid_ms) / 1000.0
    n_master = _fine_n_coarse(max_tau_s)
    master_grid = np.linspace(-max_tau_s, max_tau_s, n_master)
    two_pi_f = 2.0 * np.pi * f_band
    two_alpha = 2.0 * two_pi_f[:, None] * master_grid[None, :]
    cos2a = np.cos(two_alpha)  # (F, G)
    sin2a = np.sin(two_alpha)  # (F, G)

    tot_list = []
    cert_by_tm = {tm: [] for tm in tau_grid_ms}
    taus_by_tm = {tm: [] for tm in tau_grid_ms}

    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_idx = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, Syh_cd, Shh_cd, k_eff = cross_spectra_from_tapers(Y_b, H_b, cd_idx)
            sigma_h2 = float(np.sum(Shh_cd))
            if sigma_h2 <= 0:
                continue
            inv_sh2 = 1.0 / sigma_h2
            W_cd, _, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=None)
            SA, SB = fold_Syh[a_i], fold_Syh[b_i]
            tot_val = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(SA), W_cd, SB, optimize=True))))
            tot_list.append(tot_val)

            # Precompute 2x2 base entries once for this fold pair
            ReW = np.ascontiguousarray(W_cd.real)
            WU0 = np.einsum("fij,fj->fi", W_cd, Syh_cd, optimize=True)
            zr0, zi0 = np.ascontiguousarray(WU0.real), np.ascontiguousarray(WU0.imag)
            g_zr0 = np.linalg.solve(ReW, zr0[:, :, None])[:, :, 0]
            g_zi0 = np.linalg.solve(ReW, zi0[:, :, None])[:, :, 0]
            a11 = np.einsum("fr,fr->f", zr0, g_zr0, optimize=True)
            a22 = np.einsum("fr,fr->f", zi0, g_zi0, optimize=True)
            a12 = np.einsum("fr,fr->f", zr0, g_zi0, optimize=True)
            tr_f = a11 + a22
            df_f = a11 - a22
            two_a12 = 2.0 * a12
            bar_tr = float(np.sum(inv_sh2 * tr_f))
            bar_df_grid = (inv_sh2 * df_f) @ cos2a - (inv_sh2 * two_a12) @ sin2a
            bar_2m12_grid = (inv_sh2 * df_f) @ sin2a + (inv_sh2 * two_a12) @ cos2a
            lam_grid = 0.5 * bar_tr + 0.5 * np.sqrt(bar_df_grid ** 2 + bar_2m12_grid ** 2)

            def _neg_lam(tau_val: float) -> float:
                ang = 2.0 * two_pi_f * tau_val
                c2, s2 = np.cos(ang), np.sin(ang)
                bdf = float(np.sum(inv_sh2 * (c2 * df_f - s2 * two_a12)))
                bm12 = float(np.sum(inv_sh2 * (s2 * df_f + c2 * two_a12)))
                return -(0.5 * bar_tr + 0.5 * np.sqrt(bdf ** 2 + bm12 ** 2))

            for tm in tau_grid_ms:
                if tm <= 0:
                    tau_opt, phi0_opt = 0.0, 0.0
                    PA = project_NAT(SA, W_cd, basis=None)
                    PB = project_NAT(SB, W_cd, basis=None)
                else:
                    tmax = tm / 1000.0
                    mask_g = np.abs(master_grid) <= tmax + 1e-12
                    idx_sub = np.where(mask_g)[0]
                    best_local = idx_sub[int(np.argmax(lam_grid[idx_sub]))]
                    lo = max(-tmax, float(master_grid[max(0, best_local - 1)]))
                    hi = min(tmax, float(master_grid[min(n_master - 1, best_local + 1)]))
                    res = minimize_scalar(_neg_lam, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
                    tau_opt = float(res.x)
                    ang = 2.0 * two_pi_f * tau_opt
                    c2, s2 = np.cos(ang), np.sin(ang)
                    bdf = float(np.sum(inv_sh2 * (c2 * df_f - s2 * two_a12)))
                    bm12 = float(np.sum(inv_sh2 * (s2 * df_f + c2 * two_a12)))
                    phi0_opt = 0.5 * float(np.arctan2(bm12, bdf))
                    PA = project_NT_smooth_delay(SA, W_cd, f_band, tau_opt, phi0_opt, basis=None)
                    PB = project_NT_smooth_delay(SB, W_cd, f_band, tau_opt, phi0_opt, basis=None)
                QA, QB = SA - PA, SB - PB
                c_val = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(QA), W_cd, QB, optimize=True))))
                cert_by_tm[tm].append(c_val)
                taus_by_tm[tm].append(1000.0 * tau_opt)

    return {
        "total": float(np.mean(tot_list)),
        "incomp_by_tm": {tm: float(np.mean(cert_by_tm[tm])) for tm in tau_grid_ms},
        "taus_by_tm": taus_by_tm,
    }


def gpu_nt_tau_surrogates_fine(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    folds: list[np.ndarray],
    session_blocks: list[np.ndarray] | None,
    tau_max_s: float,
    n_perm: int,
    seed: int,
) -> np.ndarray:
    """Fast exact GPU within-session refitted residual surrogates for N_{T,tau} at arbitrary tau_max_s."""
    import torch
    from recoverability.surrogates import _fit_pooled_null_transfer

    L, K, F, M = Y_b.shape
    rng = np.random.default_rng(seed)
    perms = np.zeros((n_perm, L), dtype=np.int64)
    if session_blocks:
        for b in range(n_perm):
            pi = np.arange(L, dtype=np.int64)
            for blk in session_blocks:
                pi[blk] = rng.permutation(blk)
            perms[b] = pi
    else:
        for b in range(n_perm):
            perms[b] = rng.permutation(L)

    # Fit pooled EB-shrunk null transfer at this tau_max_s (with fine coarse grid if > 0)
    Syy, Syh, Shh, k_all = cross_spectra_from_tapers(Y_b, H_b)
    shh_safe = np.maximum(Shh, 1e-30)[:, None]
    W_all, _, _, _ = compute_debiased_metric(Syy, k_all, basis=None, max_pca_rank=None)
    if tau_max_s <= 0.0:
        fit_w = project_NAT(Syh, W_all, basis=None)
    else:
        t0, p0 = fit_smooth_delay_params(
            Syh, W_all, f_band, weights=1.0 / max(float(np.sum(Shh)), 1e-30),
            basis=None, tau_max_s=tau_max_s, n_coarse=_fine_n_coarse(tau_max_s),
        )
        fit_w = project_NT_smooth_delay(Syh, W_all, f_band, t0, p0, basis=None)
    dc_f = np.real(np.einsum("fi,fij,fj->f", np.conj(fit_w), W_all, fit_w, optimize=True))
    c2_null = dc_f / np.maximum(Shh, 1e-30)
    noise_c2 = (0.5 * M) / max(float(k_all), 1.0)
    shrink = np.sqrt(np.maximum(0.0, 1.0 - noise_c2 / np.maximum(c2_null, 1e-30)))[:, None]
    T_null = (fit_w * shrink) / shh_safe

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=dev)
    Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=dev)
    T_t = torch.as_tensor(T_null, dtype=torch.complex128, device=dev)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
    eye_m = torch.eye(M, dtype=torch.complex128, device=dev)[None, None, :, :]

    H_pred = Ht[:, :, :, None] * T_t[None, None, :, :]
    Xi = Yt - H_pred

    if tau_max_s > 0.0:
        n_g = _fine_n_coarse(tau_max_s)
        taus = torch.linspace(-tau_max_s, tau_max_s, n_g, dtype=torch.float64, device=dev)
        f_t = torch.as_tensor(f_band, dtype=torch.float64, device=dev)
        two_alpha = 2.0 * 2.0 * np.pi * f_t[:, None] * taus[None, :]
        cos2a = torch.cos(two_alpha)  # (F, G)
        sin2a = torch.sin(two_alpha)  # (F, G)
    else:
        taus = None

    cert_all = np.zeros(n_perm, dtype=np.float64)
    batch_sz = (16 if (L * K) >= 800 else 32) if use_cuda else 16
    for st in range(0, n_perm, batch_sz):
        ed = min(n_perm, st + batch_sz)
        pb = perms_t[st:ed]
        B_cur = ed - st
        acc = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
                a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=dev)
                b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=dev)
                k_cd = int(len(cd_ix) * K)
                sh2 = float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
                inv_sh2 = 1.0 / max(sh2, 1e-30)

                Y_cd = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, M)
                Syy_cd = torch.einsum("bnfi,bnfj->bfij", Y_cd, torch.conj(Y_cd)) / k_cd
                tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / M
                Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_m
                wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                W_cd = wf * torch.linalg.inv(Syy_reg)
                ReW = W_cd.real

                def _syh(f_ix):
                    kf = int(len(f_ix) * K)
                    Yf = H_pred[f_ix][None] + Xi[pb[:, f_ix]]
                    return torch.einsum("blkfi,lkf->bfi", Yf, torch.conj(Ht[f_ix])) / kf

                SA = _syh(a_ix)
                SB = _syh(b_ix)

                if tau_max_s <= 0.0:
                    PA = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                    PB = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                    QA, QB = SA - PA, SB - PB
                    cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                else:
                    SCD = _syh(cd_ix)
                    WU0 = torch.einsum("bfij,bfj->bfi", W_cd, SCD)
                    zr0, zi0 = WU0.real, WU0.imag
                    gzr0 = torch.linalg.solve(ReW, zr0.unsqueeze(-1)).squeeze(-1)
                    gzi0 = torch.linalg.solve(ReW, zi0.unsqueeze(-1)).squeeze(-1)
                    df_f = (zr0 * gzr0).sum(dim=-1) - (zi0 * gzi0).sum(dim=-1)  # (B, F)
                    two_a12 = 2.0 * (zr0 * gzi0).sum(dim=-1)  # (B, F)
                    # Vectorized 2x2 eigenvalue across grid G:
                    bar_df = torch.matmul(df_f, cos2a) - torch.matmul(two_a12, sin2a)  # (B, G)
                    bar_2m12 = torch.matmul(df_f, sin2a) + torch.matmul(two_a12, cos2a)  # (B, G)
                    score = bar_df ** 2 + bar_2m12 ** 2
                    best_g = torch.argmax(score, dim=1)  # (B,)
                    b_arange = torch.arange(B_cur, device=dev)
                    tau_opt = taus[best_g]  # (B,)
                    phi0_opt = 0.5 * torch.atan2(bar_2m12[b_arange, best_g], bar_df[b_arange, best_g])  # (B,)

                    rot = torch.exp(1j * (2.0 * np.pi * f_t[None, :] * tau_opt[:, None] - phi0_opt[:, None]).to(torch.complex128))[:, :, None]
                    SA_r, SB_r = SA * rot, SB * rot
                    PA_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                    PB_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                    QA = SA - PA_r / rot
                    QB = SB - PB_r / rot
                    cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                acc += cf
        cert_all[st:ed] = (acc / 6.0).cpu().numpy()
    if use_cuda:
        torch.cuda.empty_cache()
    return cert_all


def _null_z_and_dz(vals: np.ndarray, draws_list: list[np.ndarray], n_mc: int, seed: int) -> dict:
    """Compute observed mean/median, CI, null-centered stats, uncensored z_null, Cohen's d_z, sign-flip p, and n_mc product-null p."""
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"n": 0}
    lo, hi = bootstrap_ci(vals, stat_fn=np.mean, n_boot=10000, seed=seed)
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    dz = float(np.mean(vals) / sd) if sd > 1e-15 else None
    sf = sign_flip_test(vals, "greater")

    res = {
        "n": int(n),
        "mean": float(np.mean(vals)),
        "ci95": [float(lo), float(hi)],
        "median": float(np.median(vals)),
        "iqr": [float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))],
        "n_positive": int(np.sum(vals > 0)),
        "cohen_dz": dz,
        "p_sign_flip": float(sf["p_value"]),
        "values": vals.tolist(),
    }
    if draws_list:
        d_arr = [np.asarray(d, dtype=np.float64) for d in draws_list]
        mu_each = np.array([float(np.mean(d)) for d in d_arr])
        var_each = np.array([float(np.var(d, ddof=1)) for d in d_arr])
        # Exact mean and SD of the product-null group mean (independent patients)
        null_mean = float(np.mean(mu_each))
        null_sd = float(np.sqrt(np.sum(var_each)) / n)
        z_null = float((np.mean(vals) - null_mean) / null_sd) if null_sd > 1e-15 else None

        cent = vals - mu_each
        c_lo, c_hi = bootstrap_ci(cent, stat_fn=np.mean, n_boot=10000, seed=seed + 7)
        c_sd = float(np.std(cent, ddof=1)) if n > 1 else 0.0
        c_dz = float(np.mean(cent) / c_sd) if c_sd > 1e-15 else None

        rng = np.random.default_rng(seed + 13)
        # Batched Monte Carlo for n_mc (supports 10^6 cleanly in < 200 MB)
        exceed = 0
        exceed_med = 0
        chunk = 100000
        obs_mean = float(np.mean(vals))
        obs_med = float(np.median(vals))
        rem = n_mc
        while rem > 0:
            cur = min(chunk, rem)
            mat = np.stack([d[rng.integers(0, len(d), size=cur)] for d in d_arr], axis=1)
            exceed += int(np.sum(np.mean(mat, axis=1) >= obs_mean))
            exceed_med += int(np.sum(np.median(mat, axis=1) >= obs_med))
            rem -= cur

        res.update({
            "product_null_mean": null_mean,
            "product_null_sd": null_sd,
            "z_null": z_null,
            "p_product_null": float((1 + exceed) / (1 + n_mc)),
            "p_product_null_exceed_count": int(exceed),
            "p_product_null_n_mc": int(n_mc),
            "p_median_product_null": float((1 + exceed_med) / (1 + n_mc)),
            "null_centred_mean": float(np.mean(cent)),
            "null_centred_ci95": [float(c_lo), float(c_hi)],
            "null_centred_cohen_dz": c_dz,
            "null_centred_n_positive": int(np.sum(cent > 0)),
            "null_centred_p_sign_flip": float(sign_flip_test(cent, "greater")["p_value"]),
        })
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def run_tau_emg_ref(smoke: bool) -> dict:
    from recoverability.io_datasets import list_ds004752_sessions, load_ds004752_session
    from run_revision_experiments import batched_refitted_surrogates_gpu
    from gpu_engines import eval_delta_a_eta_surrogates_gpu

    cfg = json.loads((ROOT / "configs" / "confirm_frozen.json").read_text(encoding="utf-8"))
    subspace_by_key = V.subspace_lookup_bilateral()
    v3_dir = ROOT / "results" / "primary"
    cache_dir = ROOT / "results" / ("revision_v4_smoke" if smoke else "revision_v4") / "wm_tau_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_sub: dict[str, list[dict]] = {}
    for s in list_ds004752_sessions():
        by_sub.setdefault(s["subject"], []).append(s)

    n_perm = 24 if smoke else 400
    n_mc = 2000 if smoke else 100000
    fs_t = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    bands_cfg = cfg["canonical_bands_hz"]

    patients_out = []
    tau_draws_by_sub = {}
    emg_draws_by_sub = {}
    ref_draws_by_sub = {}

    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        if smoke and sub not in ("sub-01", "sub-15"):
            continue
        cj, cn = cache_dir / f"{sub}.json", cache_dir / f"{sub}.npz"
        if cj.exists() and cn.exists():
            rec = json.loads(cj.read_text(encoding="utf-8"))
            z = np.load(cn)
            patients_out.append(rec)
            tau_draws_by_sub[sub] = {tm: np.asarray(z[f"tau_{tm}"]) for tm in TAU_SURR_MS}
            emg_draws_by_sub[sub] = {k: np.asarray(z[f"emg30_{k}"]) for k in ("total", "NT", "NT_tau", "NT_loose")}
            ref_draws_by_sub[sub] = {
                m: {k: np.asarray(z[f"ref_{m}_{k}"]) for k in ("total", "NT_tau", "NT_loose", "dA")}
                for m in ("bipolar", "shaft_car", "monopolar")
            }
            V.log(f"  [G1-G3] loaded cached {sub}")
            continue
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
            loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
        pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == "Hipp"} for ld in loaded]
        shared_bp = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets))) if pair_sets else []
        if not shared_bp:
            continue
        common_canon = list(loaded[0]["eeg_canonical"])
        for ld in loaded[1:]:
            common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
        B_r = subspace_by_key["__".join(common_canon)]
        eta2_rule = 0.065 if B_r.shape[1] >= 3 else 0.30
        bp_sel = sorted(shared_bp, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))[:4]
        el = pd.read_csv(s_list[0]["ieeg_electrodes_tsv"], sep="\t")
        coords = {str(r["name"]).strip(): (float(r["x"]), float(r["y"]), float(r["z"])) for _, r in el.iterrows()}
        anatomy = [V._pair_anatomy(pair_sets[0][bp], coords) for bp in bp_sel]
        s3_mask = [bool(V._anatomy_sets(a)["S3_strict_box"]) for a in anatomy]

        # Build exact same common trial set as v3_wm, plus shaft-CAR and monopolar derivations for each pair's ch1
        n_p = len(bp_sel)
        fb_y = [[] for _ in range(4)]
        fb_h_bip = [[[] for _ in range(4)] for _ in range(n_p)]
        fb_h_car = [[[] for _ in range(4)] for _ in range(n_p)]
        fb_h_mono = [[[] for _ in range(4)] for _ in range(n_p)]

        for ld, ps in zip(loaded, pair_sets):
            if ld["y_epochs"].shape[0] == 0:
                continue
            c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
            y_raw = ld["y_epochs"][:, :, c_idx]
            # Group all SEEG contacts in this session by shaft name
            shaft_map: dict[str, list[int]] = {}
            for ci_i, ch_nm in enumerate(ld["ieeg_names"]):
                parsed = parse_seeg_contact(ch_nm)
                if parsed is not None:
                    shaft_map.setdefault(parsed[0], []).append(ci_i)

            yf = None
            h_bip_list, h_car_list, h_mono_list = [], [], []
            for j, bp in enumerate(bp_sel):
                pi = ps[bp]
                raw_bip = ld["ieeg_epochs"][:, :, pi["idx1"]] - ld["ieeg_epochs"][:, :, pi["idx2"]]
                raw_mono = ld["ieeg_epochs"][:, :, pi["idx1"]]
                s_idx = shaft_map.get(pi["shaft"], [pi["idx1"], pi["idx2"]])
                if len(s_idx) >= 2:
                    raw_car = raw_mono - np.mean(ld["ieeg_epochs"][:, :, s_idx], axis=2)
                else:
                    raw_car = raw_bip
                y_in = y_raw if j == 0 else y_raw[:, :, :2]
                yf_j, hb_j = harmonize_epoch_pair(y_in, raw_bip, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
                _, hc_j = harmonize_epoch_pair(y_raw[:, :, :2], raw_car, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
                _, hm_j = harmonize_epoch_pair(y_raw[:, :, :2], raw_mono, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
                if j == 0:
                    yf = yf_j
                h_bip_list.append(hb_j)
                h_car_list.append(hc_j)
                h_mono_list.append(hm_j)

            # Use the exact v3_wm common bipolar clean mask so trials match v3_wm 100% identically
            common = np.logical_and.reduce([detect_clean_epochs(yf, hb_j) for hb_j in h_bip_list])
            if common.sum() < 12:
                continue
            yc = yf[common]
            yc = yc / (V.rms(yc) + 1e-12)
            hb_c = [h[common] / (V.rms(h[common]) + 1e-12) for h in h_bip_list]
            hc_c = [h[common] / (V.rms(h[common]) + 1e-12) for h in h_car_list]
            hm_c = [h[common] / (V.rms(h[common]) + 1e-12) for h in h_mono_list]
            n_s = yc.shape[0]
            guard = 1 if n_s >= 20 else 0
            b_sz = (n_s - 3 * guard) // 4
            if b_sz < 2:
                continue
            for kf in range(4):
                st = kf * (b_sz + guard)
                fb_y[kf].append(yc[st:st + b_sz])
                for j in range(n_p):
                    fb_h_bip[j][kf].append(hb_c[j][st:st + b_sz])
                    fb_h_car[j][kf].append(hc_c[j][st:st + b_sz])
                    fb_h_mono[j][kf].append(hm_c[j][st:st + b_sz])

        del loaded
        if not fb_y[0]:
            continue

        ses_blocks, cur = [], 0
        for kf in range(4):
            for arr_s in fb_y[kf]:
                ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
                cur += arr_s.shape[0]
        y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
        h_bip_cats = [np.concatenate([np.concatenate(b, axis=0) for b in fb_h_bip[j]], axis=0) for j in range(n_p)]
        h_car_cats = [np.concatenate([np.concatenate(b, axis=0) for b in fb_h_car[j]], axis=0) for j in range(n_p)]
        h_mono_cats = [np.concatenate([np.concatenate(b, axis=0) for b in fb_h_mono[j]], axis=0) for j in range(n_p)]

        L = y_cat.shape[0]
        folds = make_folds(L, 4)
        seed_p = 20261118 + p_idx * 10
        yr, _ = apply_avg_ref(y_cat)
        Yt, _, fq = multitaper_fft(yr, h_bip_cats[0], fs_t, nw=2.5, k_tapers=4)
        bm_45 = (fq >= 2.0) & (fq <= 45.0)
        bm_30 = (fq >= 2.0) & (fq <= 30.0)
        Yb_45, fb_45 = Yt[:, :, bm_45, :], fq[bm_45]
        Yb_30, fb_30 = Yt[:, :, bm_30, :], fq[bm_30]

        # Sanity check + exact B=400 surrogate reuse against v3_wm (identical trials, pairs, seed_p)
        v3_pj = v3_dir / "wm_patients" / f"{sub}.json"
        v3_pn = v3_dir / "wm_patients" / f"{sub}.npz"
        v3_prev = json.loads(v3_pj.read_text(encoding="utf-8")) if v3_pj.exists() else None
        v3_npz = np.load(v3_pn) if (not smoke and v3_pn.exists()) else None
        eta_k_v3 = V.eta_key(eta2_rule)

        # Per-pair storage
        tau_obs_grid = {tm: [] for tm in TAU_GRID_MS}
        tau_fits_50, tau_fits_200 = [], []
        tau_surr = {tm: [] for tm in TAU_SURR_MS}
        band_pairs = {bn: {"total": [], "NT": [], "NT_tau": []} for bn in bands_cfg}
        emg30_obs = {"total": [], "NT": [], "NT_tau": [], "NT_loose": []}
        emg30_dr = {"total": [], "NT": [], "NT_tau": [], "NT_loose": []}
        ref_obs = {m: {"total": [], "NT": [], "NT_tau": [], "NT_loose": [], "dA": []} for m in ("bipolar", "shaft_car", "monopolar")}
        ref_dr = {m: {"total": [], "NT_tau": [], "NT_loose": [], "dA": []} for m in ("bipolar", "shaft_car", "monopolar")}
        tot_bip_check = []

        for j in range(n_p):
            tp0 = time.time()
            _, Ht_bip, _ = multitaper_fft(yr[:, :, :1], h_bip_cats[j], fs_t, nw=2.5, k_tapers=4)
            Hb_45 = Ht_bip[:, :, bm_45]
            Hb_30 = Ht_bip[:, :, bm_30]

            sw = cv_nt_tau_sweep_fast(Yb_45, Hb_45, fb_45, folds, TAU_GRID_MS)
            tot_bip_check.append(sw["total"])
            for tm in TAU_GRID_MS:
                tau_obs_grid[tm].append(sw["incomp_by_tm"][tm])
            tau_fits_50.append(sw["taus_by_tm"][50])
            tau_fits_200.append(sw["taus_by_tm"][200])

            # Verify exact trial match to v3_wm before reusing cached B=400 draws for tm=0, tm=50, and bipolar
            can_reuse_v3 = (
                v3_npz is not None
                and v3_prev is not None
                and v3_prev["pairs"] == bp_sel
                and abs(sw["total"] - v3_prev["pair_obs"]["total"][j]) < 1e-10
            )
            for tm in TAU_SURR_MS:
                if can_reuse_v3 and tm == 0:
                    tau_surr[tm].append(np.asarray(v3_npz["NT"][j], dtype=np.float64))
                elif can_reuse_v3 and tm == 50:
                    tau_surr[tm].append(np.asarray(v3_npz["NT_tau"][j], dtype=np.float64))
                else:
                    dr_tm = gpu_nt_tau_surrogates_fine(
                        Yb_45, Hb_45, fb_45, folds, ses_blocks, tau_max_s=tm / 1000.0, n_perm=n_perm, seed=seed_p
                    )
                    tau_surr[tm].append(dr_tm)

            # G2a: per-band decomposition
            for bn, (b0, b1) in bands_cfg.items():
                cvb = cv_decompose(Yt, Ht_bip, fq, band=(float(b0), float(b1)), basis=None, max_pca_rank=None, tau_max_s=0.050, include_loose_cones=False)
                band_pairs[bn]["total"].append(float(cvb["total"]))
                band_pairs[bn]["NT"].append(float(cvb["cert"]["NT"]))
                band_pairs[bn]["NT_tau"].append(float(cvb["cert"]["NT_tau"]))

            # G2b: EMG-free broadband 2-30 Hz
            inf30 = batched_refitted_surrogates_gpu(
                Yb_30, Hb_30, fb_30, folds, session_blocks=ses_blocks, basis=None,
                max_pca_rank=None, tau_max_s=0.050, n_perm=n_perm, seed=seed_p,
            )
            emg30_obs["total"].append(float(inf30["total"]))
            emg30_dr["total"].append(np.asarray(inf30["surrogate_draws"]["total"], dtype=np.float64))
            for k in ("NT", "NT_tau", "NT_loose"):
                emg30_obs[k].append(float(inf30["cert"][k]))
                emg30_dr[k].append(np.asarray(inf30["surrogate_draws"][k], dtype=np.float64))

            for mname, h_cat_m in (("bipolar", h_bip_cats[j]), ("shaft_car", h_car_cats[j]), ("monopolar", h_mono_cats[j])):
                if mname == "bipolar" and can_reuse_v3 and eta_k_v3 in v3_prev["pair_obs"]:
                    ref_obs[mname]["total"].append(float(v3_prev["pair_obs"]["total"][j]))
                    ref_obs[mname]["NT"].append(float(v3_prev["pair_obs"]["NT"][j]))
                    ref_obs[mname]["NT_tau"].append(float(v3_prev["pair_obs"]["NT_tau"][j]))
                    ref_obs[mname]["NT_loose"].append(float(v3_prev["pair_obs"]["NT_loose"][j]))
                    ref_obs[mname]["dA"].append(float(v3_prev["pair_obs"][eta_k_v3][j]))
                    ref_dr[mname]["total"].append(np.asarray(v3_npz["total"][j], dtype=np.float64))
                    ref_dr[mname]["NT_tau"].append(np.asarray(v3_npz["NT_tau"][j], dtype=np.float64))
                    ref_dr[mname]["NT_loose"].append(np.asarray(v3_npz["NT_loose"][j], dtype=np.float64))
                    ref_dr[mname]["dA"].append(np.asarray(v3_npz[eta_k_v3][j], dtype=np.float64))
                    continue
                if mname == "bipolar":
                    Hb_m = Hb_45
                else:
                    _, Ht_m, _ = multitaper_fft(yr[:, :, :1], h_cat_m, fs_t, nw=2.5, k_tapers=4)
                    Hb_m = Ht_m[:, :, bm_45]
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                inf_m = batched_refitted_surrogates_gpu(
                    Yb_45, Hb_m, fb_45, folds, session_blocks=ses_blocks, basis=None,
                    max_pca_rank=None, tau_max_s=0.050, n_perm=n_perm, seed=seed_p,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                rb_m = eval_delta_a_eta_surrogates_gpu(
                    Yb_45, Hb_m, folds, B_r, eta2=eta2_rule, session_blocks=ses_blocks,
                    n_perm=n_perm, seed=seed_p, mode="boundary_lf", fast_fp32_lmax=False,
                )
                ref_obs[mname]["total"].append(float(inf_m["total"]))
                ref_obs[mname]["NT"].append(float(inf_m["cert"]["NT"]))
                ref_obs[mname]["NT_tau"].append(float(inf_m["cert"]["NT_tau"]))
                ref_obs[mname]["NT_loose"].append(float(inf_m["cert"]["NT_loose"]))
                ref_obs[mname]["dA"].append(float(rb_m["obs_delta"]))
                ref_dr[mname]["total"].append(np.asarray(inf_m["surrogate_draws"]["total"], dtype=np.float64))
                ref_dr[mname]["NT_tau"].append(np.asarray(inf_m["surrogate_draws"]["NT_tau"], dtype=np.float64))
                ref_dr[mname]["NT_loose"].append(np.asarray(inf_m["surrogate_draws"]["NT_loose"], dtype=np.float64))
                ref_dr[mname]["dA"].append(np.asarray(rb_m["surr_draws"], dtype=np.float64))
            V.log(f"    [{sub}] pair {j+1}/{n_p} ({bp_sel[j]}) done in {time.time()-tp0:.1f}s (reused_v3={can_reuse_v3})")

        max_v3_diff = None
        if v3_prev is not None:
            max_v3_diff = float(max(abs(a - b) for a, b in zip(tot_bip_check, v3_prev["pair_obs"]["total"])))

        split = "Discovery" if int(sub.split("-")[1]) <= 5 else "Confirmatory"
        tau_draws_by_sub[sub] = {tm: np.stack(tau_surr[tm], axis=0) for tm in TAU_SURR_MS}
        emg_draws_by_sub[sub] = {k: np.stack(emg30_dr[k], axis=0) for k in emg30_dr}
        ref_draws_by_sub[sub] = {m: {k: np.stack(ref_dr[m][k], axis=0) for k in ref_dr[m]} for m in ref_dr}

        rec = {
            "subject": sub,
            "split": split,
            "n_eeg_channels": len(common_canon),
            "full_montage": len(common_canon) >= 18,
            "L": int(L),
            "pairs": bp_sel,
            "s3_mask": s3_mask,
            "v3_max_abs_diff_total": max_v3_diff,
            "pair_total_45": tot_bip_check,
            "tau_obs_grid": {str(tm): tau_obs_grid[tm] for tm in TAU_GRID_MS},
            "tau_fits_50ms": tau_fits_50,
            "tau_fits_200ms": tau_fits_200,
            "bands": band_pairs,
            "emg30_obs": emg30_obs,
            "ref_obs": ref_obs,
        }
        patients_out.append(rec)
        # Save per-patient checkpoint so progress is never lost
        V.write_new_json(cj, rec)
        npz_pack = {f"tau_{tm}": tau_draws_by_sub[sub][tm] for tm in TAU_SURR_MS}
        npz_pack.update({f"emg30_{k}": emg_draws_by_sub[sub][k] for k in emg_draws_by_sub[sub]})
        for m in ref_draws_by_sub[sub]:
            for k in ref_draws_by_sub[sub][m]:
                npz_pack[f"ref_{m}_{k}"] = ref_draws_by_sub[sub][m][k]
        V.write_new_npz(cn, npz_pack)
        V.log(
            f"  [G1-G3] {sub} done in {time.time()-t0:.0f}s | L={L} v3_diff={max_v3_diff:.2e} | "
            f"tau(0/50/200)={np.mean(tau_obs_grid[0])*100:.2f}/{np.mean(tau_obs_grid[50])*100:.2f}/{np.mean(tau_obs_grid[200])*100:.2f}% | "
            f"2-30Hz={np.mean(emg30_obs['total'])*100:.2f}({np.mean(emg30_obs['NT_tau'])*100:.2f})% | "
            f"bip/car/mono tot={np.mean(ref_obs['bipolar']['total'])*100:.2f}/{np.mean(ref_obs['shaft_car']['total'])*100:.2f}/{np.mean(ref_obs['monopolar']['total'])*100:.2f}%"
        )

    # Group summaries across pooled_all (N=14), evaluation (N=9), and S3 coordinate-qualified (N=11)
    def _pmean(arr, mask=None):
        a = np.asarray(arr, dtype=np.float64)
        m = np.ones(len(a), bool) if mask is None else np.asarray(mask, bool)
        return float(np.mean(a[m])) if np.any(m) else None

    def _dmean(arr2d, mask=None):
        m = np.ones(arr2d.shape[0], bool) if mask is None else np.asarray(mask, bool)
        return np.mean(arr2d[m], axis=0) if np.any(m) else None

    def _summarize_cohort(sel_fn, use_s3: bool, seed_base: int):
        pats = [p for p in patients_out if sel_fn(p) and (not use_s3 or any(p["s3_mask"]))]
        if not pats:
            return {"n": 0}
        mk = lambda p: p["s3_mask"] if use_s3 else None

        tot45 = np.array([_pmean(p["pair_total_45"], mk(p)) for p in pats])
        tau_sum = {}
        for ti, tm in enumerate(TAU_GRID_MS):
            vals = np.array([_pmean(p["tau_obs_grid"][str(tm)], mk(p)) for p in pats])
            drs = [_dmean(tau_draws_by_sub[p["subject"]][tm], mk(p)) for p in pats] if tm in TAU_SURR_MS else []
            blk = _null_z_and_dz(vals, drs, n_mc, seed_base + 10 * ti)
            # Ratio of means + patient-level ratios
            rom = float(np.mean(vals) / np.mean(tot45))
            p_rat = vals / np.maximum(tot45, 1e-12)
            r_lo, r_hi = bootstrap_ci(
                np.arange(len(pats)),
                stat_fn=lambda ix: float(np.mean(vals[ix.astype(int)]) / np.mean(tot45[ix.astype(int)])),
                n_boot=5000, seed=seed_base + 500 + ti,
            )
            blk["ratio_of_means"] = rom
            blk["ratio_of_means_ci95"] = [float(r_lo), float(r_hi)]
            blk["patient_ratio_median"] = float(np.median(p_rat))
            blk["patient_ratio_mean"] = float(np.mean(p_rat))
            tau_sum[str(tm)] = blk

        # Fitted tau_CD distributions across all retained pairs x 6 folds
        all_t50 = np.array([t for p in pats for j, row in enumerate(p["tau_fits_50ms"]) if (not use_s3 or p["s3_mask"][j]) for t in row])
        all_t200 = np.array([t for p in pats for j, row in enumerate(p["tau_fits_200ms"]) if (not use_s3 or p["s3_mask"][j]) for t in row])
        pair_med_50 = np.array([float(np.median(row)) for p in pats for j, row in enumerate(p["tau_fits_50ms"]) if (not use_s3 or p["s3_mask"][j])])
        pair_med_200 = np.array([float(np.median(row)) for p in pats for j, row in enumerate(p["tau_fits_200ms"]) if (not use_s3 or p["s3_mask"][j])])

        tau_dist = {
            "tau_max_50ms": {
                "n_pair_folds": int(len(all_t50)),
                "abs_median_ms": float(np.median(np.abs(all_t50))),
                "abs_iqr_ms": [float(np.quantile(np.abs(all_t50), 0.25)), float(np.quantile(np.abs(all_t50), 0.75))],
                "signed_median_ms": float(np.median(all_t50)),
                "signed_iqr_ms": [float(np.quantile(all_t50, 0.25)), float(np.quantile(all_t50, 0.75))],
                "frac_near_boundary_95pct": float(np.mean(np.abs(all_t50) >= 47.5)),
                "pair_median_abs_median_ms": float(np.median(np.abs(pair_med_50))),
            },
            "tau_max_200ms": {
                "n_pair_folds": int(len(all_t200)),
                "abs_median_ms": float(np.median(np.abs(all_t200))),
                "abs_iqr_ms": [float(np.quantile(np.abs(all_t200), 0.25)), float(np.quantile(np.abs(all_t200), 0.75))],
                "signed_median_ms": float(np.median(all_t200)),
                "signed_iqr_ms": [float(np.quantile(all_t200, 0.25)), float(np.quantile(all_t200, 0.75))],
                "frac_near_boundary_95pct": float(np.mean(np.abs(all_t200) >= 190.0)),
                "pair_median_abs_median_ms": float(np.median(np.abs(pair_med_200))),
            },
        }

        band_sum = {}
        for bi, bn in enumerate(bands_cfg):
            bt = np.array([_pmean(p["bands"][bn]["total"], mk(p)) for p in pats])
            bnt = np.array([_pmean(p["bands"][bn]["NT"], mk(p)) for p in pats])
            btau = np.array([_pmean(p["bands"][bn]["NT_tau"], mk(p)) for p in pats])
            lo_r, hi_r = bootstrap_ci(
                np.arange(len(pats)),
                stat_fn=lambda ix: float(np.mean(btau[ix.astype(int)]) / np.mean(bt[ix.astype(int)])),
                n_boot=5000, seed=seed_base + 700 + bi,
            )
            lo_nt, hi_nt = bootstrap_ci(
                np.arange(len(pats)),
                stat_fn=lambda ix: float(np.mean(bnt[ix.astype(int)]) / np.mean(bt[ix.astype(int)])),
                n_boot=5000, seed=seed_base + 750 + bi,
            )
            band_sum[bn] = {
                "total_mean": float(np.mean(bt)),
                "NT_mean": float(np.mean(bnt)),
                "NT_tau_mean": float(np.mean(btau)),
                "NT_ratio_of_means": float(np.mean(bnt) / np.mean(bt)),
                "NT_ratio_ci95": [float(lo_nt), float(hi_nt)],
                "NT_tau_ratio_of_means": float(np.mean(btau) / np.mean(bt)),
                "NT_tau_ratio_ci95": [float(lo_r), float(hi_r)],
                "NT_tau_patient_ratio_median": float(np.median(btau / np.maximum(bt, 1e-12))),
                "NT_tau_patient_ratio_iqr": [
                    float(np.quantile(btau / np.maximum(bt, 1e-12), 0.25)),
                    float(np.quantile(btau / np.maximum(bt, 1e-12), 0.75)),
                ],
            }

        emg30_sum = {}
        for ki, k in enumerate(("total", "NT", "NT_tau", "NT_loose")):
            vals = np.array([_pmean(p["emg30_obs"][k], mk(p)) for p in pats])
            drs = [_dmean(emg_draws_by_sub[p["subject"]][k], mk(p)) for p in pats]
            emg30_sum[k] = _null_z_and_dz(vals, drs, n_mc, seed_base + 800 + 10 * ki)
        emg30_sum["NT_tau_ratio_of_means"] = float(emg30_sum["NT_tau"]["mean"] / emg30_sum["total"]["mean"])
        emg30_sum["NT_ratio_of_means"] = float(emg30_sum["NT"]["mean"] / emg30_sum["total"]["mean"])

        ref_sum = {}
        for mi, mname in enumerate(("bipolar", "shaft_car", "monopolar")):
            m_blk = {}
            for ki, k in enumerate(("total", "NT", "NT_tau", "NT_loose", "dA")):
                # dA is full-montage only for clean eta^2=0.065 comparison
                sub_pats = [p for p in pats if p["full_montage"]] if k == "dA" else pats
                if not sub_pats:
                    continue
                vals = np.array([_pmean(p["ref_obs"][mname][k], mk(p)) for p in sub_pats])
                drs = [_dmean(ref_draws_by_sub[p["subject"]][mname][k], mk(p)) for p in sub_pats] if k in ref_draws_by_sub[sub_pats[0]["subject"]][mname] else []
                m_blk[k] = _null_z_and_dz(vals, drs, n_mc, seed_base + 1000 + 100 * mi + 10 * ki)
            m_blk["NT_tau_ratio_of_means"] = float(m_blk["NT_tau"]["mean"] / m_blk["total"]["mean"])
            m_blk["NT_loose_bc_ratio_of_means"] = float(m_blk["NT_loose"]["null_centred_mean"] / m_blk["total"]["mean"])
            ref_sum[mname] = m_blk

        return {
            "n_patients": len(pats),
            "subjects": [p["subject"] for p in pats],
            "total_45_mean": float(np.mean(tot45)),
            "G1_tau_sweep": tau_sum,
            "G1_fitted_tau_distributions": tau_dist,
            "G2_band_ratios": band_sum,
            "G2_emg_free_2_30hz": emg30_sum,
            "G3_referencing_sensitivity": ref_sum,
        }

    return {
        "patients": patients_out,
        "summary": {
            "pooled_all_label": _summarize_cohort(lambda p: True, use_s3=False, seed_base=10000),
            "evaluation_label": _summarize_cohort(lambda p: p["split"] == "Confirmatory", use_s3=False, seed_base=20000),
            "pooled_S3_coord": _summarize_cohort(lambda p: True, use_s3=True, seed_base=30000),
        },
    }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def run_sensor_sim(smoke: bool) -> dict:
    """Verify (a) quasi-static bipolar difference of coherent sources yields identically zero timing
    incompatibility, and (b) frequency-dependent sensor/tissue complex transfer functions leave N_{T'}
    invariant while quantifying exact channel-wise phase-jitter thresholds."""
    rng = np.random.default_rng(20261223)
    fs = 200.0
    n_t = 400  # 2-s epochs
    L = 128
    d = 18
    n_reps = 10 if smoke else 100

    # Load realistic 19-ch HCP-YA bilateral hippocampal leadfields (first 10 heads)
    canon19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
    A_list = V._hcp_avgref_leadfields(canon19)[: (3 if smoke else 10)]
    # Pick 3 coherent hippocampal dipole topographies from head 0
    A0 = A_list[0]
    u_src, _, _ = np.linalg.svd(A0, full_matrices=False)
    a_hipp = u_src[:, :3]  # (18, 3)

    # ---- G4a: Quasi-static bipolar difference across 2 SEEG contacts ----
    # Contact 1 at r1, contact 2 at r2 = r1 + 3.5 mm (or 5.0 mm) along shaft; 3 coherent hippocampal dipoles at r_k
    src_pos_mm = np.array([[0.0, 0.0, 0.0], [6.0, 2.0, -3.0], [-5.0, 4.0, 2.0]])
    c1_pos = np.array([2.0, 1.5, 1.0])
    results_g4a = []
    for spacing_mm in (3.5, 5.0):
        c2_pos = c1_pos + np.array([spacing_mm, 0.0, 0.0])
        # Quasi-static potential gain c_k \propto 1 / ||r_contact - r_src|| (real, frequency-independent)
        g1 = 1.0 / np.linalg.norm(src_pos_mm - c1_pos[None, :], axis=1)
        g2 = 1.0 / np.linalg.norm(src_pos_mm - c2_pos[None, :], axis=1)
        c_bip = g1 - g2  # strictly real!
        # Population cross-spectrum for coherent (real S_ss) multi-source activity
        freqs_pop = np.linspace(2.0, 45.0, 87)
        S_ss = np.zeros((len(freqs_pop), 3, 3), dtype=np.complex128)
        for fi, f in enumerate(freqs_pop):
            p_f = 1.0 / (f ** 1.2)
            # Real PSD with cross-source coherence (no lag)
            R = np.array([[1.0, 0.6, 0.4], [0.6, 1.0, 0.5], [0.4, 0.5, 1.0]])
            S_ss[fi] = p_f * R
        S_yh_pop = np.einsum("ij,fjk,k->fi", a_hipp, S_ss, c_bip)
        S_hh_pop = np.real(np.einsum("j,fjk,k->f", c_bip, S_ss, c_bip)) + 0.05
        # Ill-conditioned colored scalp covariance (kappa ~ 200)
        M_bg = rng.normal(size=(d, 10))
        S_bg = (M_bg @ M_bg.T) / 10.0 + 0.05 * np.eye(d)
        S_yy_pop = np.einsum("ij,fjk,lk->fil", a_hipp, S_ss, a_hipp) + S_bg[None, :, :]
        W_pop = np.linalg.inv(S_yy_pop)
        w_f = np.ones(len(freqs_pop)) / np.sum(S_hh_pop)
        tot_p = inner_product(S_yh_pop, S_yh_pop, W_pop, w_f)
        fit_nt = project_NAT(S_yh_pop, W_pop, basis=None)
        incomp_nt_pop = inner_product(S_yh_pop - fit_nt, S_yh_pop - fit_nt, W_pop, w_f)
        fit_ntl, _, _ = project_NAT_loose(S_yh_pop, W_pop, basis=None)
        incomp_ntl_pop = inner_product(S_yh_pop - fit_ntl, S_yh_pop - fit_ntl, W_pop, w_f)
        results_g4a.append({
            "contact_spacing_mm": spacing_mm,
            "population_R2_total": tot_p,
            "population_incomp_NT": incomp_nt_pop,
            "population_incomp_NT_loose": incomp_ntl_pop,
            "max_imag_Syh": float(np.max(np.abs(S_yh_pop.imag))),
        })

    # ---- G4b: Frequency-dependent complex sensor/tissue transfer H(f) ----
    # Construct base coherent-conduction time-series generator (R^2_total ~ 10-12%, matching WM cohort)
    a1 = a_hipp[:, 0]
    a1 = a1 / np.linalg.norm(a1)
    M_bg = rng.normal(size=(d, 10))
    S_bg = (M_bg @ M_bg.T) / 10.0 + 0.04 * np.eye(d)
    L_bg = np.linalg.cholesky(S_bg)

    # Helper to apply frequency-domain transfer H_ch(f) of shape (F_rfft, d) to scalp y (L, N_t, d)
    # and scalar H_h(f) of shape (F_rfft,) to depth h (L, N_t)
    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    f_safe = np.maximum(rfreqs, 0.5)

    # 1. Clinical RC electrode-amplifier voltage divider:
    #    Z_elec = R_e + 1/(i*2*pi*f*C_dl), Z_in = (1/R_in + i*2*pi*f*C_in)^{-1}, H = Z_in / (Z_in + Z_elec)
    omega = 2.0 * np.pi * f_safe
    Z_e_seeg = 5e3 + 1.0 / (1j * omega * 50e-9)   # 5 kOhm + 50 nF double-layer
    Z_in_seeg = 1.0 / (1.0 / 100e6 + 1j * omega * 15e-12)  # 100 MOhm || 15 pF
    H_rc_seeg = Z_in_seeg / (Z_in_seeg + Z_e_seeg)
    Z_e_eeg = 15e3 + 1.0 / (1j * omega * 20e-9)
    Z_in_eeg = 1.0 / (1.0 / 100e6 + 1j * omega * 15e-12)
    H_rc_eeg = Z_in_eeg / (Z_in_eeg + Z_e_eeg)
    H_rc_rel = H_rc_eeg / H_rc_seeg  # relative scalp-to-depth voltage divider transfer

    # 2. Power-law real spectral gain (Mo et al. style: gain ~ f^0.5, zero phase)
    H_pow_real = (f_safe / 10.0) ** 0.5
    # 3. Power-law gain + extreme 30-deg nonlinear dispersive phase across 2-45 Hz
    phi_disp = np.deg2rad(30.0) * np.sin(np.pi * (f_safe - 2.0) / 43.0)
    H_pow_disp = H_pow_real * np.exp(1j * phi_disp)

    # Define conditions: (name, H_scalp_fn -> (F_rfft, d))
    def _const_all(H1d):
        return np.repeat(H1d[:, None], d, axis=1)

    def _per_ch_jitter(sd_deg: float, seed_j: int):
        # Smooth channel-specific random phase across 2-45 Hz with RMS = sd_deg
        rg = np.random.default_rng(seed_j)
        # Random channel-wise RC/dispersive phase curve scaled to sd_deg RMS over 2-45 Hz
        slopes = rg.normal(0.0, 1.0, size=d)
        curves = rg.normal(0.0, 1.0, size=d)
        raw = slopes[None, :] * ((f_safe - 2.0) / 43.0)[:, None] + curves[None, :] * np.sin(np.pi * (f_safe - 2.0) / 43.0)[:, None]
        raw = raw - np.mean(raw, axis=1, keepdims=True)  # remove common phase across channels at every frequency
        bm = (rfreqs >= 2.0) & (rfreqs <= 45.0)
        rms_deg = np.sqrt(np.mean(raw[bm] ** 2))
        ang_rad = np.deg2rad(sd_deg) * (raw / max(rms_deg, 1e-12))
        return np.exp(1j * ang_rad)

    conditions = [
        ("baseline_flat_quasistatic", _const_all(np.ones_like(rfreqs, dtype=np.complex128))),
        ("clinical_RC_voltage_divider", _const_all(H_rc_rel)),
        ("common_powerlaw_gain_f0p5_real", _const_all(H_pow_real.astype(np.complex128))),
        ("common_powerlaw_f0p5_plus_30deg_nonlinear_phase", _const_all(H_pow_disp)),
        ("per_channel_phase_jitter_0p1deg", _per_ch_jitter(0.1, 101)),
        ("per_channel_phase_jitter_1deg", _per_ch_jitter(1.0, 102)),
        ("per_channel_phase_jitter_5deg", _per_ch_jitter(5.0, 103)),
        ("per_channel_phase_jitter_15deg", _per_ch_jitter(15.0, 104)),
        ("per_channel_phase_jitter_30deg", _per_ch_jitter(30.0, 105)),
    ]

    # Exact population evaluation + finite-sample evaluation for each condition
    # Colored 1/f background noise matching real EEG so SNR is realistic (~12% total recoverability) across 2-45 Hz
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)
    f_eval = rfreqs[bm_r]
    g4b_out = []
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.3) + 2.5 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.3)
    snr_gain = 0.14  # gives R2_total ~ 12% matching working-memory cohort!

    for cname, H_ch in conditions:
        # Population calculation on 2-45 Hz
        H_b = H_ch[bm_r]  # (F, d)
        p_b = p_sig[bm_r]
        pb_bg = p_bg[bm_r]
        S_yh = (snr_gain * p_b[:, None]) * (H_b * a1[None, :])
        S_hh = p_b + 0.15 * pb_bg
        S_yy = np.einsum("fi,fj->fij", S_yh, np.conj(S_yh)) / p_b[:, None, None] + pb_bg[:, None, None] * S_bg[None, :, :]
        W_p = np.linalg.inv(S_yy)
        wf = np.ones(len(f_eval)) / np.sum(S_hh)
        tot_p = inner_product(S_yh, S_yh, W_p, wf)
        f_nt = project_NAT(S_yh, W_p, None)
        nt_p = inner_product(S_yh - f_nt, S_yh - f_nt, W_p, wf)
        t_opt, p_opt = fit_smooth_delay_params(S_yh, W_p, f_eval, weights=wf, basis=None, tau_max_s=0.050, n_coarse=201)
        f_tau = project_NT_smooth_delay(S_yh, W_p, f_eval, t_opt, p_opt, None)
        tau_p = inner_product(S_yh - f_tau, S_yh - f_tau, W_p, wf)
        f_ntl, _, _ = project_NAT_loose(S_yh, W_p, None)
        ntl_p = inner_product(S_yh - f_ntl, S_yh - f_ntl, W_p, wf)

        # Finite-sample check (n_reps realizations, L=128) with exact matching 1/f spectra in rfft domain
        mc_tot, mc_nt, mc_tau = [], [], []
        for rep in range(n_reps):
            rg = np.random.default_rng(7000 + rep)
            z_s = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * p_sig[None, :])
            z_s[:, 0] = 0.0
            z_nu = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * 0.15 * p_bg[None, :])
            z_nu[:, 0] = 0.0
            h_t = np.fft.irfft(z_s + z_nu, n=n_t, axis=1)
            z_bg = (rg.normal(size=(L, len(rfreqs), d)) + 1j * rg.normal(size=(L, len(rfreqs), d))) * np.sqrt(0.5 * p_bg[None, :, None])
            z_bg[:, 0, :] = 0.0
            z_bg = np.einsum("lfi,ji->lfj", z_bg, L_bg)
            y_f = snr_gain * z_s[:, :, None] * (H_ch[None, :, :] * a1[None, None, :]) + z_bg
            y_t = np.fft.irfft(y_f, n=n_t, axis=1)
            Yt, Ht, fq = multitaper_fft(y_t, h_t, fs, nw=2.5, k_tapers=4)
            cv = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0), basis=None, max_pca_rank=None, tau_max_s=0.050, include_loose_cones=False)
            mc_tot.append(cv["total"])
            mc_nt.append(cv["cert"]["NT"])
            mc_tau.append(cv["cert"]["NT_tau"])

        row = {
            "condition": cname,
            "max_phase_deg_2_45hz": float(np.max(np.abs(np.rad2deg(np.angle(H_b))))),
            "population_R2_total": tot_p,
            "population_NT": nt_p,
            "population_NT_tau": tau_p,
            "population_NT_loose": ntl_p,
            "population_NT_tau_share": float(tau_p / max(tot_p, 1e-12)),
            "population_NT_loose_share": float(ntl_p / max(tot_p, 1e-12)),
            "mc_L": L,
            "mc_n_reps": n_reps,
            "mc_total_mean": float(np.mean(mc_tot)),
            "mc_NT_mean": float(np.mean(mc_nt)),
            "mc_NT_tau_mean": float(np.mean(mc_tau)),
            "mc_NT_tau_se": float(np.std(mc_tau, ddof=1) / np.sqrt(n_reps)),
        }
        g4b_out.append(row)
        V.log(
            f"  [G4b] {cname}: pop tot={tot_p*100:.2f}%, NT={nt_p*100:.4f}%, "
            f"NT_tau={tau_p*100:.4f}%, NT'={ntl_p*100:.4f}% | mc NT_tau={np.mean(mc_tau)*100:+.3f}%"
        )

    return {"G4a_quasistatic_bipolar": results_g4a, "G4b_complex_sensor_transfer": g4b_out}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def run_pca_sweep(smoke: bool) -> dict:
    from recoverability.io_datasets import load_coreg_spikes_run
    from gpu_engines import gpu_multitaper_fft, gpu_pca_refitted_surrogates, is_hipp_mni_box
    from run_revision_v3_ied_qc import zauli_flags

    n_perm_z = 24 if smoke else 200
    n_perm_c = 24 if smoke else 150
    n_mc = 2000 if smoke else 100000
    v3_ied = json.loads((ROOT / "results" / "primary" / "v3_ied.json").read_text(encoding="utf-8"))["result"]
    hipp_by_sub = {r["subject"]: bool(r["is_hippocampal"]) for r in v3_ied["zauli"]["patients"]}

    # ---- Part A: Screened 256-ch coreg-spikes (qc8 + no_overlap) ----
    z_files = sorted(V.ZAULI_ROOT.glob("sub-*/eeg/*_epochs.npy"))
    z_by_q: dict[int, list[dict]] = {q: [] for q in PCA_Q_GRID}
    z_draws_by_q: dict[int, list[dict]] = {q: [] for q in PCA_Q_GRID}
    for idx_z, rf in enumerate(z_files):
        if smoke and idx_z >= 2:
            break
        dz = load_coreg_spikes_run(rf)
        if dz is None:
            continue
        sub = dz["subject"]
        eeg, h, fs = dz["eeg"], dz["h"], dz["fs"]
        pk_t = int(np.argmax(np.mean(np.abs(h), axis=0)))
        hw = int(round(0.250 * fs))
        s0 = max(0, min(h.shape[1] - 2 * hw, pk_t - hw))
        fl = zauli_flags(dz, s0, hw)
        keep = ~(fl["flat8"] | fl["hard_clip"]) & fl["keep_no_overlap"]
        if int(keep.sum()) < 12:
            continue
        yf, hf = harmonize_epoch_pair(eeg[keep, s0:s0 + 2 * hw, :], h[keep, s0:s0 + 2 * hw], fs, fs, 200.0, 1.5, 35.0)
        yr, _ = apply_avg_ref(yf)
        L = yr.shape[0]
        k_eff = (L // 2) * 2
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 35.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L, 4)

        for q in PCA_Q_GRID:
            if k_eff <= q + 2:
                continue
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q, include_loose_cones=False)
            sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q, n_perm=n_perm_z, seed=800 + idx_z + 100 * q)
            dr_tot = V.pca_total_surrogates(Yb, Hb, folds, q, n_perm_z, 800 + idx_z + 100 * q)
            dr = {"total": dr_tot, "NT": sg["surrogate_draws"]["NT"], "NT_tau": sg["surrogate_draws"]["NT_tau"]}
            obs = {"total": float(cv["total"]), "NT": float(cv["cert"]["NT"]), "NT_tau": float(cv["cert"]["NT_tau"])}
            z_by_q[q].append({
                "subject": sub, "is_hippocampal": hipp_by_sub.get(sub), "L": L, "K_eff": k_eff, "q": q,
                "obs": obs, "null_mean_NT_tau": float(np.mean(dr["NT_tau"])),
            })
            z_draws_by_q[q].append(dr)
        V.log(f"  [G5/Zauli] {sub} (L={L}, K_eff={k_eff}) swept up to q={max([q for q in PCA_Q_GRID if k_eff > q + 2])}")

    z_summary = {}
    for q in PCA_Q_GRID:
        rows = z_by_q[q]
        if not rows:
            continue
        drs = z_draws_by_q[q]
        z_summary[str(q)] = {
            "n_patients": len(rows),
            "subjects": [r["subject"] for r in rows],
            "total": _null_z_and_dz([r["obs"]["total"] for r in rows], [d["total"] for d in drs], n_mc, 4100 + q),
            "NT": _null_z_and_dz([r["obs"]["NT"] for r in rows], [d["NT"] for d in drs], n_mc, 4200 + q),
            "NT_tau": _null_z_and_dz([r["obs"]["NT_tau"] for r in rows], [d["NT_tau"] for d in drs], n_mc, 4300 + q),
            "patients": rows,
        }

    # ---- Part B: 185-ch ccepcoreg (LORO post-pulse, point + GPU refitted surrogates across q) ----
    c_q_grid = (2, 4, 6, 8, 10, 12, 16, 20)
    c_by_q: dict[int, list[dict]] = {q: [] for q in c_q_grid}
    c_draws_by_q: dict[int, list[dict]] = {q: [] for q in c_q_grid}
    sub_dirs = sorted(V.CCEP_ROOT.glob("sub-*"))
    n_done = 0
    for idx_s, sd in enumerate(sub_dirs):
        if smoke and n_done >= 3:
            break
        coords_mni, common_eeg, valid_runs = V._ccep_collect_runs(sd)
        if not common_eeg or len(common_eeg) < 60 or len(valid_runs) < 3:
            continue
        n_done += 1
        for run in valid_runs:
            fs = float(run["ech"]["sampling_frequency"].iloc[0])
            n0 = int(round(-float(run["meta"].get("BaselinePeriod", [-0.3, 0.0])[0]) * fs))
            gi_mask = (run["ich"]["status"].astype(str).str.lower() == "good").to_numpy()
            gi_names = run["ich"].loc[gi_mask, "name"].astype(str).tolist()
            i_raw = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, gi_mask, :], dtype=np.float64)
            ev = np.mean(i_raw[:, :, n0 + int(0.025 * fs):min(i_raw.shape[2], n0 + int(0.250 * fs))], axis=0)
            finite = np.all(np.isfinite(ev), axis=1)
            fin = finite & (np.max(np.abs(np.where(np.isfinite(ev), ev, 0.0)), axis=1) < 0.02)
            rms_c = np.sqrt(np.mean(np.where(np.isfinite(ev), ev, 0.0) ** 2, axis=1))
            run.update({"fs": fs, "n0": n0, "gi_mask": gi_mask, "gi_names": gi_names, "finite": finite, "fin": fin, "rms": rms_c})
            del i_raw
        usable = [r for r in valid_runs if np.any(r["fin"])]
        for r_i, run in enumerate(usable):
            scores = {}
            for ci_, nm in enumerate(run["gi_names"]):
                if not run["finite"][ci_]:
                    continue
                vals = []
                for q_i, other in enumerate(usable):
                    if q_i == r_i or nm not in other["gi_names"]:
                        continue
                    j = other["gi_names"].index(nm)
                    if other["fin"][j]:
                        vals.append(float(other["rms"][j]))
                if vals:
                    scores[ci_] = float(np.mean(vals))
            run["loro"] = max(scores, key=scores.get) if scores else None

        y_po, h_po = [], []
        for run in usable:
            ci_ = run["loro"]
            if ci_ is None:
                continue
            fs, n0 = run["fs"], run["n0"]
            e_idx = [run["ech"]["name"].astype(str).tolist().index(c) for c in common_eeg]
            e_raw = np.asarray(np.load(run["ef"], mmap_mode="r")[:, e_idx, :], dtype=np.float64)
            i_raw = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, run["gi_mask"], :], dtype=np.float64)
            y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(e_raw, 4, axis=0)], axis=0)
            h4 = np.stack([np.mean(a[:, ci_, :], axis=0) for a in np.array_split(i_raw, 4, axis=0)], axis=0)
            win = V._ccep_windows(fs, n0, y4.shape[1])
            a, b = win["post"]
            yf, hf = harmonize_epoch_pair(y4[:, a:b, :], h4[:, a:b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
            y_po.append(yf / (V.rms(yf) + 1e-15))
            h_po.append(hf / (V.rms(hf) + 1e-15))
            del e_raw, i_raw

        R = len(y_po)
        if R < 3:
            continue
        L = R * 4
        k_eff = (L // 2) * 2
        yr, _ = apply_avg_ref(V._ccep_stack(y_po))
        Yt, Ht, fq = gpu_multitaper_fft(yr, V._ccep_stack(h_po), 200.0, 1.5, 2)
        bm = (fq >= 3.5) & (fq <= 40.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L, 4, mode="interleaved")

        for q in c_q_grid:
            if k_eff <= q + 2:
                continue
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), fold_mode="interleaved", max_pca_rank=q, include_loose_cones=False)
            sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q, n_perm=n_perm_c, seed=15500 + idx_s + 100 * q)
            dr_tot = V.pca_total_surrogates(Yb, Hb, folds, q, n_perm_c, 15500 + idx_s + 100 * q)
            dr = {"total": dr_tot, "NT_tau": sg["surrogate_draws"]["NT_tau"]}
            obs = {"total": float(cv["total"]), "NT_tau": float(cv["cert"]["NT_tau"])}
            c_by_q[q].append({"subject": sd.name, "R": R, "K_eff": k_eff, "q": q, "obs": obs})
            c_draws_by_q[q].append(dr)
        if n_done % 5 == 0 or smoke:
            V.log(f"  [G5/CCEP] {sd.name} ({n_done} done, K_eff={k_eff})")

    c_summary = {}
    for q in c_q_grid:
        rows = c_by_q[q]
        if not rows:
            continue
        drs = c_draws_by_q[q]
        c_summary[str(q)] = {
            "n_subjects": len(rows),
            "total": _null_z_and_dz([r["obs"]["total"] for r in rows], [d["total"] for d in drs], n_mc, 5100 + q),
            "NT_tau": _null_z_and_dz([r["obs"]["NT_tau"] for r in rows], [d["NT_tau"] for d in drs], n_mc, 5200 + q),
        }

    return {
        "note": "Working-memory ds004752 used NO PCA (full rank d<=22, K_eff>=136). PCA sweep covers the two HD-EEG cohorts that used PCA.",
        "coreg_spikes_256ch_screened": z_summary,
        "ccepcoreg_185ch_loro_post": c_summary,
    }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def run_phase_disc(smoke: bool) -> dict:
    """Test whether cross-spectral phase linearity (phi(f) = 2*pi*f*tau vs constant phi_0) separates
    cortical relay from internal hippocampal phase structure, including intrahippocampal propagation delay."""
    rng = np.random.default_rng(20261224)
    fs = 200.0
    n_t = 400
    L = 128
    d = 18
    n_reps = 10 if smoke else 100

    # Two distinct topographies a1 (hippocampal patch 1), a2_hipp (hippocampal patch 2), a2_ctx (cortical)
    Q, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    a1, a2_hipp, a2_ctx = Q[:, 0], Q[:, 1], Q[:, 2]
    M_bg = rng.normal(size=(d, 10))
    L_bg = np.linalg.cholesky((M_bg @ M_bg.T) / 10.0 + 0.05 * np.eye(d))

    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2) + 2.0 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2)
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)

    # Frequency-domain coupling kernels K(f) for the second component
    # 1. Delayed cortical relay (25 ms pure delay)
    K_relay_25ms = np.exp(-1j * 2.0 * np.pi * rfreqs * 0.025)
    # 2. Dispersive resonant cortical relay (second-order bandpass/resonant filter at 10 Hz + 15 ms delay)
    f0_res, q_res = 10.0, 2.0
    s_jw = 1j * (rfreqs / f0_res)
    H_res = 1.0 / (1.0 + s_jw / q_res + s_jw ** 2)
    K_relay_disp = (H_res / np.max(np.abs(H_res[bm_r]))) * np.exp(-1j * 2.0 * np.pi * rfreqs * 0.015)
    # 3. Constant 60-deg internal hippocampal phase offset (Hilbert-like phase shift)
    K_hipp_const60 = np.exp(-1j * np.deg2rad(60.0)) * np.ones_like(rfreqs)
    # 4. Intrahippocampal synaptic/traveling-wave conduction delay (12 ms, e.g., CA3->CA1 / septotemporal theta wave)
    K_hipp_delay12ms = np.exp(-1j * 2.0 * np.pi * rfreqs * 0.012)

    scenarios = [
        ("cortical_relay_pure_25ms", a2_ctx, K_relay_25ms, True),
        ("cortical_relay_dispersive_resonant", a2_ctx, K_relay_disp, True),
        ("internal_hipp_constant_60deg", a2_hipp, K_hipp_const60, False),
        ("internal_hipp_conduction_delay_12ms", a2_hipp, K_hipp_delay12ms, False),
    ]

    # Test BOTH: (a) oracle-unmixed complex ratio K_hat(f) = (a2^T S_yh) / (a1^T S_yh) (best-case upper bound
    # on any phase-slope discriminator), and (b) blind 2-mode SVD ratio (realistic unknown-topography case).
    tau_scan = np.linspace(-0.080, 0.080, 641)

    def _phase_slope_metrics(cross_mode: np.ndarray, f_b: np.ndarray) -> tuple[float, float, float]:
        w = np.abs(cross_mode)
        w = w / max(float(np.sum(w)), 1e-30)
        ph = np.angle(cross_mode)
        r_const = float(np.abs(np.sum(w * np.exp(1j * ph))))
        # Note: K(f) = exp(-i 2*pi*f*tau) -> adding +2*pi*f*tau flattens phase to constant
        res_grid = np.abs(np.sum(w[:, None] * np.exp(1j * (ph[:, None] + 2.0 * np.pi * f_b[:, None] * tau_scan[None, :])), axis=0))
        bi = int(np.argmax(res_grid))
        return r_const, float(res_grid[bi]), 1000.0 * float(tau_scan[bi])

    out = []
    for sname, a2, K_f, is_relay in scenarios:
        tot_l, nt_l, tau_l, ntl_l = [], [], [], []
        orc_rc, orc_rl, orc_gain, orc_tau = [], [], [], []
        bld_rc, bld_rl, bld_gain, bld_tau = [], [], [], []
        for rep in range(n_reps):
            rg = np.random.default_rng(9000 + rep)
            z1 = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * p_sig[None, :])
            z1[:, 0] = 0.0
            z_nu = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * 0.15 * p_bg[None, :])
            z_nu[:, 0] = 0.0
            h_t = np.fft.irfft(z1 + z_nu, n=n_t, axis=1)
            z_bg = (rg.normal(size=(L, len(rfreqs), d)) + 1j * rg.normal(size=(L, len(rfreqs), d))) * np.sqrt(0.5 * p_bg[None, :, None])
            z_bg[:, 0, :] = 0.0
            z_bg = np.einsum("lfi,ji->lfj", z_bg, L_bg)
            y_f = 0.25 * z1[:, :, None] * a1[None, None, :] + 0.25 * (z1 * K_f[None, :])[:, :, None] * a2[None, None, :] + z_bg
            y_t = np.fft.irfft(y_f, n=n_t, axis=1)

            Yt, Ht, fq = multitaper_fft(y_t, h_t, fs, nw=2.5, k_tapers=4)
            cv = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0), basis=None, max_pca_rank=None, tau_max_s=0.050, include_loose_cones=True)
            tot_l.append(cv["total"])
            nt_l.append(cv["cert"]["NT"])
            tau_l.append(cv["cert"]["NT_tau"])
            ntl_l.append(cv["cert"]["NT_loose"])

            bm = (fq >= 2.0) & (fq <= 45.0)
            _, Syh, Shh, _ = cross_spectra_from_tapers(Yt[:, :, bm, :], Ht[:, :, bm])
            f_b = fq[bm]

            # (a) Oracle-unmixed ratio (a1 and a2 are orthonormal)
            rc_o, rl_o, t_o = _phase_slope_metrics((Syh @ a2) * np.conj(Syh @ a1), f_b)
            orc_rc.append(rc_o); orc_rl.append(rl_o); orc_gain.append(rl_o - rc_o); orc_tau.append(t_o)

            # (b) Blind 2-mode SVD ratio (unknown topographies)
            R_mat = np.concatenate([Syh.real, Syh.imag], axis=0)
            _, _, Vt = np.linalg.svd(R_mat, full_matrices=False)
            rc_b, rl_b, t_b = _phase_slope_metrics((Syh @ Vt[1]) * np.conj(Syh @ Vt[0]), f_b)
            bld_rc.append(rc_b); bld_rl.append(rl_b); bld_gain.append(rl_b - rc_b); bld_tau.append(t_b)

        row = {
            "scenario": sname,
            "is_cortical_relay": is_relay,
            "n_reps": n_reps,
            "R2_total_mean": float(np.mean(tot_l)),
            "NT_share_mean": float(np.mean(nt_l) / np.mean(tot_l)),
            "NT_tau_share_mean": float(np.mean(tau_l) / np.mean(tot_l)),
            "NT_loose_share_mean": float(np.mean(ntl_l) / np.mean(tot_l)),
            "oracle_R_const_mean": float(np.mean(orc_rc)),
            "oracle_R_lin_mean": float(np.mean(orc_rl)),
            "oracle_lin_gain_mean": float(np.mean(orc_gain)),
            "oracle_lin_gain_sd": float(np.std(orc_gain, ddof=1)),
            "oracle_tau_median_ms": float(np.median(orc_tau)),
            "blind_R_const_mean": float(np.mean(bld_rc)),
            "blind_R_lin_mean": float(np.mean(bld_rl)),
            "blind_lin_gain_mean": float(np.mean(bld_gain)),
            "blind_tau_median_ms": float(np.median(bld_tau)),
        }
        out.append(row)
        V.log(
            f"  [G6] {sname}: NT_tau/tot={row['NT_tau_share_mean']*100:.1f}% | "
            f"ORACLE R_c={row['oracle_R_const_mean']:.3f} R_l={row['oracle_R_lin_mean']:.3f} gain={row['oracle_lin_gain_mean']:+.3f} (tau={row['oracle_tau_median_ms']:.1f}ms) | "
            f"BLIND gain={row['blind_lin_gain_mean']:+.3f}"
        )

    # Compute AUC separating cortical_relay_pure_25ms vs internal_hipp_constant_60deg AND vs internal_hipp_conduction_delay_12ms
    return {"scenarios": out}


# ---------------------------------------------------------------------------
# Module 5: uncensored_stats (standardized z_null, Cohen's d_z, 10^6 MC p)
# ---------------------------------------------------------------------------

def run_uncensored_stats(smoke: bool) -> dict:
    """Compute uncensored z_null, patient Cohen's d_z, exact sign-flip p, and 10^6 product-null p
    for every group test using saved primary surrogate caches."""
    v3_dir = ROOT / "results" / "primary"
    n_mc = 10000 if smoke else 1000000

    wm_pats = []
    wm_draws = {}
    for pj in sorted((v3_dir / "wm_patients").glob("sub-*.json")):
        rec = json.loads(pj.read_text(encoding="utf-8"))
        sub = rec["subject"]
        pn = pj.with_suffix(".npz")
        z = np.load(pn)
        wm_pats.append(rec)
        wm_draws[sub] = {k: np.asarray(z[k]) for k in z.files}

    def _wm_test(name: str, family: str, role: str, pats, key: str, use_s3: bool, seed: int):
        vals, drs = [], []
        for r in pats:
            m = [bool(V._anatomy_sets(a)["S3_strict_box"]) for a in r["anatomy"]] if use_s3 else [True] * len(r["pairs"])
            if not any(m):
                continue
            v = np.asarray(r["pair_obs"][key], dtype=np.float64)[m]
            d = wm_draws[r["subject"]][key][m]
            vals.append(float(np.mean(v)))
            drs.append(np.mean(d, axis=0))
        blk = _null_z_and_dz(vals, drs, n_mc, seed)
        blk.update({"test": name, "family": family, "role": role})
        return blk

    disc = [r for r in wm_pats if r["split"] == "Discovery"]
    ev = [r for r in wm_pats if r["split"] == "Confirmatory"]
    ev_full = [r for r in ev if r["full_montage"]]
    pool_full = [r for r in wm_pats if r["full_montage"]]

    tests = [
        # Confirmatory family (Holm-adjusted H1-H3)
        _wm_test("WM Eval H1: R2_total (label)", "WM confirmatory (Holm)", "confirmatory", ev, "total", False, 101),
        _wm_test("WM Eval H2: N_{T,tau} (label)", "WM confirmatory (Holm)", "confirmatory", ev, "NT_tau", False, 102),
        _wm_test("WM Eval H3: Delta_{A,0.065} (full)", "WM confirmatory (Holm)", "confirmatory", ev_full, "dA_eta0p065", False, 103),
        # Discovery / secondary WM
        _wm_test("WM Disc: R2_total (label)", "WM discovery", "exploratory", disc, "total", False, 104),
        _wm_test("WM Disc: N_{T,tau} (label)", "WM discovery", "exploratory", disc, "NT_tau", False, 105),
        _wm_test("WM Eval: EB N_{T'} (label)", "WM secondary", "exploratory", ev, "NT_loose", False, 106),
        _wm_test("WM Pooled: R2_total (label)", "WM pooled", "exploratory", wm_pats, "total", False, 107),
        _wm_test("WM Pooled: N_T (label)", "WM pooled", "exploratory", wm_pats, "NT", False, 108),
        _wm_test("WM Pooled: N_{T,tau} (label)", "WM pooled", "exploratory", wm_pats, "NT_tau", False, 109),
        _wm_test("WM Pooled: EB N_{T'} (label)", "WM pooled", "exploratory", wm_pats, "NT_loose", False, 110),
        _wm_test("WM Pooled: Delta_{A,0.065} (full)", "WM pooled", "exploratory", pool_full, "dA_eta0p065", False, 111),
        # Coordinate-qualified S3 sensitivity
        _wm_test("WM Pooled S3: R2_total (coord-qual)", "WM anatomy sensitivity", "exploratory", wm_pats, "total", True, 112),
        _wm_test("WM Pooled S3: N_{T,tau} (coord-qual)", "WM anatomy sensitivity", "exploratory", wm_pats, "NT_tau", True, 113),
        _wm_test("WM Eval S3: R2_total (coord-qual)", "WM anatomy sensitivity", "exploratory", ev, "total", True, 114),
        _wm_test("WM Eval S3: N_{T,tau} (coord-qual)", "WM anatomy sensitivity", "exploratory", ev, "NT_tau", True, 115),
        _wm_test("WM Eval S3: Delta_{A,0.065} (full)", "WM anatomy sensitivity", "exploratory", ev_full, "dA_eta0p065", True, 116),
        # Envelope
        _wm_test("WM Pooled: Theta-envelope R2_total", "WM envelope", "exploratory", wm_pats, "env_total", False, 117),
        _wm_test("WM Pooled: Theta-envelope N_{T,tau}", "WM envelope", "exploratory", wm_pats, "env_NT_tau", False, 118),
    ]

    # Also summarize z_null from saved v3 JSONs for Boran, CCEP, Koessler, Zauli using stored patient null_mean & null_sd
    def _from_v3_rows(name: str, family: str, role: str, rows: list[dict], key: str, nested_obs: str | None = None):
        vals, mus, sds = [], [], []
        for r in rows:
            src = r[nested_obs] if nested_obs else r
            vals.append(float(src["obs"][key]))
            mus.append(float(src["null"][key]["null_mean"]))
            sds.append(float(src["null"][key]["null_sd"]))
        vals = np.asarray(vals)
        mus = np.asarray(mus)
        sds = np.asarray(sds)
        n = len(vals)
        null_mean = float(np.mean(mus))
        null_sd = float(np.sqrt(np.sum(sds ** 2)) / n)
        z_null = float((np.mean(vals) - null_mean) / null_sd) if null_sd > 1e-15 else None
        cent = vals - mus
        sd_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        sd_c = float(np.std(cent, ddof=1)) if n > 1 else 0.0
        return {
            "test": name, "family": family, "role": role, "n": n,
            "mean": float(np.mean(vals)), "median": float(np.median(vals)),
            "cohen_dz": float(np.mean(vals) / sd_v) if sd_v > 1e-15 else None,
            "null_centred_mean": float(np.mean(cent)),
            "null_centred_cohen_dz": float(np.mean(cent) / sd_c) if sd_c > 1e-15 else None,
            "product_null_mean": null_mean, "product_null_sd": null_sd,
            "z_null": z_null,
            "p_sign_flip": float(sign_flip_test(vals, "greater")["p_value"]),
            "null_centred_p_sign_flip": float(sign_flip_test(cent, "greater")["p_value"]),
        }

    v3_ccep = json.loads((v3_dir / "primary_ccep.json").read_text(encoding="utf-8"))["result"]
    v3_ied = json.loads((v3_dir / "v3_ied.json").read_text(encoding="utf-8"))["result"]
    v3_koess = json.loads((v3_dir / "primary_koessler_noovl.json").read_text(encoding="utf-8"))["result"]
    v3_iqc = json.loads((v3_dir / "primary_ied_qc.json").read_text(encoding="utf-8"))["result"]

    # Patient-level Koessler aggregation (7 patients from 9 networks)
    k_by_pt: dict[str, list[dict]] = {}
    for r in v3_koess["networks"]:
        k_by_pt.setdefault(r["patient_id"], []).append(r)
    k_pt_rows = []
    for pt, lst in sorted(k_by_pt.items()):
        obs_k = {k: float(np.mean([x["obs"][k] for x in lst])) for k in ("total", "NT_tau")}
        null_k = {
            k: {
                "null_mean": float(np.mean([x["null"][k]["null_mean"] for x in lst])),
                "null_sd": float(np.sqrt(np.mean([x["null"][k]["null_sd"] ** 2 for x in lst]))),
            }
            for k in ("total", "NT_tau")
        }
        k_pt_rows.append({"patient_id": pt, "obs": obs_k, "null": null_k})

    z_screened = v3_iqc["zauli"]["variants"]["qc8_no_overlap"]["patients"]
    tests.extend([
        _from_v3_rows("CCEP All SEEG (N=35) LORO Pre R2_total", "Stimulation comparison", "exploratory", v3_ccep["all_seeg"]["loro"]["subjects"], "total", "pre"),
        _from_v3_rows("CCEP All SEEG (N=35) LORO Pre N_{T,tau}", "Stimulation comparison", "exploratory", v3_ccep["all_seeg"]["loro"]["subjects"], "NT_tau", "pre"),
        _from_v3_rows("CCEP All SEEG (N=35) LORO Post R2_total", "Stimulation comparison", "exploratory", v3_ccep["all_seeg"]["loro"]["subjects"], "total", "post"),
        _from_v3_rows("CCEP All SEEG (N=35) LORO Post N_{T,tau}", "Stimulation comparison", "exploratory", v3_ccep["all_seeg"]["loro"]["subjects"], "NT_tau", "post"),
        _from_v3_rows("CCEP Hipp (N=25) Post R2_total", "Stimulation comparison", "exploratory", v3_ccep["hipp_subset_corrected_shaft_exclusion"]["subjects"], "total", "post"),
        _from_v3_rows("CCEP Hipp (N=25) Post N_{T,tau}", "Stimulation comparison", "exploratory", v3_ccep["hipp_subset_corrected_shaft_exclusion"]["subjects"], "NT_tau", "post"),
        _from_v3_rows("Boran Units (N=8) R2_total", "Population spiking", "exploratory", v3_ied["boran_units"]["subjects"], "total"),
        _from_v3_rows("Boran Units (N=8) N_{T,tau}", "Population spiking", "exploratory", v3_ied["boran_units"]["subjects"], "NT_tau"),
        _from_v3_rows("Koessler Mesial IEDs (N=7) R2_total", "Mesial IEDs", "exploratory", k_pt_rows, "total"),
        _from_v3_rows("Koessler Mesial IEDs (N=7) N_{T,tau}", "Mesial IEDs", "exploratory", k_pt_rows, "NT_tau"),
        _from_v3_rows("Zauli 256-ch Screened IEDs (N=7) R2_total", "HD-EEG IEDs", "exploratory", z_screened, "total"),
        _from_v3_rows("Zauli 256-ch Screened IEDs (N=7) N_{T,tau}", "HD-EEG IEDs", "exploratory", z_screened, "NT_tau"),
        _from_v3_rows("Zauli 256-ch Screened Hipp (N=3) N_{T,tau}", "HD-EEG IEDs", "exploratory", [r for r in z_screened if r["is_hippocampal"]], "NT_tau"),
        _from_v3_rows("Zauli 256-ch Screened Cort (N=4) N_{T,tau}", "HD-EEG IEDs", "exploratory", [r for r in z_screened if not r["is_hippocampal"]], "NT_tau"),
    ])

    for t in tests:
        V.log(
            f"  [G-Stats] {t['test']:42s} | mean={t['mean']*100:6.2f}% | z_null={t.get('z_null', float('nan')):7.2f} | "
            f"d_z={t.get('cohen_dz') or 0:5.2f} | p_sf={t['p_sign_flip']:.4g}"
        )

    return {"tests": tests}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", default="all", help="comma-separated list or 'all'")
    ap.add_argument("--smoke", action="store_true", help="fast smoke run into results/revision_v4_smoke/")
    args = ap.parse_args()

    all_mods = ["uncensored_stats", "phase_disc", "sensor_sim", "tau_emg_ref", "pca_sweep"]
    mods = all_mods if args.modules == "all" else [m.strip() for m in args.modules.split(",") if m.strip()]
    out_dir = ROOT / "results" / ("revision_v4_smoke" if args.smoke else "revision_v4")
    assert_output_path_safe(out_dir)

    runners = {
        "uncensored_stats": ("wm_group_inference_1e6.json", run_uncensored_stats),
        "phase_disc": ("phase_slope_discriminator.json", run_phase_disc),
        "sensor_sim": ("sensor_chain_stress.json", run_sensor_sim),
        "tau_emg_ref": ("wm_sensitivity_sweeps.json", run_tau_emg_ref),
        "pca_sweep": ("hdeeg_pca_rank_sweeps.json", run_pca_sweep),
    }

    for m in mods:
        if m not in runners:
            raise ValueError(f"Unknown module '{m}'. Valid: {list(runners)}")
        fname, fn = runners[m]
        out_path = out_dir / fname
        if out_path.exists():
            V.log(f"[skip] {out_path} already exists (never overwritten)")
            continue
        V.log(f"=== Starting module '{m}' (smoke={args.smoke}) ===")
        t0 = time.time()
        prov = V.provenance("smoke" if args.smoke else "full", {"module": m, "smoke": args.smoke})
        prov["script"] = "analysis/sensitivity_sweeps_and_controls.py"
        prov["script_sha256"] = V.file_sha256(Path(__file__))
        res = fn(args.smoke)
        prov["runtime_s"] = round(time.time() - t0, 1)
        V.write_new_json(out_path, {"provenance": prov, "result": res})
        V.log(f"=== Finished '{m}' in {prov['runtime_s']:.1f}s -> {out_path} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
