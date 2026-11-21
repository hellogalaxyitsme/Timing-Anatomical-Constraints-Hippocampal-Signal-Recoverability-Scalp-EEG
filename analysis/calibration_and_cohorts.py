"""Calibration simulations and first-pass cohort analyses (four checkpointed modules).

  1  r1_synthetic_and_forward.json  conditioning-bound checks (10,000 random PSD matrices), multi-generator hippocampal
                                    phase simulations, 50-anatomy leave-one-out source-mixture uncertainty, and the
                                    200-replication finite-sample Monte Carlo calibration
  2  r2_wm_reconciled.json          ds004752 working memory with within-session refitted surrogates (B = 400),
                                    product-null group tests, and patient-level bootstrap CIs
  3  r3_ccep_controls.json          ccepcoreg controls: fold-internal PCA, matched 275-ms windows, template checks
  4  r4_ied_and_units.json          hippocampal units (d76994), mesial IEDs, and 256-channel focal IEDs with
                                    training-fold template subtraction

Uses a CUDA GPU through PyTorch for batched surrogates when available.
Output: results/calibration/ (one checkpoint per module plus calibration_summary.json).
Usage:  python analysis/calibration_and_cohorts.py
"""

from __future__ import annotations
import glob
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recoverability import assert_output_path_safe
from recoverability import paths as data_paths
from recoverability.derivations import canonical_channel_name, avg_ref_basis, apply_avg_ref, harmonize_epoch_pair, detect_clean_epochs
from recoverability.spectra import multitaper_fft, cross_spectra_from_tapers, extract_band_envelopes
from recoverability.nulls import orthonormalize_real_basis, project_NAT, project_NA, project_NAT_loose
from recoverability.crossval import make_folds, compute_debiased_metric, cv_decompose
from recoverability.io_datasets import (
    list_ds004752_sessions,
    load_ds004752_session,
    load_boran_nix_session,
    load_koessler_networks,
    load_coreg_spikes_run,
)
from recoverability.stats import sign_flip_test, bootstrap_ci, holm_bonferroni


# ---------------------------------------------------------------------------
# Fast GPU-vectorized refitted surrogate engine (includes exact refitted NT_tau & Delta_{A,eta})
# ---------------------------------------------------------------------------

def batched_refitted_surrogates_gpu(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    folds: list[np.ndarray],
    session_blocks: list[np.ndarray] | None = None,
    basis: np.ndarray | None = None,
    max_pca_rank: int | None = 28,
    tau_max_s: float = 0.050,
    n_perm: int = 400,
    seed: int = 20261119,
) -> dict:
    """Compute observed CV decomposition + within-session refitted surrogates for ALL cones on GPU."""
    obs = cv_decompose(
        Y_b, H_b, f_band, band=(float(f_band[0]), float(f_band[-1])),
        basis=basis, fold_mode="contiguous", max_pca_rank=max_pca_rank,
        tau_max_s=tau_max_s, include_loose_cones=True,
    )
    L, K, F, M = Y_b.shape
    rng = np.random.default_rng(seed)

    # Generate permutations strictly WITHIN session blocks (or within each fold bucket's session slice)
    # so cross-session scalp covariance differences are preserved
    perms = np.zeros((n_perm, L), dtype=np.int64)
    if session_blocks is not None and len(session_blocks) > 0:
        for b_i in range(n_perm):
            p = np.arange(L, dtype=np.int64)
            for sb in session_blocks:
                p[sb] = rng.permutation(sb)
            perms[b_i] = p
    else:
        for b_i in range(n_perm):
            perms[b_i] = rng.permutation(L)

    # Fit pooled empirical-Bayes shrunk null transfers for residual generation
    from recoverability.surrogates import _fit_pooled_null_transfer
    T_nt = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT", basis=None, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s)
    T_tau = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT_tau", basis=None, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s)
    T_ntl = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT_loose", basis=None, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s)
    T_na = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NA", basis=basis, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s) if basis is not None else None

    # High-dimensional fallback (M > max_pca_rank) runs exact per-permutation cv_decompose (refits U_cd on CD)
    if max_pca_rank is not None and M > max_pca_rank:
        n_hd = min(n_perm, 200)
        s_tot = np.zeros(n_hd)
        s_nt = np.zeros(n_hd)
        s_tau = np.zeros(n_hd)
        s_ntl = np.zeros(n_hd)
        for i in range(n_hd):
            pi = perms[i]
            r0 = cv_decompose(Y_b, H_b[pi], f_band, band=(float(f_band[0]), float(f_band[-1])), basis=None, max_pca_rank=max_pca_rank, include_loose_cones=False)
            s_tot[i] = r0["total"]
            Y_nt = H_b[:, :, :, None] * T_nt[None, None, :, :] + (Y_b - H_b[:, :, :, None] * T_nt[None, None, :, :])[pi]
            s_nt[i] = cv_decompose(Y_nt, H_b, f_band, band=(float(f_band[0]), float(f_band[-1])), basis=None, max_pca_rank=max_pca_rank, include_loose_cones=False)["cert"]["NT"]
            Y_tau = H_b[:, :, :, None] * T_tau[None, None, :, :] + (Y_b - H_b[:, :, :, None] * T_tau[None, None, :, :])[pi]
            s_tau[i] = cv_decompose(Y_tau, H_b, f_band, band=(float(f_band[0]), float(f_band[-1])), basis=None, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s, include_loose_cones=False)["cert"]["NT_tau"]
            Y_ntl = H_b[:, :, :, None] * T_ntl[None, None, :, :] + (Y_b - H_b[:, :, :, None] * T_ntl[None, None, :, :])[pi]
            s_ntl[i] = cv_decompose(Y_ntl, H_b, f_band, band=(float(f_band[0]), float(f_band[-1])), basis=None, max_pca_rank=max_pca_rank, include_loose_cones=True)["cert"]["NT_loose"]
        surr = {"total": s_tot, "NT": s_nt, "NT_tau": s_tau, "NT_loose": s_ntl}
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=dev)
        Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=dev)
        perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
        B_orth = orthonormalize_real_basis(basis) if basis is not None else None
        B_t = torch.as_tensor(B_orth, dtype=torch.float64, device=dev) if B_orth is not None else None
        B_tc = B_t.to(torch.complex128) if B_t is not None else None
        eye_m = torch.eye(M, dtype=torch.complex128, device=dev)[None, None, :, :]

        # Dense 0.25 ms tau grid across [-tau_max_s, +tau_max_s] (401 points -> < 1e-4 delay discretization error)
        taus = torch.linspace(-tau_max_s, tau_max_s, 401, dtype=torch.float64, device=dev)
        f_t = torch.as_tensor(f_band, dtype=torch.float64, device=dev)
        rot_grid = torch.exp(1j * (2.0 * np.pi * f_t[:, None] * taus[None, :]).to(torch.complex128))  # (F, G)

        # 1. Total R^2 surrogates
        tot_acc = torch.zeros(n_perm, dtype=torch.float64, device=dev)
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
                a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=dev)
                b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=dev)
                k_cd = int(len(cd_ix) * K)
                Y_cd = Yt[cd_ix].reshape(k_cd, F, M)
                Syy_cd = torch.einsum("nfi,nfj->fij", Y_cd, torch.conj(Y_cd)) / k_cd
                tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / M
                Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, None, None] * eye_m[0]
                wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                W_cd = wf * torch.linalg.inv(Syy_reg)
                k_a, k_b = int(len(a_ix) * K), int(len(b_ix) * K)
                for st in range(0, n_perm, 100):
                    ed = min(n_perm, st + 100)
                    pb = perms_t[st:ed]
                    H_p_cd = Ht[pb[:, cd_ix]]
                    sh2 = torch.sum(torch.mean(torch.abs(H_p_cd.reshape(ed - st, k_cd, F)) ** 2, dim=1), dim=1)
                    SA = torch.einsum("lkfi,plkf->pfi", Yt[a_ix], torch.conj(Ht[pb[:, a_ix]])) / k_a
                    SB = torch.einsum("lkfi,plkf->pfi", Yt[b_ix], torch.conj(Ht[pb[:, b_ix]])) / k_b
                    tot_acc[st:ed] += torch.real(torch.einsum("pfi,fij,pfj->pf", torch.conj(SA), W_cd, SB)).sum(dim=1) / sh2

        surr = {"total": (tot_acc / 6.0).cpu().numpy()}

        # 2. Refitted residual surrogates per cone (NT, NT_tau with refitted tau/phi0, NT_loose, NA, NA_robust)
        null_specs = [("NT", T_nt), ("NT_tau", T_tau), ("NT_loose", T_ntl)]
        if T_na is not None:
            null_specs.append(("NA_both", T_na))

        batch_sz = 32
        for k_name, T_np in null_specs:
            T_t = torch.as_tensor(T_np, dtype=torch.complex128, device=dev)
            H_pred = Ht[:, :, :, None] * T_t[None, None, :, :]
            Xi = Yt - H_pred
            arr1 = np.zeros(n_perm, dtype=np.float64)
            arr2 = np.zeros(n_perm, dtype=np.float64) if k_name == "NA_both" else None

            for st in range(0, n_perm, batch_sz):
                ed = min(n_perm, st + batch_sz)
                pb = perms_t[st:ed]
                Bc = ed - st
                acc1 = torch.zeros(Bc, dtype=torch.float64, device=dev)
                acc2 = torch.zeros(Bc, dtype=torch.float64, device=dev) if k_name == "NA_both" else None

                for a_i in range(4):
                    for b_i in range(a_i + 1, 4):
                        c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                        cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
                        a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=dev)
                        b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=dev)
                        c_ix = torch.as_tensor(folds[c_i], dtype=torch.long, device=dev)
                        d_ix = torch.as_tensor(folds[d_i], dtype=torch.long, device=dev)

                        k_cd = int(len(cd_ix) * K)
                        inv_sh2 = 1.0 / float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
                        Y_cd_p = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(Bc, k_cd, F, M)
                        Syy_cd = torch.einsum("bnfi,bnfj->bfij", Y_cd_p, torch.conj(Y_cd_p)) / k_cd
                        tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / M
                        Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_m
                        wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                        W_cd = wf * torch.linalg.inv(Syy_reg)
                        ReW = W_cd.real

                        def _syh_f(f_ix):
                            kf = int(len(f_ix) * K)
                            Yf_p = H_pred[f_ix][None] + Xi[pb[:, f_ix]]
                            return torch.einsum("blkfi,lkf->bfi", Yf_p, torch.conj(Ht[f_ix])) / kf

                        SA = _syh_f(a_ix)
                        SB = _syh_f(b_ix)

                        if k_name == "NT":
                            PA = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            PB = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            QA, QB = SA - PA, SB - PB
                            acc1 += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                        elif k_name == "NT_tau":
                            # Refit (tau_cd, phi0_cd) strictly on CD for EVERY surrogate
                            SCD = _syh_f(cd_ix)
                            WS_cd = torch.einsum("bfij,bfj->bfi", W_cd, SCD)  # (Bc, F, M)
                            zr = WS_cd.real
                            zi = WS_cd.imag
                            gzr = torch.linalg.solve(ReW, zr.unsqueeze(-1)).squeeze(-1)
                            gzi = torch.linalg.solve(ReW, zi.unsqueeze(-1)).squeeze(-1)
                            q11 = (zr * gzr).sum(dim=-1)  # (Bc, F)
                            q22 = (zi * gzi).sum(dim=-1)
                            q12 = (zr * gzi).sum(dim=-1)
                            # Rotate by e^{i 2 pi f tau}: z_rot = (c*zr - s*zi) + i*(s*zr + c*zi)
                            cs = rot_grid.real  # (F, G)
                            sn = rot_grid.imag  # (F, G)
                            c2 = cs * cs
                            s2 = sn * sn
                            csn = cs * sn
                            m11_g = torch.einsum("bf,fg->bg", q11, c2) + torch.einsum("bf,fg->bg", q22, s2) - 2.0 * torch.einsum("bf,fg->bg", q12, csn)
                            m22_g = torch.einsum("bf,fg->bg", q11, s2) + torch.einsum("bf,fg->bg", q22, c2) + 2.0 * torch.einsum("bf,fg->bg", q12, csn)
                            m12_g = torch.einsum("bf,fg->bg", q11 - q22, csn) + torch.einsum("bf,fg->bg", q12, c2 - s2)
                            lmax_g = 0.5 * (m11_g + m22_g) + torch.sqrt(0.25 * (m11_g - m22_g) ** 2 + m12_g ** 2)
                            best_g = torch.argmax(lmax_g, dim=1)  # (Bc,)
                            tau_b = taus[best_g]
                            m11_b = m11_g[torch.arange(Bc, device=dev), best_g]
                            m22_b = m22_g[torch.arange(Bc, device=dev), best_g]
                            m12_b = m12_g[torch.arange(Bc, device=dev), best_g]
                            # Optimal phi0: maximize over e^{-i phi0} -> 0.5 * atan2(2*m12_b, m11_b - m22_b)
                            phi0_b = -0.5 * torch.atan2(2.0 * m12_b, m11_b - m22_b)
                            phase_bf = torch.exp(1j * (2.0 * np.pi * tau_b[:, None] * f_t[None, :] + phi0_b[:, None]).to(torch.complex128))  # (Bc, F)
                            SA_r = SA * phase_bf[:, :, None]
                            SB_r = SB * phase_bf[:, :, None]
                            PA_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            PB_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            PA = PA_r * torch.conj(phase_bf[:, :, None])
                            PB = PB_r * torch.conj(phase_bf[:, :, None])
                            QA, QB = SA - PA, SB - PB
                            acc1 += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                        elif k_name == "NT_loose":
                            SC = _syh_f(c_ix)
                            SD = _syh_f(d_ix)
                            def _lp(U_in):
                                WU = torch.einsum("bfij,bfj->bfi", W_cd, U_in)
                                zr, zi = WU.real, WU.imag
                                gzr = torch.linalg.solve(ReW, zr.unsqueeze(-1)).squeeze(-1)
                                gzi = torch.linalg.solve(ReW, zi.unsqueeze(-1)).squeeze(-1)
                                m11 = (zr * gzr).sum(dim=-1)
                                m22 = (zi * gzi).sum(dim=-1)
                                m12 = (zr * gzi).sum(dim=-1)
                                th = 0.5 * torch.atan2(2.0 * m12, m11 - m22)
                                beta = torch.cos(th).unsqueeze(-1) * gzr + torch.sin(th).unsqueeze(-1) * gzi
                                return torch.exp(1j * th.to(torch.complex128)).unsqueeze(-1) * beta.to(torch.complex128)
                            FC, FD = _lp(SC), _lp(SD)
                            q1 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - FC), W_cd, SB - FD)).sum(dim=1)
                            q2 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - FD), W_cd, SB - FC)).sum(dim=1)
                            acc1 += 0.5 * inv_sh2 * (q1 + q2)
                        elif k_name == "NA_both":
                            G = torch.einsum("ir,bfij,js->bfrs", B_tc, W_cd, B_tc)
                            va = torch.einsum("ir,bfij,bfj->bfr", B_tc, W_cd, SA)
                            vb = torch.einsum("ir,bfij,bfj->bfr", B_tc, W_cd, SB)
                            PA = torch.matmul(torch.linalg.solve(G, va.unsqueeze(-1)).squeeze(-1), B_tc.T)
                            PB = torch.matmul(torch.linalg.solve(G, vb.unsqueeze(-1)).squeeze(-1), B_tc.T)
                            QA, QB = SA - PA, SB - PB
                            acc1 += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)

                            eta2 = 0.065 if B_tc.shape[1] >= 3 else 0.30
                            lmax = torch.linalg.eigvalsh(Syy_cd)[..., -1]  # (Bc, F)
                            SA_par = torch.matmul(torch.matmul(SA, B_tc), B_tc.T)
                            SB_par = torch.matmul(torch.matmul(SB, B_tc), B_tc.T)
                            SA_perp = SA - SA_par
                            SB_perp = SB - SB_par
                            num_c = torch.real((torch.conj(SA_perp) * SB_perp).sum(dim=-1)) - eta2 * torch.real((torch.conj(SA_par) * SB_par).sum(dim=-1))
                            acc2 += inv_sh2 * (num_c / torch.clamp(lmax, min=1e-30)).sum(dim=1)

                arr1[st:ed] = (acc1 / 6.0).cpu().numpy()
                if acc2 is not None:
                    arr2[st:ed] = (acc2 / 6.0).cpu().numpy()

            if k_name == "NA_both":
                surr["NA"] = arr1
                surr["NA_robust"] = arr2
            else:
                surr[k_name] = arr1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pvals = {"total": float((1 + np.sum(surr["total"] >= obs["total"])) / (1 + len(surr["total"])))}
    surr_mean = {"total": float(np.mean(surr["total"]))}
    debiased = {}
    for k in ("NT", "NT_tau", "NT_loose", "NA", "NA_robust"):
        if k in obs["cert"] and k in surr:
            s_arr = surr[k]
            pvals[k] = float((1 + np.sum(s_arr >= obs["cert"][k])) / (1 + len(s_arr)))
            surr_mean[k] = float(np.mean(s_arr))
            debiased[k] = float(obs["cert"][k] - surr_mean[k])
    obs["pvals_refitted"] = pvals
    obs["surrogate_mean_refitted"] = surr_mean
    obs["cert_bias_adjusted"] = debiased
    obs["surrogate_draws"] = surr
    return obs


def group_null_resampling_test(obs_vals: np.ndarray, null_draws_list: list[np.ndarray], n_mc: int = 100000, seed: int = 42) -> dict:
    """Exact group-mean p-value by sampling one trial-permutation draw per subject (zero symmetry assumption)."""
    obs_vals = np.asarray(obs_vals, dtype=np.float64)
    N = len(obs_vals)
    obs_mean = float(np.mean(obs_vals))
    rng = np.random.default_rng(seed)
    grp_null = np.zeros(n_mc, dtype=np.float64)
    for i, nd in enumerate(null_draws_list):
        idx = rng.integers(0, len(nd), size=n_mc)
        grp_null += nd[idx]
    grp_null /= float(N)
    pval_perm = float((1 + np.sum(grp_null >= obs_mean)) / (1 + n_mc))
    ci_lo, ci_hi = bootstrap_ci(obs_vals, stat_fn=np.mean, n_boot=10000, seed=seed)
    med_lo, med_hi = bootstrap_ci(obs_vals, stat_fn=np.median, n_boot=10000, seed=seed + 1)
    sf = sign_flip_test(obs_vals, "greater")
    return {
        "n": int(N),
        "mean": obs_mean,
        "mean_ci95": [float(ci_lo), float(ci_hi)],
        "median": float(np.median(obs_vals)),
        "iqr": [float(np.percentile(obs_vals, 25)), float(np.percentile(obs_vals, 75))],
        "median_ci95": [float(med_lo), float(med_hi)],
        "n_positive": int(np.sum(obs_vals > 0)),
        "p_group_null_resampling": pval_perm,
        "null_group_mean": float(np.mean(grp_null)),
        "p_sign_flip_reference": float(sf["p_value"]),
    }


# ---------------------------------------------------------------------------
# Module 1: Synthetic & 50-HCP Forward Model Controls
# ---------------------------------------------------------------------------

def run_r1_synthetic_and_forward() -> dict:
    print("[synthetic] Running Theorem 6 universal bound check, multi-generator phase simulation, 50-HCP mixtures & 200-rep MC...")
    # 1a. Analytical counterexample + 10,000 random PSD tests
    W_ce = (1.0 / 401.0) * np.array([[404.0, -60.0], [-60.0, 1601.0]])
    S_ce = np.linalg.inv(W_ce)
    kappa_ce = float(np.linalg.eigvalsh(S_ce)[-1] / np.linalg.eigvalsh(S_ce)[0])
    s_ce = np.array([1.0, 0.1])
    eta2_ce = float(0.1 ** 2 / 1.0 ** 2)
    b_ce = np.array([[1.0], [0.0]])
    proj_ce = b_ce @ np.linalg.solve(b_ce.T @ W_ce @ b_ce, b_ce.T @ W_ce @ s_ce)
    res_ce = float(((s_ce - proj_ce) @ W_ce @ (s_ce - proj_ce)) / (s_ce @ W_ce @ s_ce))
    old_formula_ce = float((kappa_ce * eta2_ce) / (1.0 + kappa_ce * eta2_ce))
    new_bound_ce = float(min(1.0, (kappa_ce * eta2_ce) / (1.0 + eta2_ce)))

    rng = np.random.default_rng(20261120)
    n_rand = 10000
    violations_new = 0
    violations_old = 0
    for _ in range(n_rand):
        d = int(rng.choice([2, 5, 18]))
        r = 1 if d == 2 else int(rng.choice([1, 2, 4]))
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        eigs = np.exp(rng.uniform(0.0, np.log(300.0), size=d))
        Syy = Q @ np.diag(eigs) @ Q.T
        W = np.linalg.inv(Syy)
        kap = float(eigs.max() / eigs.min())
        B, _ = np.linalg.qr(rng.standard_normal((d, r)))
        c_par = B @ rng.standard_normal(r)
        c_par /= np.linalg.norm(c_par)
        perp = rng.standard_normal(d)
        perp -= B @ (B.T @ perp)
        perp /= np.linalg.norm(perp)
        eta = float(10.0 ** rng.uniform(-2.5, -0.3))
        s = c_par + eta * perp
        eta2 = eta * eta
        p_s = B @ np.linalg.solve(B.T @ W @ B, B.T @ W @ s)
        ratio = float(np.real((s - p_s).conj() @ W @ (s - p_s)) / np.real(s.conj() @ W @ s))
        if ratio > min(1.0, kap * eta2 / (1.0 + eta2)) + 1e-12:
            violations_new += 1
        if ratio > kap * eta2 / (1.0 + kap * eta2) + 1e-12:
            violations_old += 1

    # 1b. 50-HCP native-space LOO source-mixture uncertainty + multi-generator phase simulation
    import mne
    hipp_root = data_paths.HIPP_FORWARD
    subj_dirs = sorted(p for p in hipp_root.iterdir() if p.is_dir() and (p / "hippunfold-hippocampal-fixed-leadfield.npy").exists())
    canon_19 = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "A1", "A2"]
    fwd0 = mne.read_forward_solution(str(subj_dirs[0] / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    fwd_chs = fwd0["info"]["ch_names"]
    m_idx = np.array([fwd_chs.index(c) for c in canon_19], dtype=np.int64)
    U_r = avg_ref_basis(len(canon_19))  # (19, 18)
    d_ref = U_r.shape[1]

    A_list = []
    pos_list = []
    hemi_list = []
    for sd in subj_dirs:
        lf = np.asarray(np.load(sd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r")[m_idx, :], dtype=np.float64)  # (19, N_v)
        meta = np.load(sd / "hippunfold-hippocampal-source-metadata.npz")
        areas = np.asarray(meta["area_weights_m2"], dtype=np.float64)
        hemi = np.asarray(meta["hemisphere_code"])
        w_sqrt = np.sqrt(np.maximum(areas, 0.0))[None, :]
        A_ref = (U_r.T @ lf) * w_sqrt
        A_ref /= np.linalg.norm(A_ref, "fro") + 1e-30
        A_list.append(A_ref)
        hemi_list.append(hemi)
        pos_arr = None
        for pk in ("positions_m", "pos_m", "rr_m", "source_positions_m", "vertices_m"):
            if pk in meta and meta[pk].ndim == 2 and meta[pk].shape[0] == lf.shape[1]:
                pos_arr = np.asarray(meta[pk], dtype=np.float64)
                break
        if pos_arr is None:
            fw_s = mne.read_forward_solution(str(sd / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
            pos_arr = np.vstack([s["rr"][s["vertno"]] for s in fw_s["src"]]).astype(np.float64)
        pos_list.append(pos_arr)

    iso_loo, patch_loo, dipole_diff_loo, adv_loo = [], [], [], []
    for i in range(len(A_list)):
        others = np.hstack([A_list[j] for j in range(len(A_list)) if j != i])
        U, _, _ = np.linalg.svd(others, full_matrices=False)
        B4 = U[:, :4]
        P_par = B4 @ B4.T
        P_perp = np.eye(d_ref) - P_par
        Ai = A_list[i]
        # (i) Isotropic covariance Sigma_s = I (area-weighted native sheet)
        iso_loo.append(float(np.sum((P_perp @ Ai) ** 2) / np.sum((P_par @ Ai) ** 2)))
        # (ii) Smooth 10-mm hippocampal patch covariance in native 3D space
        pos = pos_list[i]
        scale_mm = 1000.0 if np.max(np.abs(pos)) < 1.0 else 1.0
        pos_mm = pos * scale_mm
        d2 = np.sum((pos_mm[:, None, :] - pos_mm[None, :, :]) ** 2, axis=-1)
        W_sm = np.exp(-d2 / (2.0 * 10.0 ** 2))
        step_v = max(1, pos_mm.shape[0] // 80)
        patch_ratios = []
        for v_c in range(0, pos_mm.shape[0], step_v):
            g_p = Ai @ W_sm[v_c]
            patch_ratios.append(float(np.sum((P_perp @ g_p) ** 2) / max(float(np.sum((P_par @ g_p) ** 2)), 1e-30)))
        patch_loo.append(float(np.median(patch_ratios)))
        # (iii) Anterior-posterior opposing anti-phase patch dipole within left hippocampus
        lh_idx = np.where(hemi_list[i] < 0)[0]
        if len(lh_idx) < 10:
            lh_idx = np.arange(pos_mm.shape[0] // 2)
        ant_v = int(lh_idx[np.argmax(pos_mm[lh_idx, 1])])
        post_v = int(lh_idx[np.argmin(pos_mm[lh_idx, 1])])
        g_ant = Ai @ W_sm[ant_v]
        g_post = Ai @ W_sm[post_v]
        g_ant /= np.linalg.norm(g_ant) + 1e-30
        g_post /= np.linalg.norm(g_post) + 1e-30
        d_ap = g_ant - g_post
        dipole_diff_loo.append(float(np.sum((P_perp @ d_ap) ** 2) / max(float(np.sum((P_par @ d_ap) ** 2)), 1e-30)))
        # (iv) Adversarial worst-case multipole in native sheet (max generalized eigenvalue in col(Ai))
        Q_ai, _ = np.linalg.qr(Ai.T, mode="reduced")  # Q_ai: (N_v, d_ref), Ai @ Q_ai spans col(Ai)
        G_basis = Ai @ Q_ai
        Uo, _ = np.linalg.qr(G_basis, mode="reduced")
        num_m = Uo.T @ P_perp @ Uo
        den_m = Uo.T @ P_par @ Uo + 1e-9 * np.eye(Uo.shape[1])
        geigs = np.linalg.eigvalsh(np.linalg.solve(den_m, num_m))
        adv_loo.append(float(np.max(np.real(geigs))))

    # 1c. Multi-generator hippocampal internal phase gradient (Critique 1.A)
    A0 = A_list[0]
    pos0 = pos_list[0] * (1000.0 if np.max(np.abs(pos_list[0])) < 1.0 else 1.0)
    d2_0 = np.sum((pos0[:, None, :] - pos0[None, :, :]) ** 2, axis=-1)
    W0_sm = np.exp(-d2_0 / (2.0 * 10.0 ** 2))
    lh0 = np.where(hemi_list[0] < 0)[0]
    rh0 = np.where(hemi_list[0] > 0)[0]
    a1 = A0 @ W0_sm[int(lh0[np.argmax(pos0[lh0, 1])])]  # Left anterior hippocampal patch
    a2 = A0 @ W0_sm[int(rh0[np.argmin(pos0[rh0, 1])])]  # Right posterior hippocampal patch
    a1 /= np.linalg.norm(a1)
    a2 /= np.linalg.norm(a2)
    B_true2 = orthonormalize_real_basis(np.column_stack([a1, a2]))
    U49, _, _ = np.linalg.svd(np.hstack(A_list[1:]), full_matrices=False)
    B4_loo = U49[:, :4]

    fs = 200.0
    N_t = 800  # 4s epochs
    L_mg = 120
    t_grid = np.arange(N_t) / fs
    multigen_rows = []
    for deg in [0, 30, 60, 90]:
        rng_m = np.random.default_rng(1000 + deg)
        rad = np.deg2rad(deg)
        y_ep = np.zeros((L_mg, N_t, d_ref))
        h_ep = np.zeros((L_mg, N_t))
        # Colored spatial noise
        M_bg = rng_m.standard_normal((8, d_ref))
        for l_i in range(L_mg):
            f0 = 6.5 + rng_m.uniform(-0.8, 0.8)
            ph0 = rng_m.uniform(0, 2 * np.pi)
            env = 1.0 + 0.3 * np.sin(2 * np.pi * 0.5 * t_grid + rng_m.uniform(0, 2 * np.pi))
            s1 = env * np.cos(2 * np.pi * f0 * t_grid + ph0) + 0.35 * rng_m.standard_normal(N_t)
            s2 = env * np.cos(2 * np.pi * f0 * t_grid + ph0 - rad) + 0.35 * rng_m.standard_normal(N_t)
            bg_lat = rng_m.standard_normal((N_t, 8))
            xi = bg_lat @ M_bg + 0.25 * rng_m.standard_normal((N_t, d_ref))
            y_ep[l_i] = 0.55 * np.outer(s1, a1) + 0.55 * np.outer(s2, a2) + xi
            h_ep[l_i] = s1 + 0.15 * rng_m.standard_normal(N_t)
        Yt, Ht, fq = multitaper_fft(y_ep, h_ep, fs, nw=2.5, k_tapers=4)
        bm_mg = (fq >= 2.0) & (fq <= 45.0)
        inf_exact = batched_refitted_surrogates_gpu(Yt[:, :, bm_mg, :], Ht[:, :, bm_mg], fq[bm_mg], make_folds(L_mg, 4), basis=B_true2, n_perm=200, seed=50 + deg)
        cv_loo = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0), basis=B4_loo)
        multigen_rows.append({
            "phase_lag_deg": deg,
            "R2_total": inf_exact["total"],
            "incomp_NT": inf_exact["cert"]["NT"],
            "incomp_NT_tau": inf_exact["cert"]["NT_tau"],
            "incomp_NT_loose_bc": inf_exact["cert_bias_adjusted"]["NT_loose"],
            "incomp_NA_exact2": inf_exact["cert"]["NA"],
            "incomp_NA_loo_B4": cv_loo["cert"]["NA"],
            "delta_A_eta_loo_B4": cv_loo["cert"]["NA_robust"],
        })

    # 1d. 200-replication Monte Carlo finite-sample null calibration (L=48, d=18, pure conduction H0)
    n_rep = 200
    L_mc = 48
    N_mc = 400  # 2s at 200 Hz, K=4 -> K_eff = 96 on CD
    B_mc = B4_loo
    a_true = B_mc @ np.array([0.7, -0.5, 0.4, 0.2])
    a_true /= np.linalg.norm(a_true)
    M_cov = np.random.default_rng(77).standard_normal((10, d_ref))
    mc_plug_nt, mc_undeb_nt, mc_raw_ntl, mc_eb_ntl, mc_split_tau, mc_split_nt, mc_split_na = [], [], [], [], [], [], []
    mc_p_nt, mc_p_tau, mc_p_na = [], [], []

    for r_i in range(n_rep):
        rg = np.random.default_rng(5000 + r_i)
        y_m = np.zeros((L_mc, N_mc, d_ref))
        h_m = np.zeros((L_mc, N_mc))
        for l_i in range(L_mc):
            s = np.cos(2 * np.pi * 7.0 * np.arange(N_mc) / fs + rg.uniform(0, 2 * np.pi)) + 0.8 * rg.standard_normal(N_mc)
            xi = rg.standard_normal((N_mc, 10)) @ M_cov + 0.3 * rg.standard_normal((N_mc, d_ref))
            y_m[l_i] = 0.45 * np.outer(s, a_true) + xi
            h_m[l_i] = s + 0.2 * rg.standard_normal(N_mc)
        Yt, Ht, fq = multitaper_fft(y_m, h_m, fs, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        # Plug-in MIM / NT
        Syy_all, Syh_all, Shh_all, ke_all = cross_spectra_from_tapers(Yb, Hb)
        W_plug = np.linalg.inv(Syy_all + 1e-9 * np.eye(d_ref)[None])
        P_plug = project_NAT(Syh_all, W_plug, basis=None)
        Q_plug = Syh_all - P_plug
        mc_plug_nt.append(float(np.sum(np.real(np.einsum("fi,fij,fj->f", Q_plug.conj(), W_plug, Q_plug))) / np.sum(Shh_all)))
        # Un-debiased total minus dc (Wishart factor omitted -> inflated total/residual scale)
        folds_m = make_folds(L_mc, 4)
        inf_m = batched_refitted_surrogates_gpu(Yb, Hb, fb, folds_m, basis=B_mc, n_perm=100, seed=9000 + r_i)
        mc_raw_ntl.append(inf_m["cert"]["NT_loose"])
        mc_eb_ntl.append(inf_m["cert_bias_adjusted"]["NT_loose"])
        mc_split_tau.append(inf_m["cert"]["NT_tau"])
        mc_split_nt.append(inf_m["cert"]["NT"])
        mc_split_na.append(inf_m["cert"]["NA"])
        mc_p_nt.append(inf_m["pvals_refitted"]["NT"])
        mc_p_tau.append(inf_m["pvals_refitted"]["NT_tau"])
        mc_p_na.append(inf_m["pvals_refitted"]["NA"])
        # Un-debiased Wiener R2 inflation vs population R2 (or naive 4-fold subtraction without Wishart factor)
        wf_inv = float((L_mc // 2) * 4) / float((L_mc // 2) * 4 - d_ref)
        mc_undeb_nt.append(float(inf_m["total"] * (wf_inv - 1.0)))

    def _sum_mc(arr):
        a = np.asarray(arr, dtype=np.float64) * 100.0
        return {
            "mean_pct": float(np.mean(a)),
            "sd_pct": float(np.std(a, ddof=1)),
            "se_pct": float(np.std(a, ddof=1) / np.sqrt(len(a))),
            "ci95_pct": [float(np.mean(a) - 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))), float(np.mean(a) + 1.96 * np.std(a, ddof=1) / np.sqrt(len(a)))],
        }

    return {
        "theorem6_counterexample_and_bound": {
            "counterexample_kappa": kappa_ce,
            "counterexample_eta2": eta2_ce,
            "actual_residual_fraction": res_ce,
            "eigenvector_aligned_formula": old_formula_ce,
            "proved_universal_bound": new_bound_ce,
            "random_10000_violations_universal_bound": violations_new,
            "random_10000_exceed_aligned_formula": violations_old,
        },
        "source_mixture_50hcp_loo": {
            "isotropic_sheet": {"median": float(np.median(iso_loo)), "p95": float(np.percentile(iso_loo, 95)), "max": float(np.max(iso_loo))},
            "smooth_10mm_patch": {"median": float(np.median(patch_loo)), "p95": float(np.percentile(patch_loo, 95)), "max": float(np.max(patch_loo))},
            "ant_post_antiphase_dipole": {"median": float(np.median(dipole_diff_loo)), "p95": float(np.percentile(dipole_diff_loo, 95)), "max": float(np.max(dipole_diff_loo))},
            "adversarial_worst_multipole": {"median": float(np.median(adv_loo)), "p95": float(np.percentile(adv_loo, 95)), "max": float(np.max(adv_loo))},
        },
        "multigenerator_hippocampal_phase_gradient": multigen_rows,
        "mc_200rep_null_calibration": {
            "n_rep": n_rep,
            "L": L_mc,
            "d_ref": d_ref,
            "K_eff_CD": (L_mc // 2) * 4,
            "plug_in_MIM_NT": _sum_mc(mc_plug_nt),
            "undeBiased_wishart_inflation": _sum_mc(mc_undeb_nt),
            "raw_4fold_NT_loose": _sum_mc(mc_raw_ntl),
            "eb_centered_NT_loose": _sum_mc(mc_eb_ntl),
            "split_refitted_NT_tau": _sum_mc(mc_split_tau),
            "split_NT": _sum_mc(mc_split_nt),
            "split_NA": _sum_mc(mc_split_na),
            "fpr_alpha_005": {
                "NT": float(np.mean(np.array(mc_p_nt) <= 0.05)),
                "NT_tau_refitted": float(np.mean(np.array(mc_p_tau) <= 0.05)),
                "NA": float(np.mean(np.array(mc_p_na) <= 0.05)),
            },
        },
    }


# ---------------------------------------------------------------------------
# Module 2: Reconciled OpenNeuro ds004752 Working-Memory Analysis + Exact Group Null Resampling
# ---------------------------------------------------------------------------

def run_r2_wm_reconciliation(n_perm: int = 400) -> dict:
    print(f"[wm-cohort] Running reconciled 14-patient ds004752 analysis with within-session refitted surrogates (B={n_perm})...")
    cfg = json.loads((ROOT / "configs" / "confirm_frozen.json").read_text(encoding="utf-8"))
    sub_meta = json.loads((ROOT / "results" / "forward_subspaces" / "subspace_summary.json").read_text(encoding="utf-8"))
    npz = np.load(ROOT / "results" / "forward_subspaces" / "montage_subspaces_50hcp.npz")
    subspace_by_key = {}
    for row in sub_meta["subspaces"]:
        if row["hemisphere"] == "bilateral":
            subspace_by_key[row["montage_key"]] = np.asarray(npz[f"{row['tag']}_bilateral__basis_r_star"], dtype=np.float64)

    sessions = list_ds004752_sessions()
    by_sub: dict[str, list[dict]] = {}
    for s in sessions:
        by_sub.setdefault(s["subject"], []).append(s)

    fs_t = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    pats_out = []

    from concurrent.futures import ThreadPoolExecutor
    pat_cache_dir = ROOT / "results" / "calibration" / "r2_patients"
    assert_output_path_safe(pat_cache_dir)
    pat_cache_dir.mkdir(parents=True, exist_ok=True)

    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        p_cache = pat_cache_dir / f"{sub}.npz"
        p_json = pat_cache_dir / f"{sub}.json"
        if p_cache.exists() and p_json.exists():
            rec = json.loads(p_json.read_text(encoding="utf-8"))
            npz_s = np.load(p_cache)
            rec["_surr"] = {k: np.asarray(npz_s[k], dtype=np.float64) for k in npz_s.files}
            pats_out.append(rec)
            print(f"  [Cached] {sub}: tot={rec['R2_total']*100:.2f}%, NT_tau={rec['incomp_NT_tau']*100:.2f}%")
            continue
        with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
            loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
        pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == "Hipp"} for ld in loaded]
        shared_bp = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets))) if pair_sets else []
        if not shared_bp:
            continue
        common_canon = list(loaded[0]["eeg_canonical"])
        for ld in loaded[1:]:
            common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
        m_key = "__".join(common_canon)
        B_r = subspace_by_key[m_key]  # already in (d, r_star) average-ref space!

        # Sort pure_roi first (exact match to wm_baseline.py)
        bp_ordered = sorted(shared_bp, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))
        bp_selected = bp_ordered[:4]

        # Count clean audited trials vs fold-balanced retained trials
        n_clean_audited = 0
        pair_metrics = []
        pair_nulls: dict[str, list[np.ndarray]] = {"total": [], "NT": [], "NT_tau": [], "NT_loose": [], "NA": [], "NA_robust": []}

        for bp_i, bp_name in enumerate(bp_selected):
            fb_y = [[], [], [], []]
            fb_h = [[], [], [], []]
            ses_clean_sum = 0
            for ld, ps in zip(loaded, pair_sets):
                if ld["y_epochs"].shape[0] == 0:
                    continue
                pi = ps[bp_name]
                c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
                yf, hf = harmonize_epoch_pair(
                    ld["y_epochs"][:, :, c_idx],
                    ld["ieeg_epochs"][:, :, pi["idx1"]] - ld["ieeg_epochs"][:, :, pi["idx2"]],
                    ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi,
                )
                cl = detect_clean_epochs(yf, hf)
                ses_clean_sum += int(cl.sum())
                if cl.sum() < 12:
                    continue
                yc, hc = yf[cl], hf[cl]
                yc /= float(np.sqrt(np.mean(yc ** 2))) + 1e-12
                hc /= float(np.sqrt(np.mean(hc ** 2))) + 1e-12
                n_s = yc.shape[0]
                guard = 1 if n_s >= 20 else 0
                b_sz = (n_s - 3 * guard) // 4
                if b_sz < 2:
                    continue
                for kf in range(4):
                    st_k = kf * (b_sz + guard)
                    fb_y[kf].append(yc[st_k : st_k + b_sz])
                    fb_h[kf].append(hc[st_k : st_k + b_sz])

            if bp_i == 0:
                n_clean_audited = ses_clean_sum

            # Build session_blocks index list inside concatenated array so permutations stay strictly within-session & within-fold-bucket
            ses_blocks = []
            cur = 0
            for kf in range(4):
                for arr_s in fb_y[kf]:
                    ln = arr_s.shape[0]
                    ses_blocks.append(np.arange(cur, cur + ln, dtype=np.int64))
                    cur += ln

            y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
            h_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_h], axis=0)
            yr, _ = apply_avg_ref(y_cat)
            Yt, Ht, fq = multitaper_fft(yr, h_cat, fs_t, nw=2.5, k_tapers=4)
            bm = (fq >= 2.0) & (fq <= 45.0)
            inf = batched_refitted_surrogates_gpu(
                Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], make_folds(yr.shape[0], 4),
                session_blocks=ses_blocks, basis=B_r, max_pca_rank=None,
                tau_max_s=0.050, n_perm=n_perm, seed=20261118 + p_idx * 10 + bp_i,
            )
            # Theta (4-8 Hz) envelope modulation recoverability & timing-incompatible component (0.5-10 Hz)
            yp_th, hp_th = extract_band_envelopes(y_cat, h_cat, fs_t, carrier_band=(4.0, 8.0))
            ypr_th, _ = apply_avg_ref(yp_th)
            Yt_env, Ht_env, fq_env = multitaper_fft(ypr_th, hp_th, fs_t, nw=2.0, k_tapers=3)
            bm_env = (fq_env >= 0.5) & (fq_env <= 10.0)
            inf_env = batched_refitted_surrogates_gpu(
                Yt_env[:, :, bm_env, :], Ht_env[:, :, bm_env], fq_env[bm_env], make_folds(yr.shape[0], 4),
                session_blocks=ses_blocks, basis=None, max_pca_rank=None,
                tau_max_s=0.250, n_perm=n_perm, seed=20261900 + p_idx * 10 + bp_i,
            )
            pair_metrics.append({
                "bipolar_name": bp_name,
                "mid_mni": [round(float(x), 2) for x in pair_sets[0][bp_name]["mid_mni"]],
                "n_trials_retained": int(yr.shape[0]),
                "R2_total": inf["total"],
                "incomp_NT": inf["cert"]["NT"],
                "incomp_NT_tau": inf["cert"]["NT_tau"],
                "incomp_NT_tau_bc": inf["cert_bias_adjusted"]["NT_tau"],
                "incomp_NT_loose_bc": inf["cert_bias_adjusted"]["NT_loose"],
                "incomp_NA_unreg": inf["cert"]["NA"],
                "delta_A_eta": inf["cert"]["NA_robust"],
                "theta_env_R2_total": inf_env["total"],
                "theta_env_incomp_NT_tau": inf_env["cert"]["NT_tau"],
                "pvals_refitted": inf["pvals_refitted"],
            })
            for k in ("total", "NT", "NT_tau", "NT_loose", "NA", "NA_robust"):
                pair_nulls[k].append(inf["surrogate_draws"][k])
            pair_nulls.setdefault("theta_env_total", []).append(inf_env["surrogate_draws"]["total"])
            pair_nulls.setdefault("theta_env_NT_tau", []).append(inf_env["surrogate_draws"]["NT_tau"])

        # Patient-level statistic = arithmetic mean across analyzed hippocampal bipolar pairs
        # Patient-level surrogate draw b = arithmetic mean across pairs under synchronized permutation index b
        pat_surr = {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in pair_nulls.items()}
        r2_tot = float(np.mean([pm["R2_total"] for pm in pair_metrics]))
        nt_val = float(np.mean([pm["incomp_NT"] for pm in pair_metrics]))
        tau_val = float(np.mean([pm["incomp_NT_tau"] for pm in pair_metrics]))
        tau_bc = float(np.mean([pm["incomp_NT_tau_bc"] for pm in pair_metrics]))
        ntl_bc = float(np.mean([pm["incomp_NT_loose_bc"] for pm in pair_metrics]))
        na_unr = float(np.mean([pm["incomp_NA_unreg"] for pm in pair_metrics]))
        d_a_eta = float(np.mean([pm["delta_A_eta"] for pm in pair_metrics]))
        env_tot = float(np.mean([pm["theta_env_R2_total"] for pm in pair_metrics]))
        env_tau = float(np.mean([pm["theta_env_incomp_NT_tau"] for pm in pair_metrics]))

        pat_pvals = {
            "total": float((1 + np.sum(pat_surr["total"] >= r2_tot)) / (1 + n_perm)),
            "NT": float((1 + np.sum(pat_surr["NT"] >= nt_val)) / (1 + n_perm)),
            "NT_tau": float((1 + np.sum(pat_surr["NT_tau"] >= tau_val)) / (1 + n_perm)),
            "NT_loose": float((1 + np.sum((pat_surr["NT_loose"] - np.mean(pat_surr["NT_loose"])) >= ntl_bc)) / (1 + n_perm)),
            "NA_unreg": float((1 + np.sum(pat_surr["NA"] >= na_unr)) / (1 + n_perm)),
            "delta_A_eta": float((1 + np.sum(pat_surr["NA_robust"] >= d_a_eta)) / (1 + n_perm)),
            "theta_env_total": float((1 + np.sum(pat_surr["theta_env_total"] >= env_tot)) / (1 + n_perm)),
            "theta_env_NT_tau": float((1 + np.sum(pat_surr["theta_env_NT_tau"] >= env_tau)) / (1 + n_perm)),
        }
        split_lbl = "Discovery" if int(sub.split("-")[1]) <= 5 else "Evaluation"
        n_ret = int(pair_metrics[0]["n_trials_retained"])
        k_eff_cd = (n_ret // 2) * 4
        d_dim = len(common_canon) - 1
        rec = {
            "subject": sub,
            "split": split_lbl,
            "n_sessions": len(s_list),
            "n_eeg_channels": len(common_canon),
            "d_avg_ref": d_dim,
            "full_montage": len(common_canon) >= 18,
            "r_star": int(B_r.shape[1]),
            "n_hipp_pairs_total": len(bp_ordered),
            "n_hipp_pairs_analyzed": len(pair_metrics),
            "hipp_pairs_analyzed": [pm["bipolar_name"] for pm in pair_metrics],
            "n_trials_clean_audited": int(n_clean_audited),
            "n_trials_retained": n_ret,
            "K_eff_CD": k_eff_cd,
            "wishart_factor": round(float(k_eff_cd - d_dim) / float(k_eff_cd), 4),
            "R2_total": r2_tot,
            "incomp_NT": nt_val,
            "incomp_NT_tau": tau_val,
            "incomp_NT_tau_bc": tau_bc,
            "incomp_NT_loose_bc": ntl_bc,
            "compat_NT_tau": float(r2_tot - tau_val),
            "incomp_NA_unreg": na_unr,
            "delta_A_eta": d_a_eta,
            "theta_env_R2_total": env_tot,
            "theta_env_incomp_NT_tau": env_tau,
            "first_pair_R2_total": float(pair_metrics[0]["R2_total"]),
            "first_pair_NT_tau": float(pair_metrics[0]["incomp_NT_tau"]),
            "patient_pvals": pat_pvals,
            "pairs": pair_metrics,
            "_surr": pat_surr,
        }
        rec_to_save = {k: v for k, v in rec.items() if k != "_surr"}
        assert_output_path_safe(p_json)
        assert_output_path_safe(p_cache)
        p_json.write_text(json.dumps(rec_to_save, indent=2), encoding="utf-8")
        np.savez_compressed(p_cache, **pat_surr)
        pats_out.append(rec)
        print(
            f"  {sub} ({split_lbl}, {len(common_canon)}ch, audited={n_clean_audited}, retained={n_ret}): "
            f"tot={r2_tot*100:.2f}% (p={pat_pvals['total']:.4f}), NT_tau={tau_val*100:.2f}% (p={pat_pvals['NT_tau']:.4f}), "
            f"Delta_A={d_a_eta*100:+.3f}% (p={pat_pvals['delta_A_eta']:.4f})"
        )

    def _summarize_subset(sub_pats: list[dict], seed0: int = 100) -> dict:
        out_s = {
            "n_patients": len(sub_pats),
            "sum_trials_audited": int(sum(p["n_trials_clean_audited"] for p in sub_pats)),
            "sum_trials_retained": int(sum(p["n_trials_retained"] for p in sub_pats)),
        }
        for idx_m, (m_key, s_key, p_key) in enumerate([
            ("R2_total", "total", "total"),
            ("incomp_NT", "NT", "NT"),
            ("incomp_NT_tau", "NT_tau", "NT_tau"),
            ("incomp_NT_loose_bc", "NT_loose", "NT_loose"),
            ("delta_A_eta", "NA_robust", "delta_A_eta"),
            ("theta_env_R2_total", "theta_env_total", "theta_env_total"),
            ("theta_env_incomp_NT_tau", "theta_env_NT_tau", "theta_env_NT_tau"),
        ]):
            vals = np.array([p[m_key] for p in sub_pats], dtype=np.float64)
            nulls = [
                (p["_surr"][s_key] - np.mean(p["_surr"][s_key])) if m_key == "incomp_NT_loose_bc" else p["_surr"][s_key]
                for p in sub_pats
            ]
            g = group_null_resampling_test(vals, nulls, n_mc=100000, seed=seed0 + idx_m)
            g["n_indiv_sig_p005"] = int(sum(1 for p in sub_pats if p["patient_pvals"][p_key] <= 0.05))
            out_s[m_key] = g

        # Ratio of group means & median of patient ratios with 10,000-draw patient bootstrap 95% CI
        rng_b = np.random.default_rng(seed0 + 99)
        tot_v = np.array([p["R2_total"] for p in sub_pats])
        tau_v = np.array([p["incomp_NT_tau"] for p in sub_pats])
        nt_v = np.array([p["incomp_NT"] for p in sub_pats])
        boot_ix = rng_b.integers(0, len(sub_pats), size=(10000, len(sub_pats)))
        rat_tau_boot = np.mean(tau_v[boot_ix], axis=1) / np.maximum(np.mean(tot_v[boot_ix], axis=1), 1e-12)
        rat_nt_boot = np.mean(nt_v[boot_ix], axis=1) / np.maximum(np.mean(tot_v[boot_ix], axis=1), 1e-12)
        indiv_rat_tau = tau_v / np.maximum(tot_v, 1e-12)
        out_s["ratio_of_means_NT_tau_over_total"] = {
            "point": float(np.mean(tau_v) / np.mean(tot_v)),
            "ci95": [float(np.percentile(rat_tau_boot, 2.5)), float(np.percentile(rat_tau_boot, 97.5))],
        }
        out_s["ratio_of_means_NT_over_total"] = {
            "point": float(np.mean(nt_v) / np.mean(tot_v)),
            "ci95": [float(np.percentile(rat_nt_boot, 2.5)), float(np.percentile(rat_nt_boot, 97.5))],
        }
        out_s["patient_level_share_NT_tau"] = {
            "mean": float(np.mean(indiv_rat_tau)),
            "median": float(np.median(indiv_rat_tau)),
            "iqr": [float(np.percentile(indiv_rat_tau, 25)), float(np.percentile(indiv_rat_tau, 75))],
        }
        return out_s

    disc = [p for p in pats_out if p["split"] == "Discovery"]
    conf = [p for p in pats_out if p["split"] == "Evaluation"]
    conf_full = [p for p in conf if p["full_montage"]]
    all_full = [p for p in pats_out if p["full_montage"]]
    all_sparse = [p for p in pats_out if not p["full_montage"]]

    grp_disc = _summarize_subset(disc, 100)
    grp_conf = _summarize_subset(conf, 200)
    grp_conf_full = _summarize_subset(conf_full, 300)
    grp_all = _summarize_subset(pats_out, 400)
    grp_full = _summarize_subset(all_full, 500)
    grp_sparse = _summarize_subset(all_sparse, 600)

    # Holm-Bonferroni on Evaluation primary family (H1: R2_total, H2: incomp_NT_tau, H3: delta_A_eta on full montage)
    p_h1 = grp_conf["R2_total"]["p_group_null_resampling"]
    p_h2 = grp_conf["incomp_NT_tau"]["p_group_null_resampling"]
    p_h3 = grp_conf_full["delta_A_eta"]["p_group_null_resampling"]
    holm_conf = holm_bonferroni({
        "H1_R2_total": p_h1,
        "H2_incomp_NT_tau": p_h2,
        "H3_delta_A_eta_full": p_h3,
    })

    for p in pats_out:
        p.pop("_surr", None)

    return {
        "cohort_subsets": {
            "discovery_N5": grp_disc,
            "evaluation_N9": grp_conf,
            "evaluation_full_N6": grp_conf_full,
            "pooled_all_N14": grp_all,
            "pooled_full_N9": grp_full,
            "pooled_sparse_N5": grp_sparse,
        },
        "evaluation_holm_adjusted_p": holm_conf,
        "patients": pats_out,
    }


# ---------------------------------------------------------------------------
# Module 3: Stimulation CCEP Controls (Matched Windows, Fold-Internal PCA, Template & Hipp-Stim Checks)
# ---------------------------------------------------------------------------

def is_hipp_mni(xyz: tuple[float, float, float]) -> bool:
    x, y, z = xyz
    return (16.0 <= abs(x) <= 35.0) and (-42.0 <= y <= -7.0) and (-28.0 <= z <= -5.0)


def run_r3_ccep_controls() -> dict:
    print("[ccep] Running ccepcoreg controls: fold-internal PCA, matched 275-ms windows, template check & hipp-stim runs...")
    root = (data_paths.CCEPCOREG / "derivatives/epochs")
    sub_dirs = sorted(root.glob("sub-*"))

    excluded_subjects = []
    all_rows = []
    hipp_rec_rows = []
    hipp_stim_rows = []

    for sd in sub_dirs:
        eeg_npys = sorted((sd / "eeg").glob("*_epochs.npy"))
        mf = list((sd / "ieeg").glob("*space-MNI*_electrodes.tsv"))
        coords_mni = {}
        if mf:
            edf = pd.read_csv(mf[0], sep="\t")
            for _, r in edf.iterrows():
                xyz = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=np.float64)
                if np.nanmax(np.abs(xyz)) < 1.5:
                    xyz *= 1000.0
                if np.all(np.isfinite(xyz)):
                    coords_mni[str(r["name"]).strip()] = tuple(xyz)

        common_eeg = None
        valid_runs = []
        for ef in eeg_npys:
            pf = ef.name.replace("_epochs.npy", "")
            inf_i = sd / "ieeg" / f"{pf}_epochs.npy"
            if not inf_i.exists():
                continue
            ech = pd.read_csv(sd / "eeg" / f"{pf}_channels.tsv", sep="\t")
            ich = pd.read_csv(sd / "ieeg" / f"{pf}_channels.tsv", sep="\t")
            ge = ech.loc[ech["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
            gi = ich.loc[ich["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
            if len(ge) < 60 or len(gi) < 2:
                continue
            ea = np.load(ef, mmap_mode="r")
            ia = np.load(inf_i, mmap_mode="r")
            if ea.shape[0] < 12 or ia.shape[0] < 12:
                continue
            meta_j = json.loads((sd / "eeg" / f"{pf}_epochs.json").read_text(encoding="utf-8"))
            common_eeg = ge if common_eeg is None else [c for c in common_eeg if c in ge]
            valid_runs.append((ef, inf_i, ech, ich, meta_j))

        if not common_eeg or len(common_eeg) < 60 or len(valid_runs) < 3:
            excluded_subjects.append({"subject": sd.name, "n_valid_runs": len(valid_runs), "reason": "Fewer than 3 valid stimulation runs"})
            continue

        # 1. All-SEEG evoked control (matched 275 ms pre [-295,-20] vs post [+25,+300] AND 400 ms post [+25,+425])
        yp_275, hp_275, yc_275, hc_275, yc_400, hc_400 = [], [], [], [], [], []
        for ef, inf_i, ech, ich, meta_j in valid_runs:
            fs = float(ech["sampling_frequency"].iloc[0])
            t0 = float(meta_j.get("BaselinePeriod", [-0.3, 0.0])[0])
            n0 = int(round(-t0 * fs))
            e_idx = [ech["name"].astype(str).tolist().index(c) for c in common_eeg]
            gi_mask = (ich["status"].astype(str).str.lower() == "good").to_numpy()
            e_raw = np.asarray(np.load(ef, mmap_mode="r")[:, e_idx, :], dtype=np.float64)
            i_raw = np.asarray(np.load(inf_i, mmap_mode="r")[:, gi_mask, :], dtype=np.float64)
            ev = np.mean(i_raw[:, :, n0 + int(0.025 * fs) : min(i_raw.shape[2], n0 + int(0.250 * fs))], axis=0)
            fin = np.all(np.isfinite(ev), axis=1) & (np.max(np.abs(ev), axis=1) < 0.02)
            if not np.any(fin):
                continue
            best_ci = int(np.argmax(np.where(fin, np.sqrt(np.mean(ev ** 2, axis=1)), -1.0)))
            y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(e_raw, 4, axis=0)], axis=0)
            h4 = np.stack([np.mean(a[:, best_ci, :], axis=0) for a in np.array_split(i_raw, 4, axis=0)], axis=0)

            p_st, p_ed = max(0, n0 - int(0.295 * fs)), n0 - int(0.020 * fs)
            c_st, c_ed275, c_ed400 = n0 + int(0.025 * fs), n0 + int(0.300 * fs), min(y4.shape[1], n0 + int(0.425 * fs))

            for (s_a, s_b, y_l, h_l) in [
                (p_st, p_ed, yp_275, hp_275),
                (c_st, c_ed275, yc_275, hc_275),
                (c_st, c_ed400, yc_400, hc_400),
            ]:
                yf, hf = harmonize_epoch_pair(y4[:, s_a:s_b, :], h4[:, s_a:s_b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
                yf /= np.sqrt(np.mean(yf ** 2)) + 1e-15
                hf /= np.sqrt(np.mean(hf ** 2)) + 1e-15
                y_l.append(yf)
                h_l.append(hf)

        if len(yc_275) >= 3:
            R_r = len(yc_275)
            q_cap = min(12, max(4, R_r - 1))

            def _eval_ccep_stack(yl, hl, demean_cross_run: bool = False):
                arr_y = np.stack(yl, axis=0)  # (R, 4, Nt, M)
                arr_h = np.stack(hl, axis=0)  # (R, 4, Nt)
                if demean_cross_run:
                    arr_y = arr_y - np.mean(arr_y, axis=0, keepdims=True)
                    arr_h = arr_h - np.mean(arr_h, axis=0, keepdims=True)
                ye = arr_y.reshape(R_r * 4, arr_y.shape[2], arr_y.shape[3])
                he = arr_h.reshape(R_r * 4, arr_h.shape[2])
                yr, _ = apply_avg_ref(ye)
                Yt, Ht, fq = multitaper_fft(yr, he, 200.0, nw=1.5, k_tapers=2)
                # Strict fold-internal PCA inside CD via max_pca_rank=q_cap
                return cv_decompose(Yt, Ht, fq, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=q_cap, include_loose_cones=False)

            r_pre275 = _eval_ccep_stack(yp_275, hp_275, False)
            r_post275 = _eval_ccep_stack(yc_275, hc_275, False)
            r_post400 = _eval_ccep_stack(yc_400, hc_400, False)
            r_post275_demean = _eval_ccep_stack(yc_275, hc_275, True)

            all_rows.append({
                "subject": sd.name,
                "n_runs": R_r,
                "n_eeg_good": len(common_eeg),
                "q_pca_CD": q_cap,
                "K_eff_CD": R_r * 2 * 2,
                "pre_275ms_R2_total": r_pre275["total"],
                "pre_275ms_NT_tau": r_pre275["cert"]["NT_tau"],
                "post_275ms_R2_total": r_post275["total"],
                "post_275ms_NT_tau": r_post275["cert"]["NT_tau"],
                "post_400ms_R2_total": r_post400["total"],
                "post_400ms_NT_tau": r_post400["cert"]["NT_tau"],
                "post_275ms_run_demeaned_R2_total": r_post275_demean["total"],
                "post_275ms_run_demeaned_NT_tau": r_post275_demean["cert"]["NT_tau"],
            })

        # 2. MNI-verified Hippocampal SEEG Recording Subset (matched 275 ms + strict CD-internal PCA)
        hipp_names = [nm for nm, xyz in coords_mni.items() if is_hipp_mni(xyz)]
        if hipp_names:
            target_h = None
            hp_runs = []
            hs_runs = []
            for ef, inf_i, ech, ich, meta_j in valid_runs:
                gi_names = ich.loc[ich["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
                avail_h = [c for c in gi_names if c in hipp_names]
                desc = str(meta_j.get("Description", ""))
                # Check if this run directly stimulated a hippocampal shaft
                if any(hn[:2] in desc for hn in hipp_names):
                    hs_runs.append((ef, inf_i, ech, ich, meta_j))
                if not avail_h:
                    continue
                if target_h is None:
                    target_h = avail_h[0]
                if target_h in avail_h and target_h[:2] not in desc:
                    hp_runs.append((ef, inf_i, ech, ich, meta_j))

            if target_h is not None and len(hp_runs) >= 3:
                y_pr, h_pr, y_po, h_po = [], [], [], []
                for ef, inf_i, ech, ich, meta_j in hp_runs:
                    fs = float(ech["sampling_frequency"].iloc[0])
                    n0 = int(round(-float(meta_j.get("BaselinePeriod", [-0.3, 0.0])[0]) * fs))
                    e_idx = [ech["name"].astype(str).tolist().index(c) for c in common_eeg]
                    i_idx = ich["name"].astype(str).tolist().index(target_h)
                    er = np.asarray(np.load(ef, mmap_mode="r")[:, e_idx, :], dtype=np.float64)
                    ir = np.asarray(np.load(inf_i, mmap_mode="r")[:, i_idx, :], dtype=np.float64)
                    if not (np.all(np.isfinite(er)) and np.all(np.isfinite(ir))):
                        continue
                    y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(er, 4, axis=0)], axis=0)
                    h4 = np.stack([np.mean(a, axis=0) for a in np.array_split(ir, 4, axis=0)], axis=0)
                    yf_p, hf_p = harmonize_epoch_pair(y4[:, max(0, n0 - int(0.295 * fs)) : n0 - int(0.020 * fs), :], h4[:, max(0, n0 - int(0.295 * fs)) : n0 - int(0.020 * fs)], fs, fs, 200.0, 2.5, 40.0)
                    yf_c, hf_c = harmonize_epoch_pair(y4[:, n0 + int(0.025 * fs) : n0 + int(0.300 * fs), :], h4[:, n0 + int(0.025 * fs) : n0 + int(0.300 * fs)], fs, fs, 200.0, 2.5, 40.0)
                    y_pr.append(yf_p / (np.sqrt(np.mean(yf_p ** 2)) + 1e-15))
                    h_pr.append(hf_p / (np.sqrt(np.mean(hf_p ** 2)) + 1e-15))
                    y_po.append(yf_c / (np.sqrt(np.mean(yf_c ** 2)) + 1e-15))
                    h_po.append(hf_c / (np.sqrt(np.mean(hf_c ** 2)) + 1e-15))
                if len(y_po) >= 3:
                    Rh = len(y_po)
                    qh = min(12, max(4, Rh - 1))
                    yr_p, _ = apply_avg_ref(np.stack(y_pr, axis=0).reshape(Rh * 4, y_pr[0].shape[1], y_pr[0].shape[2]))
                    yr_c, _ = apply_avg_ref(np.stack(y_po, axis=0).reshape(Rh * 4, y_po[0].shape[1], y_po[0].shape[2]))
                    Yp, Hp, fqp = multitaper_fft(yr_p, np.stack(h_pr, axis=0).reshape(Rh * 4, -1), 200.0, 1.5, 2)
                    Yc, Hc, fqc = multitaper_fft(yr_c, np.stack(h_po, axis=0).reshape(Rh * 4, -1), 200.0, 1.5, 2)
                    rp = cv_decompose(Yp, Hp, fqp, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=qh, include_loose_cones=False)
                    rc = cv_decompose(Yc, Hc, fqc, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=qh, include_loose_cones=False)
                    hipp_rec_rows.append({
                        "subject": sd.name,
                        "hipp_contact": target_h,
                        "mni_mm": [round(float(v), 1) for v in coords_mni[target_h]],
                        "n_runs": Rh,
                        "n_eeg_good": len(common_eeg),
                        "q_pca_CD": qh,
                        "K_eff_CD": Rh * 4,
                        "pre_275ms_R2_total": rp["total"],
                        "pre_275ms_NT_tau": rp["cert"]["NT_tau"],
                        "post_275ms_R2_total": rc["total"],
                        "post_275ms_NT_tau": rc["cert"]["NT_tau"],
                    })
            if len(hs_runs) > 0:
                hipp_stim_rows.append({"subject": sd.name, "n_hipp_stim_runs": len(hs_runs)})

    def _quick_grp(rows, k):
        v = np.array([r[k] for r in rows], dtype=np.float64)
        lo, hi = bootstrap_ci(v, stat_fn=np.mean, n_boot=10000, seed=71)
        sf = sign_flip_test(v, "greater")
        return {
            "n": len(v),
            "mean": float(np.mean(v)),
            "ci95": [float(lo), float(hi)],
            "median": float(np.median(v)),
            "n_positive": int(np.sum(v > 0)),
            "p_sign_flip": float(sf["p_value"]),
        }

    del_all_275 = np.array([r["post_275ms_NT_tau"] - r["pre_275ms_NT_tau"] for r in all_rows])
    del_hipp_275 = np.array([r["post_275ms_NT_tau"] - r["pre_275ms_NT_tau"] for r in hipp_rec_rows])

    return {
        "excluded_subjects_from_36": excluded_subjects,
        "all_seeg_35_matched_275ms": {
            "pre_NT_tau": _quick_grp(all_rows, "pre_275ms_NT_tau"),
            "post_275ms_R2_total": _quick_grp(all_rows, "post_275ms_R2_total"),
            "post_275ms_NT_tau": _quick_grp(all_rows, "post_275ms_NT_tau"),
            "post_400ms_NT_tau": _quick_grp(all_rows, "post_400ms_NT_tau"),
            "post_275ms_run_demeaned_R2_total": _quick_grp(all_rows, "post_275ms_run_demeaned_R2_total"),
            "post_275ms_run_demeaned_NT_tau": _quick_grp(all_rows, "post_275ms_run_demeaned_NT_tau"),
            "post_minus_pre_275ms_NT_tau": {
                "n": len(del_all_275),
                "mean": float(np.mean(del_all_275)),
                "ci95": [float(x) for x in bootstrap_ci(del_all_275, stat_fn=np.mean, n_boot=10000, seed=72)],
                "n_positive": int(np.sum(del_all_275 > 0)),
                "p_sign_flip": float(sign_flip_test(del_all_275, "greater")["p_value"]),
            },
            "subjects": all_rows,
        },
        "hipp_seeg_25_matched_275ms": {
            "pre_NT_tau": _quick_grp(hipp_rec_rows, "pre_275ms_NT_tau"),
            "post_275ms_R2_total": _quick_grp(hipp_rec_rows, "post_275ms_R2_total"),
            "post_275ms_NT_tau": _quick_grp(hipp_rec_rows, "post_275ms_NT_tau"),
            "post_minus_pre_275ms_NT_tau": {
                "n": len(del_hipp_275),
                "mean": float(np.mean(del_hipp_275)),
                "ci95": [float(x) for x in bootstrap_ci(del_hipp_275, stat_fn=np.mean, n_boot=10000, seed=73)],
                "n_positive": int(np.sum(del_hipp_275 > 0)),
                "p_sign_flip": float(sign_flip_test(del_hipp_275, "greater")["p_value"]),
            },
            "subjects": hipp_rec_rows,
        },
        "hipp_direct_stim_subject_counts": hipp_stim_rows,
    }


# ---------------------------------------------------------------------------
# Module 4: Boran Units, Koessler Mesial IEDs & Zauli 256-ch IEDs (With CD-Template Subtraction & Fold-Internal PCA)
# ---------------------------------------------------------------------------

def cv_template_subtracted_ied(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    fs: float = 200.0,
    band: tuple[float, float] = (2.0, 40.0),
    nw: float = 1.5,
    k_tapers: int = 2,
    max_pca_rank: int | None = None,
    n_perm: int = 200,
    seed: int = 20261121,
) -> dict:
    """Evaluate CV decomposition AFTER subtracting training-fold (CD) event-locked averages (y_bar_CD, h_bar_CD)."""
    from recoverability.nulls import fit_smooth_delay_params, project_NT_smooth_delay
    L = y_epochs.shape[0]
    folds = make_folds(L, n_folds=4, mode="contiguous")
    yr0, _ = apply_avg_ref(y_epochs)
    Yt0, Ht0, fq = multitaper_fft(yr0, h_epochs, fs, nw=nw, k_tapers=k_tapers)
    bm = (fq >= band[0]) & (fq <= band[1])
    Yb0, Hb0, fb = Yt0[:, :, bm, :], Ht0[:, :, bm], fq[bm]

    def _eval_from_tapers(Yb_in: np.ndarray, Hb_in: np.ndarray, do_tau: bool = True):
        tot_l, nt_l, tau_l = [], [], []
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = np.concatenate([folds[c_i], folds[d_i]])
                Yb = Yb_in - np.mean(Yb_in[cd_ix], axis=0, keepdims=True)
                Hb = Hb_in - np.mean(Hb_in[cd_ix], axis=0, keepdims=True)
                Syy_cd, Syh_cd, Shh_cd, k_eff = cross_spectra_from_tapers(Yb, Hb, cd_ix)
                inv_sh2 = 1.0 / max(float(np.sum(Shh_cd)), 1e-30)
                W_cd, U_cd, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=max_pca_rank)
                SA = cross_spectra_from_tapers(Yb, Hb, folds[a_i])[1]
                SB = cross_spectra_from_tapers(Yb, Hb, folds[b_i])[1]
                SCD = Syh_cd
                if U_cd is not None:
                    SA, SB, SCD = SA @ U_cd, SB @ U_cd, SCD @ U_cd
                tot_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", SA.conj(), W_cd, SB)))))
                if do_tau:
                    PA_nt = project_NAT(SA, W_cd, None)
                    PB_nt = project_NAT(SB, W_cd, None)
                    nt_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", (SA - PA_nt).conj(), W_cd, SB - PB_nt)))))
                    t_cd, p_cd = fit_smooth_delay_params(SCD, W_cd, fb, weights=inv_sh2, basis=None, tau_max_s=0.050)
                    PA_t = project_NT_smooth_delay(SA, W_cd, fb, t_cd, p_cd, None)
                    PB_t = project_NT_smooth_delay(SB, W_cd, fb, t_cd, p_cd, None)
                    tau_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", (SA - PA_t).conj(), W_cd, SB - PB_t)))))
        return float(np.mean(tot_l)), (float(np.mean(nt_l)) if do_tau else 0.0), (float(np.mean(tau_l)) if do_tau else 0.0)

    obs_tot, obs_nt, obs_tau = _eval_from_tapers(Yb0, Hb0, do_tau=True)
    rng = np.random.default_rng(seed)
    null_tot = np.zeros(n_perm, dtype=np.float64)
    for b_p in range(n_perm):
        pi = rng.permutation(L)
        null_tot[b_p] = _eval_from_tapers(Yb0, Hb0[pi], do_tau=False)[0]
    p_tot_res = float((1 + np.sum(null_tot >= obs_tot)) / (1 + n_perm))
    return {
        "R2_total_residual": obs_tot,
        "incomp_NT_residual": obs_nt,
        "incomp_NT_tau_residual": obs_tau,
        "p_R2_total_residual": p_tot_res,
        "_null_tot_res": null_tot,
    }


def run_r4_ied_and_units(n_perm: int = 400) -> dict:
    print(f"[units-ieds] Running Boran units, Koessler mesial spikes, and Zauli 256-ch IEDs (with CD-template subtraction & fold-internal PCA)...")
    # 1. Boran hippocampal units (N=8)
    h5_files = sorted((data_paths.D76994 / "data_nix").glob("Data_Subject_*_Session_*.h5"))
    by_subj: dict[str, dict] = {}
    for hf in h5_files:
        d = load_boran_nix_session(hf)
        if d is None:
            continue
        sub = d["subject_boran"]
        ur = d["unit_rates"]
        h_u = np.mean((ur - np.mean(ur, axis=(1, 2), keepdims=True)) / (np.std(ur, axis=(1, 2), keepdims=True) + 1e-12), axis=0)
        yf, huf = harmonize_epoch_pair(d["y_epochs"], h_u, d["fs_scalp"], d["fs_scalp"], 200.0, 1.5, 40.0)
        rec = by_subj.setdefault(sub, {"y_list": [], "hu_list": [], "wires": set(), "n_units": 0, "n_sessions": 0})
        if not rec["y_list"] or rec["y_list"][0].shape[2] == yf.shape[2]:
            rec["y_list"].append(yf / (float(np.sqrt(np.mean(yf ** 2))) + 1e-12))
            rec["hu_list"].append(huf / (float(np.sqrt(np.mean(huf ** 2))) + 1e-12))
            rec["n_units"] += int(ur.shape[0])
            rec["n_sessions"] += 1
            rec["wires"].update(d["unit_anat"])

    unit_rows, u_null_tot, u_null_tau = [], [], []
    for idx_u, (sub, rec) in enumerate(sorted(by_subj.items())):
        by_f, bhu_f = [[], [], [], []], [[], [], [], []]
        for ys, hus in zip(rec["y_list"], rec["hu_list"]):
            bsz = ys.shape[0] // 4
            if bsz < 2:
                continue
            for kf in range(4):
                by_f[kf].append(ys[kf * bsz : (kf + 1) * bsz])
                bhu_f[kf].append(hus[kf * bsz : (kf + 1) * bsz])
        ses_blocks = []
        cur = 0
        for kf in range(4):
            for arr_s in by_f[kf]:
                ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
                cur += arr_s.shape[0]
        y_c = np.concatenate([np.concatenate(b, axis=0) for b in by_f], axis=0)
        hu_c = np.concatenate([np.concatenate(b, axis=0) for b in bhu_f], axis=0)
        yr, _ = apply_avg_ref(y_c)
        Yt, Ht, fq = multitaper_fft(yr, hu_c, 200.0, 2.5, 4)
        bm = (fq >= 2.0) & (fq <= 40.0)
        inf = batched_refitted_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], make_folds(yr.shape[0], 4), session_blocks=ses_blocks, n_perm=n_perm, seed=300 + idx_u)
        u_null_tot.append(inf["surrogate_draws"]["total"])
        u_null_tau.append(inf["surrogate_draws"]["NT_tau"])
        unit_rows.append({
            "subject": sub,
            "overlap_ds004752": f"sub-0{int(sub.split('_')[-1])}",
            "n_sessions": rec["n_sessions"],
            "n_hipp_units": rec["n_units"],
            "microwire_bundles": sorted({w.split("_")[0] for w in rec["wires"] if w}),
            "n_eeg_channels": int(y_c.shape[2]),
            "d_avg_ref": int(yr.shape[2]),
            "n_trials_retained": int(yr.shape[0]),
            "K_eff_CD": (int(yr.shape[0]) // 2) * 4,
            "R2_total": inf["total"],
            "incomp_NT": inf["cert"]["NT"],
            "incomp_NT_tau": inf["cert"]["NT_tau"],
            "pvals_refitted": inf["pvals_refitted"],
        })

    # 2. Koessler 9 mesial hippocampal spike networks (7 patients)
    nets = load_koessler_networks()
    k_rows = []
    by_pat_k: dict[str, list] = {}
    for idx_k, net in enumerate(nets):
        eeg_ep, hipp_ep, fs = net["eeg_epochs"], net["hipp_epochs"], net["fs"]
        h_ev = np.mean(hipp_ep, axis=0)
        best_j = int(np.argmax(np.sum((h_ev - h_ev.mean(axis=0, keepdims=True)) ** 2, axis=0)))
        h_ch = net["hipp_seeg_names"][best_j]
        yf, hf = harmonize_epoch_pair(eeg_ep, hipp_ep[:, :, best_j], fs, fs, 200.0, 1.5, 40.0)
        yr, _ = apply_avg_ref(yf)
        L_k, d_k = yr.shape[0], yr.shape[2]
        k_eff_k = (L_k // 2) * 2
        q_k = None if k_eff_k > d_k + 6 else max(4, k_eff_k // 3)
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 40.0)
        inf = batched_refitted_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], make_folds(L_k, 4), max_pca_rank=q_k, n_perm=n_perm, seed=600 + idx_k)
        res_ts = cv_template_subtracted_ied(yf, hf, 200.0, (2.0, 40.0), 1.5, 2, max_pca_rank=q_k)
        Y_bar = np.mean(yr, axis=0)
        Y_bar = Y_bar - np.mean(Y_bar, axis=0, keepdims=True)
        sv = np.linalg.svd(Y_bar, compute_uv=False)
        non_r1 = float(1.0 - float(sv[0] ** 2) / max(float(np.sum(Y_bar ** 2)), 1e-30))
        row_k = {
            "network_id": net["network_id"],
            "patient_id": net["patient_id"],
            "hipp_bipolar_contact": h_ch,
            "derivation": "Adjacent shaft-bipolar SEEG",
            "n_eeg_channels": len(net["eeg_names"]),
            "d_retained": d_k if q_k is None else q_k,
            "n_trials": L_k,
            "K_eff_CD": k_eff_k,
            "R2_total": inf["total"],
            "incomp_NT": inf["cert"]["NT"],
            "incomp_NT_tau": inf["cert"]["NT_tau"],
            "incomp_share_NT_tau": float(inf["cert"]["NT_tau"] / max(inf["total"], 1e-6)),
            "non_rank1_evoked_share": non_r1,
            "template_subtracted": res_ts,
            "pvals_refitted": inf["pvals_refitted"],
            "_surr_tot": inf["surrogate_draws"]["total"],
            "_surr_tau": inf["surrogate_draws"]["NT_tau"],
        }
        k_rows.append(row_k)
        by_pat_k.setdefault(net["patient_id"], []).append(row_k)

    k_pat_tot = np.array([np.mean([r["R2_total"] for r in rl]) for _, rl in sorted(by_pat_k.items())])
    k_pat_tau = np.array([np.mean([r["incomp_NT_tau"] for r in rl]) for _, rl in sorted(by_pat_k.items())])
    k_pat_res_tot = np.array([np.mean([r["template_subtracted"]["R2_total_residual"] for r in rl]) for _, rl in sorted(by_pat_k.items())])
    k_pat_res_tau = np.array([np.mean([r["template_subtracted"]["incomp_NT_tau_residual"] for r in rl]) for _, rl in sorted(by_pat_k.items())])
    k_null_tot = [np.mean(np.stack([r["_surr_tot"] for r in rl], axis=0), axis=0) for _, rl in sorted(by_pat_k.items())]
    k_null_tau = [np.mean(np.stack([r["_surr_tau"] for r in rl], axis=0), axis=0) for _, rl in sorted(by_pat_k.items())]
    k_null_res_tot = [np.mean(np.stack([r["template_subtracted"]["_null_tot_res"] for r in rl], axis=0), axis=0) for _, rl in sorted(by_pat_k.items())]
    for r in k_rows:
        r.pop("_surr_tot", None)
        r.pop("_surr_tau", None)
        r["template_subtracted"].pop("_null_tot_res", None)

    # 3. Zauli 256-ch HD-EEG Focal IEDs (8 patients, WM reference, stratified into 4 Hippocampal vs 4 Neocortical)
    z_root = (data_paths.COREG_SPIKES / "derivatives/epochs")
    z_rows, z_null_tot, z_null_tau = [], [], []
    anat_labels_zauli = {
        "sub-01": ("P'1", "Left inferior parietal cortex", False),
        "sub-02": ("B3", "Right anterior hippocampus", True),
        "sub-03": ("B'3", "Left anterior hippocampus", True),
        "sub-04": ("B'4", "Left anterior hippocampus", True),
        "sub-05": ("K'6", "Left basal/fusiform temporal cortex", False),
        "sub-06": ("U4", "Right superior temporal/opercular cortex", False),
        "sub-07": ("B'3", "Left anterior hippocampus", True),
        "sub-08": ("L'7", "Left lateral temporal cortex", False),
    }
    for idx_z, rf in enumerate(sorted(z_root.glob("sub-*/eeg/*_epochs.npy"))):
        d = load_coreg_spikes_run(rf)
        if d is None:
            continue
        sub = d["subject"]
        sd = rf.parent.parent
        mni_f = list((sd / "ieeg").glob("*space-MNI*_electrodes.tsv"))
        mni_xyz = [0.0, 0.0, 0.0]
        if mni_f:
            edf = pd.read_csv(mni_f[0], sep="\t")
            xyz = np.array([float(edf["x"].iloc[0]), float(edf["y"].iloc[0]), float(edf["z"].iloc[0])])
            if np.max(np.abs(xyz)) < 1.5:
                xyz *= 1000.0
            mni_xyz = [round(float(v), 1) for v in xyz]
        ch_nm, anat_desc, is_h = anat_labels_zauli[sub]

        eeg, h, fs = d["eeg"], d["h"], d["fs"]
        pk = int(np.argmax(np.mean(np.abs(h), axis=0)))
        hw = int(round(0.250 * fs))
        s0 = max(0, min(h.shape[1] - 2 * hw, pk - hw))
        yf, hf = harmonize_epoch_pair(eeg[:, s0 : s0 + 2 * hw, :], h[:, s0 : s0 + 2 * hw], fs, fs, 200.0, 1.5, 35.0)
        yr, _ = apply_avg_ref(yf)
        L_z = yr.shape[0]
        n_cd = L_z // 2
        k_eff_z = n_cd * 2
        # Strict fold-internal PCA rank q_z inside CD guaranteeing K_eff_CD >= 3*q_z + 6
        q_z = min(14, max(4, (k_eff_z - 6) // 3))
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 35.0)
        inf = batched_refitted_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], make_folds(L_z, 4), max_pca_rank=q_z, n_perm=200, seed=800 + idx_z)
        res_ts = cv_template_subtracted_ied(yf, hf, 200.0, (2.0, 35.0), 1.5, 2, max_pca_rank=q_z, seed=20261200 + idx_z)
        z_null_res_tot_i = res_ts.pop("_null_tot_res")
        z_null_tot.append(inf["surrogate_draws"]["total"])
        z_null_tau.append(inf["surrogate_draws"]["NT_tau"])
        z_rows.append({
            "subject": sub,
            "seeg_contact": ch_nm,
            "reference": "White matter (WM)",
            "anatomical_region": anat_desc,
            "is_hippocampal": is_h,
            "mni_mm": mni_xyz,
            "n_eeg_good": len(d["eeg_names"]),
            "q_pca_CD": q_z,
            "n_ied_epochs": L_z,
            "K_eff_CD": k_eff_z,
            "wishart_factor": round(float(k_eff_z - q_z) / float(k_eff_z), 4),
            "R2_total": inf["total"],
            "incomp_NT": inf["cert"]["NT"],
            "incomp_NT_tau": inf["cert"]["NT_tau"],
            "incomp_share_NT_tau": float(inf["cert"]["NT_tau"] / max(inf["total"], 1e-6)),
            "template_subtracted": res_ts,
            "pvals_refitted": inf["pvals_refitted"],
            "_null_res_tot": z_null_res_tot_i,
        })

    z_hipp_idx = [i for i, r in enumerate(z_rows) if r["is_hippocampal"]]
    z_cort_idx = [i for i, r in enumerate(z_rows) if not r["is_hippocampal"]]
    z_null_res_tot = [r.pop("_null_res_tot") for r in z_rows]

    return {
        "boran_hipp_units": {
            "group_R2_total": group_null_resampling_test(np.array([r["R2_total"] for r in unit_rows]), u_null_tot, 100000, 81),
            "group_incomp_NT_tau": group_null_resampling_test(np.array([r["incomp_NT_tau"] for r in unit_rows]), u_null_tau, 100000, 82),
            "subjects": unit_rows,
        },
        "koessler_mesial_spikes": {
            "patient_R2_total": group_null_resampling_test(k_pat_tot, k_null_tot, 100000, 83),
            "patient_incomp_NT_tau": group_null_resampling_test(k_pat_tau, k_null_tau, 100000, 84),
            "patient_residual_R2_total": group_null_resampling_test(k_pat_res_tot, k_null_res_tot, 100000, 87),
            "patient_residual_NT_tau_mean": float(np.mean(k_pat_res_tau)),
            "networks": k_rows,
        },
        "zauli_256ch_focal_ieds": {
            "all_8_R2_total": group_null_resampling_test(np.array([r["R2_total"] for r in z_rows]), z_null_tot, 100000, 85),
            "all_8_incomp_NT_tau": group_null_resampling_test(np.array([r["incomp_NT_tau"] for r in z_rows]), z_null_tau, 100000, 86),
            "all_8_residual_R2_total": group_null_resampling_test(np.array([r["template_subtracted"]["R2_total_residual"] for r in z_rows]), z_null_res_tot, 100000, 88),
            "hipp_4_R2_total_mean": float(np.mean([z_rows[i]["R2_total"] for i in z_hipp_idx])),
            "hipp_4_NT_tau_mean": float(np.mean([z_rows[i]["incomp_NT_tau"] for i in z_hipp_idx])),
            "hipp_4_residual_R2_total_mean": float(np.mean([z_rows[i]["template_subtracted"]["R2_total_residual"] for i in z_hipp_idx])),
            "cortical_4_R2_total_mean": float(np.mean([z_rows[i]["R2_total"] for i in z_cort_idx])),
            "cortical_4_NT_tau_mean": float(np.mean([z_rows[i]["incomp_NT_tau"] for i in z_cort_idx])),
            "cortical_4_residual_R2_total_mean": float(np.mean([z_rows[i]["template_subtracted"]["R2_total_residual"] for i in z_cort_idx])),
            "all_8_residual_NT_tau_mean": float(np.mean([r["template_subtracted"]["incomp_NT_tau_residual"] for r in z_rows])),
            "patients": z_rows,
        },
    }


def _ckpt(out_dir: Path, name: str, fn):
    p = out_dir / f"{name}.json"
    if p.exists():
        print(f"[calibration] Loaded checkpoint {p.name}")
        return json.loads(p.read_text(encoding="utf-8"))
    res = fn()
    assert_output_path_safe(p)
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[calibration] Saved checkpoint {p.name}")
    return res


def main() -> int:
    out_dir = ROOT / "results" / "calibration"
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = _ckpt(out_dir, "r1_synthetic_and_forward", run_r1_synthetic_and_forward)
    r2 = _ckpt(out_dir, "r2_wm_reconciled", lambda: run_r2_wm_reconciliation(n_perm=400))
    r3 = _ckpt(out_dir, "r3_ccep_controls", run_r3_ccep_controls)
    r4 = _ckpt(out_dir, "r4_ied_and_units", lambda: run_r4_ied_and_units(n_perm=400))

    summary = {"R1": r1, "R2": r2, "R3": r3, "R4": r4}
    out_p = out_dir / "calibration_summary.json"
    assert_output_path_safe(out_p)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[calibration done] Saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
