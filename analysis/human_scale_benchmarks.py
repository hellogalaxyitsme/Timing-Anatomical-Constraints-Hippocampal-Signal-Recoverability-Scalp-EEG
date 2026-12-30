"""Human-scale matched-baseline Monte Carlo benchmark grid.

Evaluates total recoverability and timing-incompatible estimators across a 12-cell grid
(R^2_total in {5%, 10%, 15%} x incompatible share in {0%, 15%, 30%, 50%}) at d=18,
L=128, K_eff=256, kappa=500 where population truth is identical across N_T, N_{T,0},
N_{T,tau}, and N_{T'}.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recoverability.spectra import multitaper_fft, cross_spectra_from_tapers
from recoverability.crossval import make_folds, compute_debiased_metric
from recoverability.nulls import project_NAT, project_NT_smooth_delay, fit_smooth_delay_params
from recoverability.surrogates import _fit_pooled_null_transfer


def fit_nt0_phi0_np(Syh: np.ndarray, W: np.ndarray, inv_sh2: float) -> float:
    ReW = np.ascontiguousarray(W.real)
    WU = np.einsum("fij,fj->fi", W, Syh, optimize=True)
    zr, zi = np.ascontiguousarray(WU.real), np.ascontiguousarray(WU.imag)
    gzr = np.linalg.solve(ReW, zr[:, :, None])[:, :, 0]
    gzi = np.linalg.solve(ReW, zi[:, :, None])[:, :, 0]
    df = np.sum(inv_sh2 * (np.einsum("fi,fi->f", zr, gzr) - np.einsum("fi,fi->f", zi, gzi)))
    m12 = np.sum(inv_sh2 * (2.0 * np.einsum("fi,fi->f", zr, gzi)))
    return 0.5 * float(np.arctan2(m12, df))


def eval_draw_and_surrogates_gpu(
    Yb_np: np.ndarray,
    Hb_np: np.ndarray,
    fb_np: np.ndarray,
    tau_max_s: float = 0.050,
    n_perm: int = 100,
    seed: int = 0,
    dev: torch.device = torch.device("cuda"),
) -> dict[str, float]:
    """Compute observed estimators AND B=n_perm refitted residual surrogates in ONE batched GPU pass!"""
    L, K, F, d = Yb_np.shape
    folds = make_folds(L, 4, mode="contiguous")

    # Exact paper Eq. (11) pooled EB null transfer via relaycert.surrogates._fit_pooled_null_transfer
    # Use NT_tau pooled fit for NT/NT0/NT_tau/MIM surrogates, and NT_loose pooled fit for EB NT_loose surrogates
    _, _, Shh, k_all = cross_spectra_from_tapers(Yb_np, Hb_np)
    F_hat_ntt = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT_tau", basis=None, max_pca_rank=None, tau_max_s=tau_max_s)
    F_hat_ntl = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT_loose", basis=None, max_pca_rank=None, tau_max_s=tau_max_s)
    H_pred_np = Hb_np[:, :, :, None] * F_hat_ntt[None, None, :, :]
    Xi_np = Yb_np - H_pred_np
    H_pred_l_np = Hb_np[:, :, :, None] * F_hat_ntl[None, None, :, :]
    Xi_l_np = Yb_np - H_pred_l_np

    # Build permutation array: row 0 = identity (observed!), rows 1..n_perm = random permutations
    rng = np.random.default_rng(seed)
    perms = np.zeros((n_perm + 1, L), dtype=np.int64)
    perms[0] = np.arange(L, dtype=np.int64)
    for b in range(1, n_perm + 1):
        perms[b] = rng.permutation(L)

    # Move to GPU
    H_pred = torch.as_tensor(H_pred_np, dtype=torch.complex128, device=dev)
    Xi = torch.as_tensor(Xi_np, dtype=torch.complex128, device=dev)
    H_pred_l = torch.as_tensor(H_pred_l_np, dtype=torch.complex128, device=dev)
    Xi_l = torch.as_tensor(Xi_l_np, dtype=torch.complex128, device=dev)
    Ht = torch.as_tensor(Hb_np, dtype=torch.complex128, device=dev)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
    eye_d = torch.eye(d, dtype=torch.complex128, device=dev)[None, None, :, :]
    f_t = torch.as_tensor(fb_np, dtype=torch.float64, device=dev)
    tau_grid = torch.linspace(-tau_max_s, tau_max_s, 101, dtype=torch.float64, device=dev)
    ang2 = 2.0 * (2.0 * np.pi * f_t[:, None] * tau_grid[None, :])
    cos2a, sin2a = torch.cos(ang2), torch.sin(ang2)

    B_tot = n_perm + 1
    tot_all = np.zeros(B_tot)
    nt_all = np.zeros(B_tot)
    nt0_all = np.zeros(B_tot)
    ntt_all = np.zeros(B_tot)
    ntl_all = np.zeros(B_tot)
    mim_plug_all = np.zeros(B_tot)
    mim_marz_all = np.zeros(B_tot)

    w_f_t = torch.as_tensor(Shh / max(float(np.sum(Shh)), 1e-30), dtype=torch.float64, device=dev)
    shh_t = torch.as_tensor(np.maximum(Shh, 1e-30), dtype=torch.float64, device=dev)

    batch_sz = 51 if dev.type == "cuda" else 20
    for st in range(0, B_tot, batch_sz):
        ed = min(B_tot, st + batch_sz)
        pb = perms_t[st:ed]
        B_cur = ed - st

        # Full-sample MIM (plug-in and Marzetti)
        Y_full = (H_pred[None] + Xi[pb]).reshape(B_cur, L * K, F, d)
        H_full = Ht.reshape(L * K, F)
        Syy_f = torch.einsum("bnfi,bnfj->bfij", Y_full, torch.conj(Y_full)) / k_all
        Syh_f = torch.einsum("bnfi,nf->bfi", Y_full, torch.conj(H_full)) / k_all
        ReS_f = Syy_f.real + 1e-9 * torch.eye(d, dtype=torch.float64, device=dev)[None, None, :, :]
        im_f = Syh_f.imag
        sol_f = torch.linalg.solve(ReS_f, im_f.unsqueeze(-1)).squeeze(-1)
        mim_b = (im_f * sol_f).sum(dim=-1) / shh_t[None, :]
        mim_plug_all[st:ed] = (mim_b * w_f_t[None, :]).sum(dim=1).cpu().numpy()
        mim_marz_all[st:ed] = ((mim_b - d / (2.0 * k_all)) * w_f_t[None, :]).sum(dim=1).cpu().numpy()

        # Precompute 4 fold Syh tensors (both for NT_tau residuals and NT_loose residuals)
        fold_S = []
        fold_Sl = []
        for f_ix in folds:
            ix_t = torch.as_tensor(f_ix, dtype=torch.long, device=dev)
            kf = int(len(f_ix) * K)
            Yf = H_pred[ix_t][None] + Xi[pb[:, ix_t]]
            fold_S.append(torch.einsum("blkfi,lkf->bfi", Yf, torch.conj(Ht[ix_t])) / kf)
            Yfl = H_pred_l[ix_t][None] + Xi_l[pb[:, ix_t]]
            fold_Sl.append(torch.einsum("blkfi,lkf->bfi", Yfl, torch.conj(Ht[ix_t])) / kf)

        t_acc = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        nt_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        nt0_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        ntt_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        ntl_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)

        def _proj_cone_per_freq(S_in, W_m, ReW_m):
            WU = torch.einsum("bfij,bfj->bfi", W_m, S_in)
            zr, zi = WU.real, WU.imag
            gzr = torch.linalg.solve(ReW_m, zr.unsqueeze(-1)).squeeze(-1)
            gzi = torch.linalg.solve(ReW_m, zi.unsqueeze(-1)).squeeze(-1)
            df = (zr * gzr).sum(dim=-1) - (zi * gzi).sum(dim=-1)
            t12 = 2.0 * (zr * gzi).sum(dim=-1)
            ph = 0.5 * torch.atan2(t12, df)
            rot = torch.exp((-1j * ph).to(torch.complex128))[:, :, None]
            return torch.linalg.solve(ReW_m, (WU * rot).real.unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rot

        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
                k_cd = int(len(cd_ix) * K)
                sh2 = float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
                inv_sh2 = 1.0 / max(sh2, 1e-30)

                Y_cd = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, d)
                Syy_cd = torch.einsum("bnfi,bnfj->bfij", Y_cd, torch.conj(Y_cd)) / k_cd
                tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / d
                Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_d
                W_cd = ((k_cd - d) / float(k_cd)) * torch.linalg.inv(Syy_reg)
                ReW = W_cd.real

                SA, SB = fold_S[a_i], fold_S[b_i]
                SCD = 0.5 * (fold_S[c_i] + fold_S[d_i])
                WSA = torch.einsum("bfij,bfj->bfi", W_cd, SA)
                WSB = torch.einsum("bfij,bfj->bfi", W_cd, SB)

                t_acc += inv_sh2 * torch.real(torch.einsum("bfi,bfi->bf", torch.conj(SA), WSB)).sum(dim=1)

                # N_T
                PA = torch.linalg.solve(ReW, WSA.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                PB = torch.linalg.solve(ReW, WSB.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                nt_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - PA), W_cd, SB - PB)).sum(dim=1)

                # 2x2 form on SCD
                WU0 = torch.einsum("bfij,bfj->bfi", W_cd, SCD)
                zr0, zi0 = WU0.real, WU0.imag
                gzr0 = torch.linalg.solve(ReW, zr0.unsqueeze(-1)).squeeze(-1)
                gzi0 = torch.linalg.solve(ReW, zi0.unsqueeze(-1)).squeeze(-1)
                df_f = (zr0 * gzr0).sum(dim=-1) - (zi0 * gzi0).sum(dim=-1)
                two_a12 = 2.0 * (zr0 * gzi0).sum(dim=-1)

                # N_{T,0}
                phi0_0 = 0.5 * torch.atan2(two_a12.sum(dim=1), df_f.sum(dim=1))
                rot0 = torch.exp((-1j * phi0_0).to(torch.complex128))[:, None, None]
                PA0 = torch.linalg.solve(ReW, (WSA * rot0).real.unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rot0
                PB0 = torch.linalg.solve(ReW, (WSB * rot0).real.unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rot0
                nt0_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - PA0), W_cd, SB - PB0)).sum(dim=1)

                # N_{T,tau}
                bar_df = torch.matmul(df_f, cos2a) - torch.matmul(two_a12, sin2a)
                bar_m12 = torch.matmul(df_f, sin2a) + torch.matmul(two_a12, cos2a)
                best_g = torch.argmax(bar_df ** 2 + bar_m12 ** 2, dim=1)
                b_ar = torch.arange(B_cur, device=dev)
                tau_o = tau_grid[best_g]
                phi0_o = 0.5 * torch.atan2(bar_m12[b_ar, best_g], bar_df[b_ar, best_g])
                rott = torch.exp(1j * (2.0 * np.pi * tau_o[:, None] * f_t[None, :] - phi0_o[:, None]).to(torch.complex128))[:, :, None]
                PAt = torch.linalg.solve(ReW, (WSA * rott).real.unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rott
                PBt = torch.linalg.solve(ReW, (WSB * rott).real.unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rott
                ntt_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - PAt), W_cd, SB - PBt)).sum(dim=1)

                # Exact 4-fold bilinear subtraction for N_{T'} (Theorem 4 estimator) on NT_loose residuals
                Y_cd_l = (H_pred_l[cd_ix][None] + Xi_l[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, d)
                Syy_cd_l = torch.einsum("bnfi,bnfj->bfij", Y_cd_l, torch.conj(Y_cd_l)) / k_cd
                tr_sl = torch.real(torch.diagonal(Syy_cd_l, dim1=-2, dim2=-1).sum(-1)) / d
                W_cd_l = ((k_cd - d) / float(k_cd)) * torch.linalg.inv(
                    Syy_cd_l + (1e-9 * torch.clamp(tr_sl, min=1e-30))[:, :, None, None] * eye_d
                )
                ReWl = W_cd_l.real
                SAl, SBl, SCl, SDl = fold_Sl[a_i], fold_Sl[b_i], fold_Sl[c_i], fold_Sl[d_i]
                FC = _proj_cone_per_freq(SCl, W_cd_l, ReWl)
                FD = _proj_cone_per_freq(SDl, W_cd_l, ReWl)
                sub1 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SAl - FC), W_cd_l, SBl - FD)).sum(dim=1)
                sub2 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SAl - FD), W_cd_l, SBl - FC)).sum(dim=1)
                ntl_a += inv_sh2 * 0.5 * (sub1 + sub2)

        tot_all[st:ed] = (t_acc / 6.0).cpu().numpy()
        nt_all[st:ed] = (nt_a / 6.0).cpu().numpy()
        nt0_all[st:ed] = (nt0_a / 6.0).cpu().numpy()
        ntt_all[st:ed] = (ntt_a / 6.0).cpu().numpy()
        ntl_all[st:ed] = (ntl_a / 6.0).cpu().numpy()

    eb_mean = float(np.mean(ntl_all[1:]))
    eb_obs = float(ntl_all[0] - eb_mean)
    eb_null = ntl_all[1:] - eb_mean
    return {
        "total": float(tot_all[0]),
        "mim_plugin": float(mim_plug_all[0]),
        "mim_marzetti": float(mim_marz_all[0]),
        "NT": float(nt_all[0]),
        "NT0": float(nt0_all[0]),
        "NT_tau": float(ntt_all[0]),
        "NT_loose_eb": eb_obs,
        "mim_marzetti_p": float((1 + np.sum(mim_marz_all[1:] >= mim_marz_all[0])) / (n_perm + 1)),
        "NT_p": float((1 + np.sum(nt_all[1:] >= nt_all[0])) / (n_perm + 1)),
        "NT0_p": float((1 + np.sum(nt0_all[1:] >= nt0_all[0])) / (n_perm + 1)),
        "NT_tau_p": float((1 + np.sum(ntt_all[1:] >= ntt_all[0])) / (n_perm + 1)),
        "NT_loose_eb_p": float((1 + np.sum(eb_null >= eb_obs)) / (n_perm + 1)),
    }


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Human-scale benchmark grid on {dev} ===", flush=True)

    rng_sys = np.random.default_rng(20261229)
    fs = 200.0
    n_t = 400
    L = 128
    d = 18

    Q, _ = np.linalg.qr(rng_sys.normal(size=(d, d)))
    eigs_bg = np.geomspace(45.0, 0.09, d)
    Sigma_bg = (Q * eigs_bg) @ Q.T
    L_bg = np.linalg.cholesky(Sigma_bg)
    inv_Sigma_bg = np.linalg.inv(Sigma_bg)

    v1 = Q[:, 3] + 0.5 * Q[:, 6]
    v1 = v1 / np.sqrt(v1 @ inv_Sigma_bg @ v1)
    v2 = Q[:, 4] + 0.5 * Q[:, 7]
    v2 = v2 - (v1 @ inv_Sigma_bg @ v2) * v1
    v2 = v2 / np.sqrt(v2 @ inv_Sigma_bg @ v2)

    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)
    fb_r = rfreqs[bm_r]
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2) + 2.0 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2)
    # Exact Remark 1 quadrature second component K2(f) = -i so two W-orthogonal components
    # c1*v1 + c2*(-i)*v2 span the full exact incompatible share range [0%, 50%] for N_T, N_{T,0}, N_{T,tau}, and N_{T'}!
    K2 = (-1j) * np.ones_like(rfreqs, dtype=np.complex128)
    sigma_nu2 = 0.05

    def population_truth(c1: float, c2: float) -> dict[str, float]:
        S_hh = p_sig[bm_r] + sigma_nu2 * p_bg[bm_r]
        inv_sh2 = 1.0 / float(np.sum(S_hh))
        F_vec = c1 * v1[None, :] + c2 * K2[bm_r, None] * v2[None, :]
        S_yh = p_sig[bm_r, None] * F_vec
        S_yy = (
            p_bg[bm_r, None, None] * Sigma_bg[None, :, :]
            + p_sig[bm_r, None, None] * np.einsum("fi,fj->fij", F_vec, np.conj(F_vec))
        )
        W = np.linalg.inv(S_yy)
        r2_tot = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(S_yh), W, S_yh))))
        PA = project_NAT(S_yh, W, basis=None)
        r2_nt = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(S_yh - PA), W, S_yh - PA))))
        p0 = fit_nt0_phi0_np(S_yh, W, inv_sh2)
        PA0 = project_NT_smooth_delay(S_yh, W, fb_r, 0.0, p0, basis=None)
        r2_nt0 = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(S_yh - PA0), W, S_yh - PA0))))
        to, po = fit_smooth_delay_params(S_yh, W, fb_r, tau_max_s=0.050)
        PAt = project_NT_smooth_delay(S_yh, W, fb_r, to, po, basis=None)
        r2_ntt = float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(S_yh - PAt), W, S_yh - PAt))))
        return {"total": r2_tot, "NT": r2_nt, "NT0": r2_nt0, "NT_tau": r2_ntt}

    def solve_c1_c2(target_tot: float, target_share: float):
        if target_share <= 0.0:
            lo, hi = 0.0, 2.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if population_truth(mid, 0.0)["total"] < target_tot:
                    lo = mid
                else:
                    hi = mid
            c1 = 0.5 * (lo + hi)
            return c1, 0.0, population_truth(c1, 0.0)
        def obj(x):
            c1, c2 = abs(x[0]), abs(x[1])
            if c2 > c1:
                c1, c2 = c2, c1
            tr = population_truth(c1, c2)
            sh = tr["NT_tau"] / max(tr["total"], 1e-12)
            return ((tr["total"] - target_tot) / target_tot) ** 2 + ((sh - target_share) / max(target_share, 0.05)) ** 2
        res = minimize(obj, [0.35, 0.15], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8})
        c1, c2 = abs(float(res.x[0])), abs(float(res.x[1]))
        if c2 > c1:
            c1, c2 = c2, c1
        return c1, c2, population_truth(c1, c2)

    grid_tot = [0.05, 0.10, 0.15]
    grid_share = [0.0, 0.15, 0.30, 0.50]
    n_reps = 50
    n_perm = 60
    cells = []

    for r2_t in grid_tot:
        for sh_t in grid_share:
            tc0 = time.time()
            c1, c2, truth = solve_c1_c2(r2_t, sh_t)
            recs = {k: [] for k in ["total", "mim_plugin", "mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]}
            pvals = {k: [] for k in ["mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]}
            for rep in range(n_reps):
                rg = np.random.default_rng(100000 + int(round(r2_t * 1000)) * 1000 + int(round(sh_t * 100)) * 200 + rep)
                z1 = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * p_sig[None, :])
                z1[:, 0] = 0.0
                z_nu = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * sigma_nu2 * p_bg[None, :])
                z_nu[:, 0] = 0.0
                h_t = np.fft.irfft(z1 + z_nu, n=n_t, axis=1)
                z_bg = (rg.normal(size=(L, len(rfreqs), d)) + 1j * rg.normal(size=(L, len(rfreqs), d))) * np.sqrt(0.5 * p_bg[None, :, None])
                z_bg[:, 0, :] = 0.0
                z_bg = np.einsum("lfi,ji->lfj", z_bg, L_bg)
                y_f = c1 * z1[:, :, None] * v1[None, None, :] + c2 * (z1 * K2[None, :])[:, :, None] * v2[None, None, :] + z_bg
                y_t = np.fft.irfft(y_f, n=n_t, axis=1)

                Yt, Ht, fq = multitaper_fft(y_t, h_t, fs, nw=2.5, k_tapers=4)
                bm = (fq >= 2.0) & (fq <= 45.0)
                r = eval_draw_and_surrogates_gpu(
                    Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], tau_max_s=0.050, n_perm=n_perm, seed=50000 + rep, dev=dev
                )
                for k in recs:
                    recs[k].append(r[k])
                for k in pvals:
                    pvals[k].append(r[f"{k}_p"])

            def _summ(arr, true_val):
                a = np.array(arr)
                return {
                    "mean_pct": round(float(100.0 * np.mean(a)), 3),
                    "sd_pct": round(float(100.0 * np.std(a, ddof=1)), 3),
                    "bias_pct": round(float(100.0 * (np.mean(a) - true_val)), 3),
                    "rmse_pct": round(float(100.0 * np.sqrt(np.mean((a - true_val) ** 2))), 3),
                }

            ratio_m = float(np.mean(recs["NT_tau"]) / max(np.mean(recs["total"]), 1e-12))
            cell = {
                "target_R2_total_pct": round(100 * r2_t, 1),
                "target_share_pct": round(100 * sh_t, 1),
                "truth_pct": {k: round(100 * v, 3) for k, v in truth.items()},
                "truth_share_NT_tau_pct": round(100 * truth["NT_tau"] / truth["total"], 2),
                "n_reps": n_reps,
                "n_perm": n_perm,
                "est": {
                    "total": _summ(recs["total"], truth["total"]),
                    "mim_plugin": _summ(recs["mim_plugin"], truth["NT"]),
                    "mim_marzetti": _summ(recs["mim_marzetti"], truth["NT"]),
                    "NT": _summ(recs["NT"], truth["NT"]),
                    "NT0": _summ(recs["NT0"], truth["NT0"]),
                    "NT_tau": _summ(recs["NT_tau"], truth["NT_tau"]),
                    "NT_loose_eb": _summ(recs["NT_loose_eb"], truth["NT_tau"]),
                },
                "est_ratio_of_means_NT_tau_pct": round(100.0 * ratio_m, 2),
                "reject_rate_alpha_005": {k: round(float(np.mean(np.array(pvals[k]) <= 0.05)), 4) for k in pvals},
            }
            cells.append(cell)
            print(
                f"  [Grid] ({time.time()-tc0:.1f}s) R2={100*r2_t:4.1f}% sh={100*sh_t:4.1f}% | "
                f"trNTt={100*truth['NT_tau']:4.2f}% est={cell['est']['NT_tau']['mean_pct']:+5.2f}% "
                f"(bias={cell['est']['NT_tau']['bias_pct']:+5.2f}%, RMSE={cell['est']['NT_tau']['rmse_pct']:4.2f}%) | "
                f"MIMp={cell['est']['mim_plugin']['mean_pct']:+5.2f}% MIMM={cell['est']['mim_marzetti']['mean_pct']:+5.2f}% | "
                f"rej@0.05: NT={100*cell['reject_rate_alpha_005']['NT']:5.1f}% "
                f"NT0={100*cell['reject_rate_alpha_005']['NT0']:5.1f}% "
                f"NTt={100*cell['reject_rate_alpha_005']['NT_tau']:5.1f}% "
                f"EB={100*cell['reject_rate_alpha_005']['NT_loose_eb']:5.1f}% "
                f"MIMM={100*cell['reject_rate_alpha_005']['mim_marzetti']:5.1f}%",
                flush=True,
            )

    out_dir = ROOT / "results" / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"elapsed_s": round(time.time() - t0, 1), "d": d, "L": L, "K_eff_cd": (L // 2) * 4, "cells": cells}
    out_path = out_dir / "human_scale_benchmark_grid.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
