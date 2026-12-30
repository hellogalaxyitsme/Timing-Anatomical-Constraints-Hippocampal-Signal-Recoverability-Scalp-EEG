"""Model-specific empirical-Bayes residual-surrogate null calibration at human scale.

Evaluates the n=200, B=100 principal coherent-null cell (R^2_total = 10%, share = 0%,
d = 18, L = 128, K_eff = 256, kappa = 500) where each estimator's residual surrogates
are generated from its own pooled empirical-Bayes fitted null transfer:
  - N_T and Marzetti MIM: pooled real transfer (null_name = "NT", d_null = d / 2)
  - N_{T,0}: pooled constant-phase transfer (null_name = "NT0", d_null = d / 2)
  - N_{T,tau}: pooled affine-delay transfer (null_name = "NT_tau", d_null = d / 2)
  - EB N_{T'}: pooled free-phase cone transfer (null_name = "NT_loose", d_null = (d + 1) / 2)

Output: results/derived/model_specific_null_calibration_n200.json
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
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recoverability.crossval import make_folds
from recoverability.spectra import cross_spectra_from_tapers, multitaper_fft
from recoverability.surrogates import _fit_pooled_null_transfer


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _eval_model_specific_null_gpu(
    Yb_np: np.ndarray,
    Hb_np: np.ndarray,
    fb_np: np.ndarray,
    tau_max_s: float = 0.050,
    n_perm: int = 100,
    seed: int = 0,
    dev: torch.device = torch.device("cuda"),
) -> dict[str, float]:
    """Evaluate observed statistics and model-specific empirical-Bayes surrogates on GPU."""
    L, K, F, d = Yb_np.shape
    folds = make_folds(L, 4, mode="contiguous")
    _, _, Shh, k_all = cross_spectra_from_tapers(Yb_np, Hb_np)

    F_nt = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT", basis=None, max_pca_rank=None)
    F_nt0 = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT0", basis=None, max_pca_rank=None)
    F_ntt = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT_tau", basis=None, max_pca_rank=None, tau_max_s=tau_max_s)
    F_ntl = _fit_pooled_null_transfer(Yb_np, Hb_np, fb_np, "NT_loose", basis=None, max_pca_rank=None)

    rng = np.random.default_rng(seed)
    perms = np.zeros((n_perm + 1, L), dtype=np.int64)
    perms[0] = np.arange(L, dtype=np.int64)
    for b in range(1, n_perm + 1):
        perms[b] = rng.permutation(L)

    Ht = torch.as_tensor(Hb_np, dtype=torch.complex128, device=dev)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
    eye_d = torch.eye(d, dtype=torch.complex128, device=dev)[None, None, :, :]
    eye_d_r = torch.eye(d, dtype=torch.float64, device=dev)[None, None, :, :]
    f_t = torch.as_tensor(fb_np, dtype=torch.float64, device=dev)
    tau_grid = torch.linspace(-tau_max_s, tau_max_s, 101, dtype=torch.float64, device=dev)
    ang2 = 2.0 * (2.0 * np.pi * f_t[:, None] * tau_grid[None, :])
    cos2a, sin2a = torch.cos(ang2), torch.sin(ang2)

    w_f_t = torch.as_tensor(Shh / max(float(np.sum(Shh)), 1e-30), dtype=torch.float64, device=dev)
    shh_t = torch.as_tensor(np.maximum(Shh, 1e-30), dtype=torch.float64, device=dev)

    def _to_hp_xi(F_hat):
        hp = Hb_np[:, :, :, None] * F_hat[None, None, :, :]
        xi = Yb_np - hp
        return (
            torch.as_tensor(hp, dtype=torch.complex128, device=dev),
            torch.as_tensor(xi, dtype=torch.complex128, device=dev),
        )

    hp_nt, xi_nt = _to_hp_xi(F_nt)
    hp_nt0, xi_nt0 = _to_hp_xi(F_nt0)
    hp_ntt, xi_ntt = _to_hp_xi(F_ntt)
    hp_ntl, xi_ntl = _to_hp_xi(F_ntl)

    fold_ixs = [torch.as_tensor(f_ix, dtype=torch.long, device=dev) for f_ix in folds]
    pairs = []
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
            k_cd = int(len(cd_ix) * K)
            sh2 = float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
            pairs.append((a_i, b_i, c_i, d_i, cd_ix, k_cd, 1.0 / max(sh2, 1e-30)))

    B_tot = n_perm + 1
    tot_all = np.zeros(B_tot)
    nt_all = np.zeros(B_tot)
    nt0_all = np.zeros(B_tot)
    ntt_all = np.zeros(B_tot)
    ntl_all = np.zeros(B_tot)
    mim_plug_all = np.zeros(B_tot)
    mim_marz_all = np.zeros(B_tot)

    def _compute_W(hp, xi, cd_ix, k_cd, pb, B_cur):
        Y_cd = (hp[cd_ix][None] + xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, d)
        Syy = torch.einsum("bnfi,bnfj->bfij", Y_cd, torch.conj(Y_cd)) / k_cd
        tr_s = torch.real(torch.diagonal(Syy, dim1=-2, dim2=-1).sum(-1)) / d
        Syy_r = Syy + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_d
        wf = max(float(k_cd - d) / float(k_cd), 0.1)
        W = wf * torch.linalg.inv(Syy_r)
        return W, W.real

    def _fold_syh(hp, xi, pb):
        out = []
        for ix_t in fold_ixs:
            kf = int(len(ix_t) * K)
            Yf = hp[ix_t][None] + xi[pb[:, ix_t]]
            out.append(torch.einsum("blkfi,lkf->bfi", Yf, torch.conj(Ht[ix_t])) / kf)
        return out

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

    batch_sz = 51 if dev.type == "cuda" else 20
    H_full = Ht.reshape(L * K, F)

    for st in range(0, B_tot, batch_sz):
        ed = min(B_tot, st + batch_sz)
        pb = perms_t[st:ed]
        B_cur = ed - st

        Y_full_nt = (hp_nt[None] + xi_nt[pb]).reshape(B_cur, L * K, F, d)
        Syy_f = torch.einsum("bnfi,bnfj->bfij", Y_full_nt, torch.conj(Y_full_nt)) / k_all
        Syh_f = torch.einsum("bnfi,nf->bfi", Y_full_nt, torch.conj(H_full)) / k_all
        ReS_f = Syy_f.real + 1e-9 * eye_d_r
        im_f = Syh_f.imag
        sol_f = torch.linalg.solve(ReS_f, im_f.unsqueeze(-1)).squeeze(-1)
        mim_b = (im_f * sol_f).sum(dim=-1) / shh_t[None, :]
        mim_plug_all[st:ed] = (mim_b * w_f_t[None, :]).sum(dim=1).cpu().numpy()
        mim_marz_all[st:ed] = ((mim_b - d / (2.0 * k_all)) * w_f_t[None, :]).sum(dim=1).cpu().numpy()

        fS_nt = _fold_syh(hp_nt, xi_nt, pb)
        fS_nt0 = _fold_syh(hp_nt0, xi_nt0, pb)
        fS_ntt = _fold_syh(hp_ntt, xi_ntt, pb)
        fS_ntl = _fold_syh(hp_ntl, xi_ntl, pb)

        t_acc = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        nt_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        nt0_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        ntt_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        ntl_a = torch.zeros(B_cur, dtype=torch.float64, device=dev)

        for a_i, b_i, c_i, d_i, cd_ix, k_cd, inv_sh2 in pairs:
            W_nt, ReW_nt = _compute_W(hp_nt, xi_nt, cd_ix, k_cd, pb, B_cur)
            SA, SB = fS_nt[a_i], fS_nt[b_i]
            t_acc += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA), W_nt, SB)).sum(dim=1)
            PA = torch.linalg.solve(ReW_nt, torch.real(torch.einsum("bfij,bfj->bfi", W_nt, SA)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
            PB = torch.linalg.solve(ReW_nt, torch.real(torch.einsum("bfij,bfj->bfi", W_nt, SB)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
            nt_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - PA), W_nt, SB - PB)).sum(dim=1)

            W_0, ReW_0 = _compute_W(hp_nt0, xi_nt0, cd_ix, k_cd, pb, B_cur)
            SA0, SB0 = fS_nt0[a_i], fS_nt0[b_i]
            SCD0 = 0.5 * (fS_nt0[c_i] + fS_nt0[d_i])
            WU0 = torch.einsum("bfij,bfj->bfi", W_0, SCD0)
            zr0, zi0 = WU0.real, WU0.imag
            gzr0 = torch.linalg.solve(ReW_0, zr0.unsqueeze(-1)).squeeze(-1)
            gzi0 = torch.linalg.solve(ReW_0, zi0.unsqueeze(-1)).squeeze(-1)
            df0 = (zr0 * gzr0).sum(dim=-1) - (zi0 * gzi0).sum(dim=-1)
            m12_0 = 2.0 * (zr0 * gzi0).sum(dim=-1)
            phi0_opt = 0.5 * torch.atan2(m12_0.sum(dim=1), df0.sum(dim=1))
            rot0 = torch.exp((-1j * phi0_opt).to(torch.complex128))[:, None, None]
            PA0 = torch.linalg.solve(ReW_0, torch.real(torch.einsum("bfij,bfj->bfi", W_0, SA0 * rot0)).unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rot0
            PB0 = torch.linalg.solve(ReW_0, torch.real(torch.einsum("bfij,bfj->bfi", W_0, SB0 * rot0)).unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rot0
            nt0_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA0 - PA0), W_0, SB0 - PB0)).sum(dim=1)

            W_t, ReW_t = _compute_W(hp_ntt, xi_ntt, cd_ix, k_cd, pb, B_cur)
            SAt, SBt = fS_ntt[a_i], fS_ntt[b_i]
            SCDt = 0.5 * (fS_ntt[c_i] + fS_ntt[d_i])
            WUt = torch.einsum("bfij,bfj->bfi", W_t, SCDt)
            zrt, zit = WUt.real, WUt.imag
            gzrt = torch.linalg.solve(ReW_t, zrt.unsqueeze(-1)).squeeze(-1)
            gzit = torch.linalg.solve(ReW_t, zit.unsqueeze(-1)).squeeze(-1)
            dft = (zrt * gzrt).sum(dim=-1) - (zit * gzit).sum(dim=-1)
            m12t = 2.0 * (zrt * gzit).sum(dim=-1)
            A_r = torch.einsum("bf,ft->bt", dft, cos2a) - torch.einsum("bf,ft->bt", m12t, sin2a)
            A_i = torch.einsum("bf,ft->bt", dft, sin2a) + torch.einsum("bf,ft->bt", m12t, cos2a)
            amp = torch.sqrt(A_r * A_r + A_i * A_i)
            best_ix = torch.argmax(amp, dim=1)
            tau_opt = tau_grid[best_ix]
            ar_b = A_r[torch.arange(B_cur, device=dev), best_ix]
            ai_b = A_i[torch.arange(B_cur, device=dev), best_ix]
            phit_opt = 0.5 * torch.atan2(ai_b, ar_b)
            ang_t = phit_opt[:, None] - 2.0 * np.pi * f_t[None, :] * tau_opt[:, None]
            rott = torch.exp((-1j * ang_t).to(torch.complex128))[:, :, None]
            PAt = torch.linalg.solve(ReW_t, torch.real(torch.einsum("bfij,bfj->bfi", W_t, SAt * rott)).unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rott
            PBt = torch.linalg.solve(ReW_t, torch.real(torch.einsum("bfij,bfj->bfi", W_t, SBt * rott)).unsqueeze(-1)).squeeze(-1).to(torch.complex128) / rott
            ntt_a += inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SAt - PAt), W_t, SBt - PBt)).sum(dim=1)

            W_l, ReW_l = _compute_W(hp_ntl, xi_ntl, cd_ix, k_cd, pb, B_cur)
            SAl, SBl, SCl, SDl = fS_ntl[a_i], fS_ntl[b_i], fS_ntl[c_i], fS_ntl[d_i]
            FC = _proj_cone_per_freq(SCl, W_l, ReW_l)
            FD = _proj_cone_per_freq(SDl, W_l, ReW_l)
            q1 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SAl - FC), W_l, SBl - FD)).sum(dim=1)
            q2 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SAl - FD), W_l, SBl - FC)).sum(dim=1)
            ntl_a += 0.5 * inv_sh2 * (q1 + q2)

        tot_all[st:ed] = (t_acc / 6.0).cpu().numpy()
        nt_all[st:ed] = (nt_a / 6.0).cpu().numpy()
        nt0_all[st:ed] = (nt0_a / 6.0).cpu().numpy()
        ntt_all[st:ed] = (ntt_a / 6.0).cpu().numpy()
        ntl_all[st:ed] = (ntl_a / 6.0).cpu().numpy()

    def _pval(arr):
        return float((1 + np.sum(arr[1:] >= arr[0])) / (1 + n_perm))

    eb_center = float(np.mean(ntl_all[1:]))
    return {
        "total": float(tot_all[0]),
        "mim_plugin": float(mim_plug_all[0]),
        "mim_marzetti": float(mim_marz_all[0]),
        "NT": float(nt_all[0]),
        "NT0": float(nt0_all[0]),
        "NT_tau": float(ntt_all[0]),
        "NT_loose_eb": float(ntl_all[0] - eb_center),
        "NT_surr_mean": float(np.mean(nt_all[1:])),
        "NT0_surr_mean": float(np.mean(nt0_all[1:])),
        "NT_tau_surr_mean": float(np.mean(ntt_all[1:])),
        "NT_loose_surr_mean": eb_center,
        "mim_marzetti_p": _pval(mim_marz_all),
        "NT_p": _pval(nt_all),
        "NT0_p": _pval(nt0_all),
        "NT_tau_p": _pval(ntt_all),
        "NT_loose_eb_p": _pval(ntl_all),
    }


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng_sys = np.random.default_rng(20261229)
    fs, n_t, L, d = 200.0, 400, 128, 18
    Q, _ = np.linalg.qr(rng_sys.normal(size=(d, d)))
    Sigma_bg = (Q * np.geomspace(45.0, 0.09, d)) @ Q.T
    L_bg = np.linalg.cholesky(Sigma_bg)
    inv_S = np.linalg.inv(Sigma_bg)

    v1 = Q[:, 3] + 0.5 * Q[:, 6]
    v1 = v1 / np.sqrt(v1 @ inv_S @ v1)

    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2) + 2.0 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2)
    sigma_nu2 = 0.05

    def pop_tot(c1: float) -> float:
        S_hh = p_sig[bm_r] + sigma_nu2 * p_bg[bm_r]
        inv_sh2 = 1.0 / float(np.sum(S_hh))
        F_vec = c1 * v1[None, :]
        S_yh = p_sig[bm_r, None] * F_vec
        S_yy = p_bg[bm_r, None, None] * Sigma_bg[None, :, :] + p_sig[bm_r, None, None] * np.einsum("fi,fj->fij", F_vec, np.conj(F_vec))
        W = np.linalg.inv(S_yy)
        return float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(S_yh), W, S_yh))))

    lo, hi = 0.0, 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if pop_tot(mid) < 0.10:
            lo = mid
        else:
            hi = mid
    c1 = 0.5 * (lo + hi)
    r2_true = pop_tot(c1)

    n_reps, n_perm = 200, 100
    keys = ["total", "mim_plugin", "mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]
    pkeys = ["mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]
    recs = {k: [] for k in keys}
    pvals = {k: [] for k in pkeys}
    smeans = {k: [] for k in ["NT", "NT0", "NT_tau", "NT_loose"]}

    for rep in range(n_reps):
        rg = np.random.default_rng(700000 + rep)
        z1 = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * p_sig[None, :])
        z1[:, 0] = 0.0
        z_nu = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * sigma_nu2 * p_bg[None, :])
        z_nu[:, 0] = 0.0
        h_t = np.fft.irfft(z1 + z_nu, n=n_t, axis=1)
        z_bg = (rg.normal(size=(L, len(rfreqs), d)) + 1j * rg.normal(size=(L, len(rfreqs), d))) * np.sqrt(0.5 * p_bg[None, :, None])
        z_bg[:, 0, :] = 0.0
        z_bg = np.einsum("lfi,ji->lfj", z_bg, L_bg)
        y_f = c1 * z1[:, :, None] * v1[None, None, :] + z_bg
        y_t = np.fft.irfft(y_f, n=n_t, axis=1)

        Yt, Ht, fq = multitaper_fft(y_t, h_t, fs, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        r = _eval_model_specific_null_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], tau_max_s=0.050, n_perm=n_perm, seed=90000 + rep, dev=dev)
        for k in keys:
            recs[k].append(r[k])
        for k in pkeys:
            pvals[k].append(r[f"{k}_p"])
        for k in smeans:
            smeans[k].append(r[f"{k}_surr_mean"])

    def _summ(arr, tv):
        a = np.array(arr)
        return {
            "mean_pct": round(100.0 * float(np.mean(a)), 3),
            "se_pct": round(100.0 * float(np.std(a, ddof=1) / np.sqrt(len(a))), 3),
            "sd_pct": round(100.0 * float(np.std(a, ddof=1)), 3),
            "bias_pct": round(100.0 * float(np.mean(a) - tv), 3),
            "rmse_pct": round(100.0 * float(np.sqrt(np.mean((a - tv) ** 2))), 3),
        }

    rej = {}
    for k in pkeys:
        cnt = int(np.sum(np.array(pvals[k]) <= 0.05))
        rej[k] = {"k": cnt, "n": n_reps, "rate": round(cnt / n_reps, 4), "ci95": clopper_pearson_ci(cnt, n_reps)}

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "description": "Model-specific empirical-Bayes residual-surrogate null verification",
        "target_R2_total_pct": round(100.0 * r2_true, 3),
        "target_share_pct": 0.0,
        "n_reps": n_reps,
        "n_perm": n_perm,
        "surrogate_generators": {
            "NT": "Eq. (11) pooled NT (d_null = d/2)",
            "mim_marzetti": "Eq. (11) pooled NT (d_null = d/2)",
            "NT0": "Eq. (11) pooled NT0 (d_null = d/2)",
            "NT_tau": "Eq. (11) pooled NT_tau (d_null = d/2)",
            "NT_loose_eb": "Eq. (11) pooled NT_loose (d_null = (d+1)/2)",
        },
        "est": {
            "total": _summ(recs["total"], r2_true),
            "mim_plugin": _summ(recs["mim_plugin"], 0.0),
            "mim_marzetti": _summ(recs["mim_marzetti"], 0.0),
            "NT": _summ(recs["NT"], 0.0),
            "NT0": _summ(recs["NT0"], 0.0),
            "NT_tau": _summ(recs["NT_tau"], 0.0),
            "NT_loose_eb": _summ(recs["NT_loose_eb"], 0.0),
        },
        "surrogate_mean_pct": {k: round(100.0 * float(np.mean(v)), 4) for k, v in smeans.items()},
        "reject_alpha005_model_specific": rej,
    }
    out_dir = ROOT / "results" / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model_specific_null_calibration_n200.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
