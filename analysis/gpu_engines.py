"""GPU engines (PyTorch, complex128) and three calibration/control modules.

Batched cuBLAS matrix products, block subspace iteration for top-q PCA, power-iteration spectral norms, and GPU FFTs.
  A  estimator_and_pca_calibration.json  null and nonzero-alternative calibration, short-window 199-channel PCA
  B  spatial_boundary_h3.json            composite boundary-surrogate calibration of the signed spatial statistic
  C  ccep_and_ied_controls.json          unified-PCA CCEP analysis and within-fold template-subtracted IED residuals
The engines are imported by the later analysis scripts.

Output: results/gpu_controls/.
Usage:  python analysis/gpu_engines.py
"""

from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal.windows import dpss
from scipy.stats import beta as sp_beta
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from recoverability import assert_output_path_safe
from recoverability import paths as data_paths
from recoverability.derivations import apply_avg_ref, harmonize_epoch_pair, detect_clean_epochs
from recoverability.spectra import cross_spectra_from_tapers
from recoverability.nulls import (
    orthonormalize_real_basis,
    project_NAT,
    project_NA,
    project_NAT_loose,
    fit_smooth_delay_params,
    project_NT_smooth_delay,
)
from recoverability.crossval import make_folds, compute_debiased_metric, cv_decompose
from recoverability.io_datasets import (
    list_ds004752_sessions,
    load_ds004752_session,
    load_koessler_networks,
    load_coreg_spikes_run,
)
from recoverability.stats import sign_flip_test, bootstrap_ci, holm_bonferroni

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DPSS_NP_CACHE: dict[tuple[int, float, int], np.ndarray] = {}
_DPSS_GPU_CACHE: dict[tuple[int, float, int], torch.Tensor] = {}


def gpu_multitaper_fft(y_ep: np.ndarray, h_ep: np.ndarray, fs: float, nw: float, k_tapers: int):
    """Fast GPU multitaper FFT returning NumPy arrays (or GPU tensors if needed)."""
    n_t = y_ep.shape[1]
    key = (n_t, float(nw), int(k_tapers))
    tap_t = _DPSS_GPU_CACHE.get(key)
    if tap_t is None:
        tap_np = np.ascontiguousarray(dpss(n_t, nw, Kmax=k_tapers, sym=False), dtype=np.float64)
        _DPSS_NP_CACHE[key] = tap_np
        tap_t = torch.as_tensor(tap_np, dtype=torch.float64, device=DEV)
        _DPSS_GPU_CACHE[key] = tap_t
    yt_in = torch.as_tensor(np.ascontiguousarray(y_ep, dtype=np.float64), dtype=torch.float64, device=DEV)
    ht_in = torch.as_tensor(np.ascontiguousarray(h_ep, dtype=np.float64), dtype=torch.float64, device=DEV)
    yt = torch.fft.rfft(yt_in[:, None, :, :] * tap_t[None, :, :, None], dim=2) / np.sqrt(fs)
    ht = torch.fft.rfft(ht_in[:, None, :] * tap_t[None, :, :], dim=2) / np.sqrt(fs)
    fq = np.fft.rfftfreq(n_t, d=1.0 / fs)
    return yt.cpu().numpy(), ht.cpu().numpy(), fq


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(sp_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def gpu_subspace_pca_basis(Yf: torch.Tensor, q: int, n_iter: int = 4) -> torch.Tensor:
    """Compute exact top-q eigenvectors of real cov (Yf_re^T Yf_re + Yf_im^T Yf_im)/N via block subspace iteration.

    Yf: (B, N_obs, M) complex128 on GPU -> returns U_cd: (B, M, q) float64 orthonormal on GPU.
    Avoids cuSOLVER full (B, M, M) syevd bottleneck completely
    """
    B, n_obs, M = Yf.shape
    p_ov = min(M, max(q + 6, 16))
    cm = (
        torch.matmul(Yf.real.transpose(1, 2), Yf.real)
        + torch.matmul(Yf.imag.transpose(1, 2), Yf.imag)
    ) / float(n_obs)
    # Deterministic initial block so the basis is reproducible
    gen = torch.Generator(device=DEV)
    gen.manual_seed(12345)
    V = torch.randn(1, M, p_ov, dtype=torch.float64, device=DEV, generator=gen).expand(B, M, p_ov).contiguous()
    V, _ = torch.linalg.qr(V)
    for _ in range(n_iter):
        V, _ = torch.linalg.qr(torch.matmul(cm, V))
    cm_sub = torch.matmul(V.transpose(1, 2), torch.matmul(cm, V))  # tiny (B, p_ov, p_ov)!
    _, ev_sub = torch.linalg.eigh(cm_sub.cpu())
    return torch.matmul(V, ev_sub[:, :, -q:].to(DEV))


def gpu_pca_refitted_surrogates(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    folds: list[np.ndarray],
    q_pca: int,
    tau_max_s: float = 0.050,
    n_perm: int = 100,
    seed: int = 20261120,
    only_obs: bool = False,
) -> dict:
    """Fast GPU CV + refitted surrogates WITH fold-internal CD PCA to rank `q_pca`."""
    from recoverability.surrogates import _fit_pooled_null_transfer

    L, K, F, M = Y_b.shape
    q = min(int(q_pca), M)
    Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=DEV)
    Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=DEV)
    f_t = torch.as_tensor(f_band, dtype=torch.float64, device=DEV)
    taus = torch.linspace(-tau_max_s, tau_max_s, 401, dtype=torch.float64, device=DEV)
    rot = torch.exp(1j * (2.0 * np.pi * f_t[:, None] * taus[None, :]).to(torch.complex128))
    cs, sn = rot.real, rot.imag
    c2, s2, csn = cs * cs, sn * sn, cs * sn
    eye_q = torch.eye(q, dtype=torch.complex128, device=DEV)

    def _score_batch(Y_cd_b, SA_m, SB_m, SCD_m, inv_sh2_b, k_cd: int):
        Bc = Y_cd_b.shape[0]
        if q < M:
            U_cd = gpu_subspace_pca_basis(Y_cd_b.reshape(Bc, k_cd * F, M), q=q)
            U_cdc = U_cd.to(torch.complex128)
            Y_cd_q = torch.matmul(Y_cd_b, U_cdc[:, None, :, :])  # (Bc, k_cd, F, q)
            SA = torch.matmul(SA_m.unsqueeze(-2), U_cdc[:, None, :, :]).squeeze(-2)
            SB = torch.matmul(SB_m.unsqueeze(-2), U_cdc[:, None, :, :]).squeeze(-2)
            SCD = torch.matmul(SCD_m.unsqueeze(-2), U_cdc[:, None, :, :]).squeeze(-2)
        else:
            Y_cd_q, SA, SB, SCD = Y_cd_b, SA_m, SB_m, SCD_m

        Y_bfqk = Y_cd_q.permute(0, 2, 3, 1).contiguous()  # (Bc, F, q, k_cd)
        Syy_q = torch.matmul(Y_bfqk, Y_bfqk.conj().transpose(-1, -2)) / float(k_cd)
        tr_s = torch.real(torch.diagonal(Syy_q, dim1=-2, dim2=-1).sum(-1)) / float(q)
        Syy_reg = Syy_q + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_q[None, None]
        wf = max(float(k_cd - q) / float(k_cd), 0.1) if k_cd > q + 1 else 0.25
        # Invert tiny (Bc, F, q, q) on CPU L1 cache (13 ms vs cuSOLVER sync overhead) and move back:
        W_cd = wf * torch.as_tensor(np.linalg.inv(Syy_reg.cpu().numpy()), dtype=torch.complex128, device=DEV)
        ReW_inv = torch.as_tensor(np.linalg.inv(np.ascontiguousarray(W_cd.real.cpu().numpy())), dtype=torch.float64, device=DEV)

        WSA = torch.matmul(W_cd, SA.unsqueeze(-1)).squeeze(-1)
        WSB = torch.matmul(W_cd, SB.unsqueeze(-1)).squeeze(-1)
        tot_v = inv_sh2_b * torch.real((SA.conj() * WSB).sum(dim=-1)).sum(dim=-1)

        PA_nt = torch.matmul(ReW_inv, WSA.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
        PB_nt = torch.matmul(ReW_inv, WSB.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
        QA_nt, QB_nt = SA - PA_nt, SB - PB_nt
        WQB_nt = torch.matmul(W_cd, QB_nt.unsqueeze(-1)).squeeze(-1)
        nt_v = inv_sh2_b * torch.real((QA_nt.conj() * WQB_nt).sum(dim=-1)).sum(dim=-1)

        WS_cd = torch.matmul(W_cd, SCD.unsqueeze(-1)).squeeze(-1)
        zr, zi = WS_cd.real, WS_cd.imag
        gzr = torch.matmul(ReW_inv, zr.unsqueeze(-1)).squeeze(-1)
        gzi = torch.matmul(ReW_inv, zi.unsqueeze(-1)).squeeze(-1)
        q11 = (zr * gzr).sum(dim=-1)
        q22 = (zi * gzi).sum(dim=-1)
        q12 = (zr * gzi).sum(dim=-1)
        m11_g = torch.matmul(q11, c2) + torch.matmul(q22, s2) - 2.0 * torch.matmul(q12, csn)
        m22_g = torch.matmul(q11, s2) + torch.matmul(q22, c2) + 2.0 * torch.matmul(q12, csn)
        m12_g = torch.matmul(q11 - q22, csn) + torch.matmul(q12, c2 - s2)
        lmax_g = 0.5 * (m11_g + m22_g) + torch.sqrt(0.25 * (m11_g - m22_g) ** 2 + m12_g ** 2)
        best_g = torch.argmax(lmax_g, dim=1)
        ar_b = torch.arange(Bc, device=DEV)
        tau_b = taus[best_g]
        phi0_b = -0.5 * torch.atan2(2.0 * m12_g[ar_b, best_g], m11_g[ar_b, best_g] - m22_g[ar_b, best_g])
        phase_bf = torch.exp(1j * (2.0 * np.pi * tau_b[:, None] * f_t[None, :] + phi0_b[:, None]).to(torch.complex128))
        SA_r = SA * phase_bf[:, :, None]
        SB_r = SB * phase_bf[:, :, None]
        WSA_r = torch.matmul(W_cd, SA_r.unsqueeze(-1)).squeeze(-1)
        WSB_r = torch.matmul(W_cd, SB_r.unsqueeze(-1)).squeeze(-1)
        PA_r = torch.matmul(ReW_inv, WSA_r.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
        PB_r = torch.matmul(ReW_inv, WSB_r.real.unsqueeze(-1)).squeeze(-1).to(torch.complex128)
        QA_t = SA - PA_r * phase_bf.conj()[:, :, None]
        QB_t = SB - PB_r * phase_bf.conj()[:, :, None]
        WQB_t = torch.matmul(W_cd, QB_t.unsqueeze(-1)).squeeze(-1)
        tau_v = inv_sh2_b * torch.real((QA_t.conj() * WQB_t).sum(dim=-1)).sum(dim=-1)
        return tot_v, nt_v, tau_v

    obs_tot, obs_nt, obs_tau = 0.0, 0.0, 0.0
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=DEV)
            a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=DEV)
            b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=DEV)
            k_cd = int(len(cd_ix) * K)
            sh2 = torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).unsqueeze(0)
            Y_cd1 = Yt[cd_ix].reshape(1, k_cd, F, M)
            SA1 = ((Yt[a_ix] * Ht[a_ix].conj()[:, :, :, None]).sum(dim=(0, 1)) / float(len(a_ix) * K)).unsqueeze(0)
            SB1 = ((Yt[b_ix] * Ht[b_ix].conj()[:, :, :, None]).sum(dim=(0, 1)) / float(len(b_ix) * K)).unsqueeze(0)
            SCD1 = ((Yt[cd_ix] * Ht[cd_ix].conj()[:, :, :, None]).sum(dim=(0, 1)) / float(k_cd)).unsqueeze(0)
            tv, nv, tauv = _score_batch(Y_cd1, SA1, SB1, SCD1, 1.0 / torch.clamp(sh2, min=1e-30), k_cd)
            obs_tot += float(tv[0].item()) / 6.0
            obs_nt += float(nv[0].item()) / 6.0
            obs_tau += float(tauv[0].item()) / 6.0

    if only_obs or n_perm <= 0:
        return {"total": obs_tot, "cert": {"NT": obs_nt, "NT_tau": obs_tau}}

    T_nt = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT", basis=None, max_pca_rank=q, tau_max_s=tau_max_s)
    T_tau = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT_tau", basis=None, max_pca_rank=q, tau_max_s=tau_max_s)

    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(L) for _ in range(n_perm)], axis=0)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=DEV)

    surr_dict = {}
    batch_sz = 50
    for k_name, T_np in [("NT", T_nt), ("NT_tau", T_tau)]:
        T_t = torch.as_tensor(T_np, dtype=torch.complex128, device=DEV)
        H_pred = Ht[:, :, :, None] * T_t[None, None, :, :]
        Xi = Yt - H_pred
        out_arr = np.zeros(n_perm, dtype=np.float64)
        for st in range(0, n_perm, batch_sz):
            ed = min(n_perm, st + batch_sz)
            pb = perms_t[st:ed]
            Bc = ed - st
            acc = torch.zeros(Bc, dtype=torch.float64, device=DEV)
            for a_i in range(4):
                for b_i in range(a_i + 1, 4):
                    c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                    cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=DEV)
                    a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=DEV)
                    b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=DEV)
                    k_cd = int(len(cd_ix) * K)
                    inv_sh2_s = 1.0 / max(float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item()), 1e-30)
                    inv_sh2_b = torch.full((Bc,), inv_sh2_s, dtype=torch.float64, device=DEV)
                    Y_cd_p = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(Bc, k_cd, F, M)
                    SA_m = ((H_pred[a_ix][None] + Xi[pb[:, a_ix]]) * Ht[a_ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(len(a_ix) * K)
                    SB_m = ((H_pred[b_ix][None] + Xi[pb[:, b_ix]]) * Ht[b_ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(len(b_ix) * K)
                    SCD_m = ((H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]) * Ht[cd_ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(k_cd)
                    _, nv, tauv = _score_batch(Y_cd_p, SA_m, SB_m, SCD_m, inv_sh2_b, k_cd)
                    acc += nv if k_name == "NT" else tauv
            out_arr[st:ed] = (acc / 6.0).cpu().numpy()
        surr_dict[k_name] = out_arr

    return {
        "total": obs_tot,
        "cert": {"NT": obs_nt, "NT_tau": obs_tau},
        "pvals_refitted": {
            "NT": float((1 + np.sum(surr_dict["NT"] >= obs_nt)) / (1 + n_perm)),
            "NT_tau": float((1 + np.sum(surr_dict["NT_tau"] >= obs_tau)) / (1 + n_perm)),
        },
        "surrogate_draws": surr_dict,
    }


def fit_least_favorable_boundary_transfer(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    basis: np.ndarray,
    eta2: float,
) -> np.ndarray:
    Syy, Syh, Shh, k_all = cross_spectra_from_tapers(Y_b, H_b)
    B = orthonormalize_real_basis(basis)
    F, d = Syh.shape
    r = B.shape[1]
    P_par = B @ B.T
    P_perp = np.eye(d) - P_par
    eta = float(np.sqrt(eta2))
    u_svd, _, _ = np.linalg.svd(P_perp)
    Q_perp = u_svd[:, : d - r]

    shh_safe = np.maximum(Shh, 1e-30)
    S_par = Syh @ P_par
    S_perp = Syh @ P_perp
    n_par = np.linalg.norm(S_par, axis=1)
    n_perp = np.linalg.norm(S_perp, axis=1)

    S_xi = Syy - (Syh[:, :, None] * Syh[:, None, :].conj()) / shh_safe[:, None, None]
    cov_perp_sub = np.einsum("ir,fij,js->frs", Q_perp, S_xi.real, Q_perp, optimize=True)
    _, evecs_p = np.linalg.eigh(cov_perp_sub)
    v_max_perp = np.einsum("ir,fr->fi", Q_perp, evecs_p[:, :, -1], optimize=True)

    tr_par = np.einsum("ir,fij,jr->f", B, S_xi.real, B, optimize=True)
    tr_perp = np.trace(cov_perp_sub, axis1=1, axis2=2)
    noise_par2 = (shh_safe / max(float(k_all), 1.0)) * np.maximum(tr_par, 0.0)
    noise_perp2 = (shh_safe / max(float(k_all), 1.0)) * np.maximum(tr_perp, 0.0)
    mu_par_deb = np.sqrt(np.maximum(0.0, n_par * n_par - noise_par2))
    mu_perp_deb = np.sqrt(np.maximum(0.0, n_perp * n_perp - noise_perp2))
    alpha_lf = np.maximum(mu_par_deb, (mu_par_deb + eta * mu_perp_deb) / (1.0 + eta2))

    T_lf = np.zeros((F, d), dtype=np.complex128)
    b0 = (B[:, 0] / np.linalg.norm(B[:, 0])).astype(np.complex128)
    for f_i in range(F):
        if n_par[f_i] > 1e-20:
            u_par = S_par[f_i] / n_par[f_i]
            dom = S_par[f_i, int(np.argmax(np.abs(S_par[f_i])))]
            ph = dom / max(abs(dom), 1e-30)
        else:
            u_par = b0
            ph = 1.0 + 0.0j
        T_lf[f_i] = (alpha_lf[f_i] * u_par + (eta * alpha_lf[f_i]) * (v_max_perp[f_i] * ph)) / shh_safe[f_i]
    return T_lf


def eval_delta_a_eta_surrogates_gpu(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    folds: list[np.ndarray],
    basis: np.ndarray,
    eta2: float = 0.065,
    session_blocks: list[np.ndarray] | None = None,
    n_perm: int = 400,
    seed: int = 20261120,
    mode: str = "boundary_lf",
    fast_fp32_lmax: bool = False,
) -> dict:
    """Pure cuBLAS + power-iteration evaluation of Delta_{A,eta} (zero cuSOLVER overhead)."""
    from recoverability.surrogates import _fit_pooled_null_transfer

    L, K, F, M = Y_b.shape
    B_orth = orthonormalize_real_basis(basis)
    Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=DEV)
    Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=DEV)
    P_par = torch.as_tensor(B_orth @ B_orth.T, dtype=torch.complex128, device=DEV)

    def _lmax_pow(Syy_t: torch.Tensor) -> torch.Tensor:
        if fast_fp32_lmax:
            S_w = Syy_t.to(torch.complex64)
            v = torch.ones(*S_w.shape[:-1], 1, dtype=torch.complex64, device=DEV)
            for _ in range(13):
                v = torch.matmul(S_w, v)
                v = v / torch.clamp(torch.linalg.norm(v, dim=-2, keepdim=True), min=1e-20)
            return torch.real(torch.matmul(v.conj().transpose(-1, -2), torch.matmul(S_w, v))).squeeze(-1).squeeze(-1).to(torch.float64)
        v = torch.ones(*Syy_t.shape[:-1], 1, dtype=torch.complex128, device=DEV)
        for _ in range(14):
            v = torch.matmul(Syy_t, v)
            v = v / torch.clamp(torch.linalg.norm(v, dim=-2, keepdim=True), min=1e-30)
        return torch.real(torch.matmul(v.conj().transpose(-1, -2), torch.matmul(Syy_t, v))).squeeze(-1).squeeze(-1)

    obs_acc = 0.0
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=DEV)
            a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=DEV)
            b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=DEV)
            k_cd = int(len(cd_ix) * K)
            sh2 = float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
            Y_cd = Yt[cd_ix].reshape(k_cd, F, M).permute(1, 2, 0).contiguous()  # (F, M, k_cd)
            Syy_cd = torch.matmul(Y_cd, Y_cd.conj().transpose(-1, -2)) / float(k_cd)
            lmax = _lmax_pow(Syy_cd)
            SA = (Yt[a_ix] * Ht[a_ix].conj()[:, :, :, None]).sum(dim=(0, 1)) / float(len(a_ix) * K)
            SB = (Yt[b_ix] * Ht[b_ix].conj()[:, :, :, None]).sum(dim=(0, 1)) / float(len(b_ix) * K)
            SA_par = torch.matmul(SA, P_par)
            SB_par = torch.matmul(SB, P_par)
            SA_perp, SB_perp = SA - SA_par, SB - SB_par
            num = torch.real((SA_perp.conj() * SB_perp).sum(dim=-1)) - eta2 * torch.real((SA_par.conj() * SB_par).sum(dim=-1))
            obs_acc += float((num / torch.clamp(lmax, min=1e-30)).sum().item()) / max(sh2, 1e-30)
    obs_delta = obs_acc / 6.0

    if mode == "boundary_lf":
        T_np = fit_least_favorable_boundary_transfer(Y_b, H_b, B_orth, eta2=eta2)
    elif mode == "interior_na":
        T_np = _fit_pooled_null_transfer(Y_b, H_b, np.arange(F, dtype=np.float64), "NA", basis=B_orth, max_pca_rank=None)
    else:
        raise ValueError(mode)

    rng = np.random.default_rng(seed)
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

    perms_t = torch.as_tensor(perms, dtype=torch.long, device=DEV)
    T_t = torch.as_tensor(T_np, dtype=torch.complex128, device=DEV)
    H_pred = Ht[:, :, :, None] * T_t[None, None, :, :]
    Xi = Yt - H_pred

    surr_arr = np.zeros(n_perm, dtype=np.float64)
    batch_sz = 25 if (L * F) > 20000 else 50
    for st in range(0, n_perm, batch_sz):
        ed = min(n_perm, st + batch_sz)
        pb = perms_t[st:ed]
        Bc = ed - st
        acc = torch.zeros(Bc, dtype=torch.float64, device=DEV)
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=DEV)
                a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=DEV)
                b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=DEV)
                k_cd = int(len(cd_ix) * K)
                inv_sh2 = 1.0 / max(float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item()), 1e-30)
                Y_cd_p = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(Bc, k_cd, F, M)
                if fast_fp32_lmax:
                    Y32 = Y_cd_p.to(torch.complex64).permute(0, 2, 3, 1).contiguous()
                    S32 = torch.matmul(Y32, Y32.conj().transpose(-1, -2)) / float(k_cd)
                    v32 = torch.ones(Bc, F, M, 1, dtype=torch.complex64, device=DEV)
                    for _ in range(13):
                        v32 = torch.matmul(S32, v32)
                        v32 = v32 / torch.clamp(torch.linalg.norm(v32, dim=-2, keepdim=True), min=1e-20)
                    lmax = torch.real(torch.matmul(v32.conj().transpose(-1, -2), torch.matmul(S32, v32))).squeeze(-1).squeeze(-1).to(torch.float64)
                else:
                    Y64 = Y_cd_p.permute(0, 2, 3, 1).contiguous()
                    S64 = torch.matmul(Y64, Y64.conj().transpose(-1, -2)) / float(k_cd)
                    lmax = _lmax_pow(S64)

                SA = ((H_pred[a_ix][None] + Xi[pb[:, a_ix]]) * Ht[a_ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(len(a_ix) * K)
                SB = ((H_pred[b_ix][None] + Xi[pb[:, b_ix]]) * Ht[b_ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(len(b_ix) * K)
                SA_par = torch.matmul(SA, P_par)
                SB_par = torch.matmul(SB, P_par)
                SA_perp, SB_perp = SA - SA_par, SB - SB_par
                num = torch.real((SA_perp.conj() * SB_perp).sum(dim=-1)) - eta2 * torch.real((SA_par.conj() * SB_par).sum(dim=-1))
                acc += inv_sh2 * (num / torch.clamp(lmax, min=1e-30)).sum(dim=1)
        surr_arr[st:ed] = (acc / 6.0).cpu().numpy()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()

    pval = float((1 + np.sum(surr_arr >= obs_delta)) / (1 + n_perm))
    return {
        "obs_delta": obs_delta,
        "pval": pval,
        "surr_mean": float(np.mean(surr_arr)),
        "surr_q95": float(np.quantile(surr_arr, 0.95)),
        "surr_draws": surr_arr,
    }


def gpu_nt_loose_eb_only(Y_b: np.ndarray, H_b: np.ndarray, f_band: np.ndarray, folds: list[np.ndarray], n_perm: int = 100, seed: int = 1) -> tuple[float, float, float]:
    """Fast GPU + CPU-L1 inverse evaluation of ONLY NT_loose raw, EB-centered, and p-value."""
    from recoverability.surrogates import _fit_pooled_null_transfer

    obs = cv_decompose(Y_b, H_b, f_band, band=(float(f_band[0]), float(f_band[-1])), basis=None, include_loose_cones=True)
    raw_ntl = obs["cert"]["NT_loose"]
    L, K, F, M = Y_b.shape
    T_ntl = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT_loose", basis=None, max_pca_rank=None)
    Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=DEV)
    Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=DEV)
    T_t = torch.as_tensor(T_ntl, dtype=torch.complex128, device=DEV)
    H_pred = Ht[:, :, :, None] * T_t[None, None, :, :]
    Xi = Yt - H_pred

    rng = np.random.default_rng(seed)
    perms_t = torch.as_tensor(np.stack([rng.permutation(L) for _ in range(n_perm)], axis=0), dtype=torch.long, device=DEV)
    eye_m = np.eye(M, dtype=np.complex128)[None, None, :, :]

    acc = torch.zeros(n_perm, dtype=torch.float64, device=DEV)
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=DEV)
            a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=DEV)
            b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=DEV)
            c_ix = torch.as_tensor(folds[c_i], dtype=torch.long, device=DEV)
            d_ix = torch.as_tensor(folds[d_i], dtype=torch.long, device=DEV)
            k_cd = int(len(cd_ix) * K)
            inv_sh2 = 1.0 / max(float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item()), 1e-30)
            Y_bfmk = (H_pred[cd_ix][None] + Xi[perms_t[:, cd_ix]]).reshape(n_perm, k_cd, F, M).permute(0, 2, 3, 1).contiguous()
            Syy_np = (torch.matmul(Y_bfmk, Y_bfmk.conj().transpose(-1, -2)) / float(k_cd)).cpu().numpy()
            tr_s = np.real(np.trace(Syy_np, axis1=2, axis2=3)) / float(M)
            W_np = (float(k_cd - M) / float(k_cd)) * np.linalg.inv(Syy_np + (1e-9 * np.maximum(tr_s, 1e-30))[:, :, None, None] * eye_m)
            ReW_inv_np = np.linalg.inv(np.ascontiguousarray(W_np.real))
            W_cd = torch.as_tensor(W_np, dtype=torch.complex128, device=DEV)
            ReW_inv = torch.as_tensor(ReW_inv_np, dtype=torch.float64, device=DEV)

            def _sf(ix):
                return ((H_pred[ix][None] + Xi[perms_t[:, ix]]) * Ht[ix].conj()[None, :, :, :, None]).sum(dim=(1, 2)) / float(len(ix) * K)

            SA, SB, SC, SD = _sf(a_ix), _sf(b_ix), _sf(c_ix), _sf(d_ix)

            def _lp(U_in):
                WU = torch.matmul(W_cd, U_in.unsqueeze(-1)).squeeze(-1)
                zr, zi = WU.real, WU.imag
                gzr = torch.matmul(ReW_inv, zr.unsqueeze(-1)).squeeze(-1)
                gzi = torch.matmul(ReW_inv, zi.unsqueeze(-1)).squeeze(-1)
                m11 = (zr * gzr).sum(dim=-1)
                m22 = (zi * gzi).sum(dim=-1)
                m12 = (zr * gzi).sum(dim=-1)
                th = 0.5 * torch.atan2(2.0 * m12, m11 - m22)
                beta = torch.cos(th).unsqueeze(-1) * gzr + torch.sin(th).unsqueeze(-1) * gzi
                return torch.exp(1j * th.to(torch.complex128)).unsqueeze(-1) * beta.to(torch.complex128)

            FC, FD = _lp(SC), _lp(SD)
            q1 = torch.real(((SA - FC).conj() * torch.matmul(W_cd, (SB - FD).unsqueeze(-1)).squeeze(-1)).sum(dim=-1)).sum(dim=-1)
            q2 = torch.real(((SA - FD).conj() * torch.matmul(W_cd, (SB - FC).unsqueeze(-1)).squeeze(-1)).sum(dim=-1)).sum(dim=-1)
            acc += 0.5 * inv_sh2 * (q1 + q2)

    surr = (acc / 6.0).cpu().numpy()
    pval = float((1 + np.sum(surr >= raw_ntl)) / (1 + n_perm))
    return raw_ntl, float(raw_ntl - np.mean(surr)), pval


def cv_within_fold_template_subtracted_gpu(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    fs: float = 200.0,
    band: tuple[float, float] = (2.0, 40.0),
    nw: float = 1.5,
    k_tapers: int = 2,
    max_pca_rank: int | None = None,
    n_perm: int = 400,
    seed: int = 20261121,
) -> dict:
    L = y_epochs.shape[0]
    folds = make_folds(L, n_folds=4, mode="contiguous")
    yr0, _ = apply_avg_ref(y_epochs)
    Yt0, Ht0, fq = gpu_multitaper_fft(yr0, h_epochs, fs, nw=nw, k_tapers=k_tapers)
    bm = (fq >= band[0]) & (fq <= band[1])
    Yb0, Hb0, fb = Yt0[:, :, bm, :], Ht0[:, :, bm], fq[bm]
    _, K, F, _ = Yb0.shape

    Yd_obs = np.empty_like(Yb0)
    Hd_obs = np.empty_like(Hb0)
    for f_ix in folds:
        lf = len(f_ix)
        bessel = np.sqrt(float(lf) / max(float(lf - 1), 1.0))
        Yd_obs[f_ix] = bessel * (Yb0[f_ix] - np.mean(Yb0[f_ix], axis=0, keepdims=True))
        Hd_obs[f_ix] = bessel * (Hb0[f_ix] - np.mean(Hb0[f_ix], axis=0, keepdims=True))

    cv_obs = cv_decompose(Yd_obs, Hd_obs, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=max_pca_rank, include_loose_cones=False)

    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(L) for _ in range(n_perm)], axis=0)
    Hp_all = Hb0[perms]
    for f_ix in folds:
        lf = len(f_ix)
        bessel = np.sqrt(float(lf) / max(float(lf - 1), 1.0))
        Hp_all[:, f_ix] = bessel * (Hp_all[:, f_ix] - np.mean(Hp_all[:, f_ix], axis=1, keepdims=True))

    Yt_d = torch.as_tensor(Yd_obs, dtype=torch.complex128, device=DEV)
    Ht_p = torch.as_tensor(Hp_all, dtype=torch.complex128, device=DEV)

    null_tot = torch.zeros(n_perm, dtype=torch.float64, device=DEV)
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, _, _, k_eff = cross_spectra_from_tapers(Yd_obs, Hd_obs, cd_ix)
            W_np, U_np, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=max_pca_rank)
            W_t = torch.as_tensor(W_np, dtype=torch.complex128, device=DEV)
            Ya = Yt_d[folds[a_i]]
            Yb_f = Yt_d[folds[b_i]]
            if U_np is not None:
                U_t = torch.as_tensor(U_np, dtype=torch.complex128, device=DEV)
                Ya = torch.matmul(Ya, U_t)
                Yb_f = torch.matmul(Yb_f, U_t)
            SA = (Ya[None] * Ht_p[:, folds[a_i]].conj()[:, :, :, :, None]).sum(dim=(1, 2)) / float(len(folds[a_i]) * K)
            SB = (Yb_f[None] * Ht_p[:, folds[b_i]].conj()[:, :, :, :, None]).sum(dim=(1, 2)) / float(len(folds[b_i]) * K)
            sh2 = torch.sum(torch.mean(torch.abs(Ht_p[:, cd_ix].reshape(n_perm, len(cd_ix) * K, F)) ** 2, dim=1), dim=1)
            WSB = torch.matmul(W_t[None], SB.unsqueeze(-1)).squeeze(-1)
            null_tot += torch.real((SA.conj() * WSB).sum(dim=-1)).sum(dim=-1) / torch.clamp(sh2, min=1e-30)

    null_np = (null_tot / 6.0).cpu().numpy()
    p_tot = float((1 + np.sum(null_np >= cv_obs["total"])) / (1 + n_perm))
    return {
        "R2_total_residual": cv_obs["total"],
        "incomp_NT_residual": cv_obs["cert"]["NT"],
        "incomp_NT_tau_residual": cv_obs["cert"]["NT_tau"],
        "null_mean_R2_total_residual": float(np.mean(null_np)),
        "p_R2_total_residual": p_tot,
        "_null_tot_res": null_np,
    }


def group_null_resampling(obs_vals: np.ndarray, null_draws_list: list[np.ndarray], n_mc: int = 100000, seed: int = 42) -> dict:
    obs_vals = np.asarray(obs_vals, dtype=np.float64)
    N = len(obs_vals)
    obs_mean = float(np.mean(obs_vals))
    rng = np.random.default_rng(seed)
    grp_null = np.zeros(n_mc, dtype=np.float64)
    for nd in null_draws_list:
        idx = rng.integers(0, len(nd), size=n_mc)
        grp_null += nd[idx]
    grp_null /= float(N)
    pval = float((1 + np.sum(grp_null >= obs_mean)) / (1 + n_mc))
    ci_lo, ci_hi = bootstrap_ci(obs_vals, stat_fn=np.mean, n_boot=10000, seed=seed)
    return {
        "n": int(N),
        "mean": obs_mean,
        "mean_ci95": [float(ci_lo), float(ci_hi)],
        "median": float(np.median(obs_vals)),
        "iqr": [float(np.percentile(obs_vals, 25)), float(np.percentile(obs_vals, 75))],
        "n_positive": int(np.sum(obs_vals > 0)),
        "p_group_null_resampling": pval,
        "null_group_mean": float(np.mean(grp_null)),
    }


# ---------------------------------------------------------------------------
# Module A: estimator and PCA calibration
# ---------------------------------------------------------------------------

def run_v2_a_estimator_calibration() -> dict:
    t0 = time.time()
    print("[calibration] Starting GPU calibration suite...")
    from calibration_and_cohorts import cv_template_subtracted_ied

    r1_prev = json.loads((ROOT / "results" / "calibration" / "r1_synthetic_and_forward.json").read_text(encoding="utf-8"))
    mc_prev = r1_prev["mc_200rep_null_calibration"]

    npz = np.load(ROOT / "results" / "forward_subspaces" / "montage_subspaces_50hcp.npz")
    sub_meta = json.loads((ROOT / "results" / "forward_subspaces" / "subspace_summary.json").read_text(encoding="utf-8"))
    subspace_by_key = {
        row["montage_key"]: np.asarray(npz[f"{row['tag']}_bilateral__basis_r_star"], dtype=np.float64)
        for row in sub_meta["subspaces"]
        if row["hemisphere"] == "bilateral"
    }
    B4 = subspace_by_key[sub_meta["subject_montage_key"]["sub-01"]]
    d, r = B4.shape

    rng_g = np.random.default_rng(20261120)
    K_cd = 96
    s_true = np.zeros(d, dtype=np.complex128)
    s_true[0], s_true[1] = 0.25 + 0.0j, 0.0 + 0.20j
    r2_tot_id = float(np.sum(np.abs(s_true) ** 2))
    r2_nt_id = float(np.sum(s_true.imag ** 2))
    emp_tot_id, emp_nt_id = [], []
    for _ in range(10000):
        Z_cd = (rng_g.standard_normal((K_cd, d)) + 1j * rng_g.standard_normal((K_cd, d))) / np.sqrt(2.0)
        Syy_cd = (Z_cd.T @ Z_cd.conj()) / K_cd
        W_cd = ((K_cd - d) / K_cd) * np.linalg.inv(Syy_cd)
        emp_tot_id.append(float(np.real(s_true.conj() @ W_cd @ s_true)))
        PA = np.linalg.solve(W_cd.real, np.real(W_cd @ s_true))
        Q = s_true - PA
        emp_nt_id.append(float(np.real(Q.conj() @ W_cd @ Q)))

    ideal_gaussian_verification = {
        "K_cd": K_cd,
        "d": d,
        "analytical_factor_NT": round(float(2 * (K_cd - d) / (2 * K_cd - d - 1)), 5),
        "empirical_ratio_NT_10000rep": round(float(np.mean(emp_nt_id) / r2_nt_id), 5),
        "empirical_ratio_total_10000rep": round(float(np.mean(emp_tot_id) / r2_tot_id), 5),
        "analytical_factor_NA": round(float((K_cd - d) / (K_cd - r)), 5),
        "analytical_factor_NT_WM_Keff308": round(float(2 * (308 - d) / (2 * 308 - d - 1)), 5),
    }

    fs = 200.0
    a_dir = B4 @ np.array([0.7, -0.5, 0.4, 0.2])
    a_dir /= np.linalg.norm(a_dir)
    u_perp_raw = np.arange(1, d + 1, dtype=np.float64)
    a_ext = u_perp_raw - B4 @ (B4.T @ u_perp_raw)
    a_ext /= np.linalg.norm(a_ext)
    M_cov = np.random.default_rng(77).standard_normal((10, d))
    eigs_xi = np.linalg.eigvalsh(M_cov.T @ M_cov + (0.3 ** 2) * np.eye(d))

    def _stats_pct(arr):
        a = np.asarray(arr, dtype=np.float64) * 100.0
        m, sd = float(np.mean(a)), float(np.std(a, ddof=1))
        se = sd / np.sqrt(len(a))
        return {"mean_pct": round(m, 3), "sd_pct": round(sd, 3), "ci95_pct": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)]}

    def _fpr_dict(parr):
        k = int(np.sum(np.asarray(parr) <= 0.05))
        n = len(parr)
        return {"k": k, "n": n, "rate": round(k / n, 4), "ci95": clopper_pearson_ci(k, n)}

    # 2. Vectorized 200-rep H0 + Marzetti MIM + EB NT_loose Type-I FPR
    L_mc, N_mc = 48, 400
    t_mc = (np.arange(N_mc) / fs)[None, :]
    marz_h0, plug_ind, marz_ind, split_ind, p_ntl = [], [], [], [], []
    folds_mc = make_folds(L_mc, 4)
    for r_i in range(200):
        rg = np.random.default_rng(5000 + r_i)
        s = np.cos(2 * np.pi * 7.0 * t_mc + rg.uniform(0, 2 * np.pi, size=(L_mc, 1))) + 0.8 * rg.standard_normal((L_mc, N_mc))
        si = np.cos(2 * np.pi * 7.0 * t_mc + rg.uniform(0, 2 * np.pi, size=(L_mc, 1))) + 0.8 * rg.standard_normal((L_mc, N_mc))
        xi = rg.standard_normal((L_mc, N_mc, 10)) @ M_cov + 0.3 * rg.standard_normal((L_mc, N_mc, d))
        y_m = 0.45 * s[:, :, None] * a_dir[None, None, :] + xi
        h_m = s + 0.2 * rg.standard_normal((L_mc, N_mc))
        h_ind = si + 0.2 * rg.standard_normal((L_mc, N_mc))

        Yt, Ht, fq = gpu_multitaper_fft(y_m, h_m, fs, 2.5, 4)
        _, Ht_ind, _ = gpu_multitaper_fft(y_m, h_ind, fs, 2.5, 4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Yb, Hb, fb, Hb_ind = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], Ht_ind[:, :, bm]

        Syy_all, Syh_all, Shh_all, k_all = cross_spectra_from_tapers(Yb, Hb)
        ReS_inv = np.linalg.inv(Syy_all.real + 1e-9 * np.eye(d)[None])
        mim_f = np.einsum("fi,fij,fj->f", Syh_all.imag, ReS_inv, Syh_all.imag, optimize=True) / np.maximum(Shh_all, 1e-30)
        w_f = Shh_all / np.sum(Shh_all)
        marz_h0.append(float(np.sum(w_f * (mim_f - float(d) / (2.0 * float(k_all))))))

        _, Syh_i, Shh_i, _ = cross_spectra_from_tapers(Yb, Hb_ind)
        mim_i = np.einsum("fi,fij,fj->f", Syh_i.imag, ReS_inv, Syh_i.imag, optimize=True) / np.maximum(Shh_i, 1e-30)
        w_i = Shh_i / np.sum(Shh_i)
        plug_ind.append(float(np.sum(w_i * mim_i)))
        marz_ind.append(float(np.sum(w_i * (mim_i - float(d) / (2.0 * float(k_all))))))
        split_ind.append(cv_decompose(Yb, Hb_ind, fb, band=(float(fb[0]), float(fb[-1])), basis=None, include_loose_cones=False)["cert"]["NT"])

        _, _, pv = gpu_nt_loose_eb_only(Yb, Hb, fb, folds_mc, n_perm=100, seed=9000 + r_i)
        p_ntl.append(pv)
    print(f"  [calibration 1-2] Done ({time.time()-t0:.1f}s): EB NT_loose FPR={np.mean(np.array(p_ntl)<=0.05):.3f}")

    # 3. Vectorized Nonzero H1 Calibration (L=48 & L=152)
    def _gen_h1_vec(L_ep: int, rg_seed: int):
        rg_h = np.random.default_rng(rg_seed)
        lag = 5
        tv = (np.arange(400 + lag) / fs)[None, :]
        f0 = rg_h.uniform(6.0, 8.0, size=(L_ep, 1))
        ph = rg_h.uniform(0, 2 * np.pi, size=(L_ep, 1))
        sf = np.cos(2 * np.pi * f0 * tv + ph) + 0.7 * rg_h.standard_normal((L_ep, 400 + lag))
        sc, sl = sf[:, lag:], sf[:, :-lag]
        xi = rg_h.standard_normal((L_ep, 400, 10)) @ M_cov + 0.3 * rg_h.standard_normal((L_ep, 400, d))
        ye = 0.38 * sc[:, :, None] * a_dir[None, None, :] + 0.30 * sl[:, :, None] * a_ext[None, None, :] + xi
        he = sc + 0.20 * rg_h.standard_normal((L_ep, 400))
        return ye, he

    y_pop, h_pop = _gen_h1_vec(5000, 77777)
    Yt_p, Ht_p, fq_p = gpu_multitaper_fft(y_pop, h_pop, fs, 2.5, 4)
    bm_p = (fq_p >= 2.0) & (fq_p <= 45.0)
    Syy_p, Syh_p, Shh_p, _ = cross_spectra_from_tapers(Yt_p[:, :, bm_p, :], Ht_p[:, :, bm_p])
    W_p = np.linalg.inv(Syy_p)
    sh2_p = float(np.sum(Shh_p))
    pop_tot = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Syh_p.conj(), W_p, Syh_p, optimize=True))) / sh2_p)
    P_nt_p = project_NAT(Syh_p, W_p, None)
    pop_nt = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_p - P_nt_p).conj(), W_p, Syh_p - P_nt_p, optimize=True))) / sh2_p)
    t_p, ph_p = fit_smooth_delay_params(Syh_p, W_p, fq_p[bm_p], weights=1.0 / sh2_p, basis=None, tau_max_s=0.050)
    P_tau_p = project_NT_smooth_delay(Syh_p, W_p, fq_p[bm_p], t_p, ph_p, None)
    pop_tau = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_p - P_tau_p).conj(), W_p, Syh_p - P_tau_p, optimize=True))) / sh2_p)
    P_ntl_p, _, _ = project_NAT_loose(Syh_p, W_p, None)
    pop_ntl = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_p - P_ntl_p).conj(), W_p, Syh_p - P_ntl_p, optimize=True))) / sh2_p)
    P_na_p = project_NA(Syh_p, W_p, B4)
    pop_na = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_p - P_na_p).conj(), W_p, Syh_p - P_na_p, optimize=True))) / sh2_p)

    h1_results = {
        "population_truth_pct": {
            "R2_total": round(pop_tot * 100.0, 3),
            "incomp_NT": round(pop_nt * 100.0, 3),
            "incomp_NT_tau": round(pop_tau * 100.0, 3),
            "incomp_NT_loose": round(pop_ntl * 100.0, 3),
            "incomp_NA": round(pop_na * 100.0, 3),
        }
    }
    for tag_L, L_val in [("L48_Keff96", 48), ("L152_Keff304_WM_median", 152)]:
        t_l, nt_l, tau_l, ntl_eb_l, na_l = [], [], [], [], []
        folds_v = make_folds(L_val, 4)
        for r_i in range(150):
            ye, he = _gen_h1_vec(L_val, 30000 + L_val * 100 + r_i)
            Yt_e, Ht_e, fq_e = gpu_multitaper_fft(ye, he, fs, 2.5, 4)
            bm_e = (fq_e >= 2.0) & (fq_e <= 45.0)
            cv = cv_decompose(Yt_e, Ht_e, fq_e, band=(2.0, 45.0), basis=B4, include_loose_cones=True)
            _, eb_v, _ = gpu_nt_loose_eb_only(Yt_e[:, :, bm_e, :], Ht_e[:, :, bm_e], fq_e[bm_e], folds_v, n_perm=50, seed=40000 + r_i)
            t_l.append(cv["total"])
            nt_l.append(cv["cert"]["NT"])
            tau_l.append(cv["cert"]["NT_tau"])
            ntl_eb_l.append(eb_v)
            na_l.append(cv["cert"]["NA"])
        h1_results[tag_L] = {
            "L": L_val,
            "K_eff_CD": (L_val // 2) * 4,
            "R2_total": _stats_pct(t_l),
            "incomp_NT": _stats_pct(nt_l),
            "incomp_NT_tau": _stats_pct(tau_l),
            "incomp_NT_loose_eb": _stats_pct(ntl_eb_l),
            "incomp_NA": _stats_pct(na_l),
        }
    print(f"  [calibration 3] Nonzero H1 calibration done ({time.time()-t0:.1f}s)")

    # 4. Short-window HD-EEG PCA calibration (150 reps using GPU block-subspace PCA)
    d_hd, N_hd = 199, 100
    rng_hd0 = np.random.default_rng(888)
    M_hd_bg = rng_hd0.standard_normal((18, d_hd)) * np.linspace(2.5, 0.4, 18)[:, None]
    a_hd_dir = M_hd_bg[2] / np.linalg.norm(M_hd_bg[2])
    a_hd_tail = rng_hd0.standard_normal(d_hd)
    a_hd_tail /= np.linalg.norm(a_hd_tail)
    a_hd_dir = 0.85 * a_hd_dir + 0.5268 * a_hd_tail
    a_hd_dir /= np.linalg.norm(a_hd_dir)
    a_hd_ext = 0.80 * (M_hd_bg[4] / np.linalg.norm(M_hd_bg[4])) + 0.60 * (rng_hd0.standard_normal(d_hd) / np.sqrt(d_hd))
    a_hd_ext /= np.linalg.norm(a_hd_ext)

    def _gen_hd_vec(L_ep: int, is_h1: bool, seed_i: int):
        rg_x = np.random.default_rng(seed_i)
        lag = 5
        tv = (np.arange(N_hd + lag) / fs)[None, :]
        f0 = rg_x.uniform(6.5, 9.5, size=(L_ep, 1))
        ph = rg_x.uniform(0, 2 * np.pi, size=(L_ep, 1))
        sf = np.cos(2 * np.pi * f0 * tv + ph) + 0.6 * rg_x.standard_normal((L_ep, N_hd + lag))
        sc, sl = sf[:, lag:], sf[:, :-lag]
        xi = rg_x.standard_normal((L_ep, N_hd, 18)) @ M_hd_bg + 0.25 * rg_x.standard_normal((L_ep, N_hd, d_hd))
        if is_h1:
            ye = 1.6 * sc[:, :, None] * a_hd_dir[None, None, :] + 1.3 * sl[:, :, None] * a_hd_ext[None, None, :] + xi
        else:
            ye = 2.0 * sc[:, :, None] * a_hd_dir[None, None, :] + xi
        he = sc + 0.2 * rg_x.standard_normal((L_ep, N_hd))
        return ye, he

    yp_hd, hp_hd = _gen_hd_vec(3000, True, 99991)
    Yt_hdp, Ht_hdp, fq_hd = gpu_multitaper_fft(yp_hd, hp_hd, fs, 1.5, 2)
    bm_hd = (fq_hd >= 2.0) & (fq_hd <= 35.0)
    Syy_hdp, Syh_hdp, Shh_hdp, _ = cross_spectra_from_tapers(Yt_hdp[:, :, bm_hd, :], Ht_hdp[:, :, bm_hd])
    sh2_hdp = float(np.sum(Shh_hdp))
    W_hdp = np.linalg.inv(Syy_hdp)
    hd_pop_full_tot = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Syh_hdp.conj(), W_hdp, Syh_hdp, optimize=True))) / sh2_hdp)
    th_p, phh_p = fit_smooth_delay_params(Syh_hdp, W_hdp, fq_hd[bm_hd], weights=1.0 / sh2_hdp, basis=None, tau_max_s=0.050)
    Phd_tau = project_NT_smooth_delay(Syh_hdp, W_hdp, fq_hd[bm_hd], th_p, phh_p, None)
    hd_pop_full_tau = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_hdp - Phd_tau).conj(), W_hdp, Syh_hdp - Phd_tau, optimize=True))) / sh2_hdp)

    _, evecs_hd = np.linalg.eigh(np.mean(Syy_hdp.real, axis=0))
    hd_subspace_truth = {}
    for q_v in (6, 12):
        Uq = evecs_hd[:, ::-1][:, :q_v]
        Syy_q = np.einsum("ir,fij,js->frs", Uq, Syy_hdp, Uq, optimize=True)
        Syh_q = Syh_hdp @ Uq
        Wq = np.linalg.inv(Syy_q)
        tot_q = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Syh_q.conj(), Wq, Syh_q, optimize=True))) / sh2_hdp)
        tq, pq = fit_smooth_delay_params(Syh_q, Wq, fq_hd[bm_hd], weights=1.0 / sh2_hdp, basis=None, tau_max_s=0.050)
        Pq_tau = project_NT_smooth_delay(Syh_q, Wq, fq_hd[bm_hd], tq, pq, None)
        tau_q = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_q - Pq_tau).conj(), Wq, Syh_q - Pq_tau, optimize=True))) / sh2_hdp)
        hd_subspace_truth[f"q{q_v}"] = {"tot_pct": round(tot_q * 100.0, 3), "NT_tau_pct": round(tau_q * 100.0, 3)}

    hd_pca_cal = {
        "full_array_truth_d199_pct": {"tot_pct": round(hd_pop_full_tot * 100.0, 3), "NT_tau_pct": round(hd_pop_full_tau * 100.0, 3)},
        "retained_subspace_truth_pct": hd_subspace_truth,
    }
    for L_hd in (24, 60):
        k_eff_hd = (L_hd // 2) * 2
        q_rule = min(12, max(2, (k_eff_hd - 6) // 3))
        folds_hd = make_folds(L_hd, 4)
        h0_nt, h0_tau, h0_p_nt, h0_p_tau, h1_tot, h1_tau = [], [], [], [], [], []
        for r_i in range(150):
            ye0, he0 = _gen_hd_vec(L_hd, False, 51000 + L_hd * 200 + r_i)
            Yt0, Ht0, fq0 = gpu_multitaper_fft(ye0, he0, fs, 1.5, 2)
            bm0 = (fq0 >= 2.0) & (fq0 <= 35.0)
            inf0 = gpu_pca_refitted_surrogates(Yt0[:, :, bm0, :], Ht0[:, :, bm0], fq0[bm0], folds_hd, q_pca=q_rule, n_perm=100, seed=61000 + r_i)
            h0_nt.append(inf0["cert"]["NT"])
            h0_tau.append(inf0["cert"]["NT_tau"])
            h0_p_nt.append(inf0["pvals_refitted"]["NT"])
            h0_p_tau.append(inf0["pvals_refitted"]["NT_tau"])

            ye1, he1 = _gen_hd_vec(L_hd, True, 71000 + L_hd * 200 + r_i)
            Yt1, Ht1, _ = gpu_multitaper_fft(ye1, he1, fs, 1.5, 2)
            inf1 = gpu_pca_refitted_surrogates(Yt1[:, :, bm0, :], Ht1[:, :, bm0], fq0[bm0], folds_hd, q_pca=q_rule, only_obs=True)
            h1_tot.append(inf1["total"])
            h1_tau.append(inf1["cert"]["NT_tau"])
        hd_pca_cal[f"L{L_hd}_Keff{k_eff_hd}_q{q_rule}"] = {
            "H0_null_NT": _stats_pct(h0_nt),
            "H0_null_NT_tau": _stats_pct(h0_tau),
            "H0_fpr_NT": _fpr_dict(h0_p_nt),
            "H0_fpr_NT_tau": _fpr_dict(h0_p_tau),
            "H1_est_tot": _stats_pct(h1_tot),
            "H1_est_NT_tau": _stats_pct(h1_tau),
        }
        print(f"  [calibration 4] L={L_hd}, q={q_rule} done ({time.time()-t0:.1f}s)")

    # 5. Dispersive nonlinear chain-phase and 18-ms affine delay (model-specificity simulations)
    L_disp, N_disp = 120, 800
    rg_d = np.random.default_rng(202699)
    t_g = (np.arange(N_disp) / fs)[None, :]
    s_d = (
        0.8 * np.cos(2 * np.pi * 5.5 * t_g + rg_d.uniform(0, 2 * np.pi, (L_disp, 1)))
        + 0.7 * np.cos(2 * np.pi * 12.0 * t_g + rg_d.uniform(0, 2 * np.pi, (L_disp, 1)))
        + 0.6 * np.cos(2 * np.pi * 23.0 * t_g + rg_d.uniform(0, 2 * np.pi, (L_disp, 1)))
        + 0.6 * rg_d.standard_normal((L_disp, N_disp))
    )
    yd = 0.45 * s_d[:, :, None] * a_dir[None, None, :] + rg_d.standard_normal((L_disp, N_disp, 10)) @ M_cov + 0.3 * rg_d.standard_normal((L_disp, N_disp, d))
    hd = s_d + 0.15 * rg_d.standard_normal((L_disp, N_disp))
    Yt_d, Ht_d, fq_d = gpu_multitaper_fft(yd, hd, fs, 2.5, 4)
    bm_d = (fq_d >= 2.0) & (fq_d <= 45.0)
    fb_d = fq_d[bm_d]
    Ht_disp = Ht_d[:, :, bm_d] * np.exp(-1j * (0.5 * np.pi) * np.sin(2.0 * np.pi * fb_d / 8.0))[None, None, :]
    cv_disp = cv_decompose(Yt_d[:, :, bm_d, :], Ht_disp, fb_d, band=(float(fb_d[0]), float(fb_d[-1])), basis=B4, include_loose_cones=True)
    _, eb_disp_ntl, _ = gpu_nt_loose_eb_only(Yt_d[:, :, bm_d, :], Ht_disp, fb_d, make_folds(L_disp, 4), n_perm=200, seed=8181)
    disp_summary = {
        "perturbation": "theta(f) = (pi/2) * sin(2 * pi * f / 8 Hz)",
        "R2_total_pct": round(cv_disp["total"] * 100.0, 3),
        "incomp_NT_pct": round(cv_disp["cert"]["NT"] * 100.0, 3),
        "incomp_NT_tau_pct": round(cv_disp["cert"]["NT_tau"] * 100.0, 3),
        "incomp_NT_loose_eb_pct": round(eb_disp_ntl * 100.0, 3),
        "share_NT_tau_pct": round((cv_disp["cert"]["NT_tau"] / cv_disp["total"]) * 100.0, 2),
        "share_NT_loose_eb_signed_pct": round((eb_disp_ntl / cv_disp["total"]) * 100.0, 2),
    }

    Ht_aff = Ht_d[:, :, bm_d] * np.exp(-1j * (2.0 * np.pi * fb_d * 0.018 + 0.5))[None, None, :]
    cv_aff = cv_decompose(Yt_d[:, :, bm_d, :], Ht_aff, fb_d, band=(float(fb_d[0]), float(fb_d[-1])), basis=B4, include_loose_cones=False)
    aff_summary = {
        "perturbation": "tau = 18 ms, phi_0 = 0.5 rad",
        "R2_total_pct": round(cv_aff["total"] * 100.0, 3),
        "incomp_NT_pct": round(cv_aff["cert"]["NT"] * 100.0, 3),
        "incomp_NT_tau_pct": round(cv_aff["cert"]["NT_tau"] * 100.0, 3),
        "share_NT_pct": round((cv_aff["cert"]["NT"] / cv_aff["total"]) * 100.0, 2),
        "share_NT_tau_signed_pct": round((cv_aff["cert"]["NT_tau"] / cv_aff["total"]) * 100.0, 2),
    }

    # 6. Pure Deterministic Template + Independent Trial Noise Verification
    shared_cd_vals, within_fold_vals, within_fold_p = [], [], []
    mu_t = np.exp(-((np.arange(N_hd) - 50) ** 2) / (2 * 6.0 ** 2)) * np.cos(2 * np.pi * 12.0 * np.arange(N_hd) / fs)
    for r_i in range(200):
        rg_t = np.random.default_rng(95000 + r_i)
        yt_ep = 3.0 * np.outer(mu_t, a_dir)[None, :, :] + rg_t.standard_normal((24, N_hd, 10)) @ M_cov + 0.3 * rg_t.standard_normal((24, N_hd, d))
        ht_ep = 2.5 * mu_t[None, :] + 0.8 * rg_t.standard_normal((24, N_hd))
        yt_raw = np.concatenate([yt_ep, -np.sum(yt_ep, axis=-1, keepdims=True)], axis=-1)
        r_shared = cv_template_subtracted_ied(yt_raw, ht_ep, fs, (2.0, 35.0), 1.5, 2, max_pca_rank=4, n_perm=2, seed=10 + r_i)
        shared_cd_vals.append(r_shared["R2_total_residual"])
        r_wf = cv_within_fold_template_subtracted_gpu(yt_raw, ht_ep, fs, (2.0, 35.0), 1.5, 2, max_pca_rank=4, n_perm=100, seed=20 + r_i)
        within_fold_vals.append(r_wf["R2_total_residual"])
        within_fold_p.append(r_wf["p_R2_total_residual"])
    print(f"  [calibration done] ({time.time()-t0:.1f}s)")

    fpr_prev = mc_prev["fpr_alpha_005"]
    k_nt = int(round(fpr_prev["NT"] * 200))
    k_tau = int(round(fpr_prev["NT_tau_refitted"] * 200))
    k_na = int(round(fpr_prev["NA"] * 200))

    return {
        "ideal_gaussian_theorem4_check": ideal_gaussian_verification,
        "synthetic_h0_covariance_spectrum": {
            "d": d,
            "min_eig": round(float(eigs_xi.min()), 4),
            "max_eig": round(float(eigs_xi.max()), 4),
            "kappa": round(float(eigs_xi.max() / eigs_xi.min()), 2),
        },
        "mc_200rep_h0_and_marzetti_comparison": {
            "coherent_conduction_H0": {
                "plug_in_MIM": mc_prev["plug_in_MIM_NT"],
                "marzetti_2013_d_over_2K_MIM": _stats_pct(marz_h0),
                "undebiased_wishart_inflation": mc_prev["undeBiased_wishart_inflation"],
                "raw_4fold_NT_loose": mc_prev["raw_4fold_NT_loose"],
                "eb_centered_NT_loose": mc_prev["eb_centered_NT_loose"],
                "split_refitted_NT_tau": mc_prev["split_refitted_NT_tau"],
                "split_NT": mc_prev["split_NT"],
                "split_NA": mc_prev["split_NA"],
                "fpr_alpha_005": {
                    "NT": {"k": k_nt, "n": 200, "rate": fpr_prev["NT"], "ci95": clopper_pearson_ci(k_nt, 200)},
                    "NT_tau_refitted": {"k": k_tau, "n": 200, "rate": fpr_prev["NT_tau_refitted"], "ci95": clopper_pearson_ci(k_tau, 200)},
                    "NT_loose_eb": _fpr_dict(p_ntl),
                    "NA": {"k": k_na, "n": 200, "rate": fpr_prev["NA"], "ci95": clopper_pearson_ci(k_na, 200)},
                },
            },
            "independent_sources_Syh_zero": {
                "plug_in_MIM": _stats_pct(plug_ind),
                "marzetti_2013_d_over_2K_MIM": _stats_pct(marz_ind),
                "split_NT": _stats_pct(split_ind),
            },
        },
        "nonzero_alternative_H1_calibration": h1_results,
        "short_window_hdeeg_pca_calibration": hd_pca_cal,
        "affine_and_dispersive_phase": {
            "affine_18ms": aff_summary,
            "dispersive_sinusoidal": disp_summary,
        },
        "template_subtraction_null_verification_L24": {
            "shared_CD_template_bias": _stats_pct(shared_cd_vals),
            "within_fold_template_bias": _stats_pct(within_fold_vals),
            "within_fold_fpr_alpha_005": _fpr_dict(within_fold_p),
        },
    }


# ---------------------------------------------------------------------------
# Module B: composite spatial-boundary calibration
# ---------------------------------------------------------------------------

def run_v2_b_spatial_boundary_h3() -> dict:
    t0 = time.time()
    print("[boundary] Running GPU composite boundary calibration for Delta_{A,eta}...")
    npz = np.load(ROOT / "results" / "forward_subspaces" / "montage_subspaces_50hcp.npz")
    sub_meta = json.loads((ROOT / "results" / "forward_subspaces" / "subspace_summary.json").read_text(encoding="utf-8"))
    subspace_by_key = {
        row["montage_key"]: np.asarray(npz[f"{row['tag']}_bilateral__basis_r_star"], dtype=np.float64)
        for row in sub_meta["subspaces"]
        if row["hemisphere"] == "bilateral"
    }
    B4 = subspace_by_key[sub_meta["subject_montage_key"]["sub-01"]]
    d = B4.shape[0]
    P_perp = np.eye(d) - B4 @ B4.T
    u_svd, _, _ = np.linalg.svd(P_perp)
    Q_perp = u_svd[:, : d - 4]

    rng0 = np.random.default_rng(202655)
    Q_rand, _ = np.linalg.qr(rng0.standard_normal((d, d)))
    eigs_emp = np.geomspace(20.0, 0.10, d)
    Sigma_emp = Q_rand @ np.diag(eigs_emp) @ Q_rand.T
    L_chol = np.linalg.cholesky(Sigma_emp)
    _, ev_w = np.linalg.eigh(Q_perp.T @ Sigma_emp @ Q_perp)
    v_worst = Q_perp @ ev_w[:, -1]
    v_worst /= np.linalg.norm(v_worst)
    a_par = B4 @ np.array([0.65, -0.50, 0.45, 0.35])
    a_par /= np.linalg.norm(a_par)

    eta2 = 0.065
    fs = 200.0
    L_sim, N_sim = 144, 400
    t_sim = (np.arange(N_sim) / fs)[None, :]
    folds_sim = make_folds(L_sim, 4)
    n_mc_sim = 200

    configs = [
        ("strict_interior_eta0", 0.0, "worst"),
        ("near_boundary_0p045_worst", 0.045, "worst"),
        ("exact_boundary_0p065_random", 0.065, "random"),
        ("exact_boundary_0p065_worst", 0.065, "worst"),
        ("outside_cortical_0p42", 0.420, "random"),
    ]
    sim_cal = {}
    for cfg_name, eta2_true, dir_mode in configs:
        obs_l, p_bnd_l, p_int_l = [], [], []
        eta_t = float(np.sqrt(eta2_true))
        for r_i in range(n_mc_sim):
            rg = np.random.default_rng(70000 + r_i + int(eta2_true * 10000))
            if dir_mode == "worst":
                u_p = v_worst
            else:
                z = rg.standard_normal(d - 4)
                u_p = Q_perp @ (z / np.linalg.norm(z))
            a_comb = (a_par + eta_t * u_p) / np.sqrt(1.0 + eta2_true)
            s = np.cos(2 * np.pi * 7.0 * t_sim + rg.uniform(0, 2 * np.pi, (L_sim, 1))) + 0.8 * rg.standard_normal((L_sim, N_sim))
            xi = rg.standard_normal((L_sim, N_sim, d)) @ L_chol.T
            ye = 1.05 * s[:, :, None] * a_comb[None, None, :] + xi
            he = s + 0.2 * rg.standard_normal((L_sim, N_sim))
            Yt, Ht, fq = gpu_multitaper_fft(ye, he, fs, 2.5, 4)
            bm = (fq >= 2.0) & (fq <= 45.0)
            rb = eval_delta_a_eta_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], folds_sim, B4, eta2=eta2, n_perm=150, seed=1000 + r_i, mode="boundary_lf", fast_fp32_lmax=True)
            ri = eval_delta_a_eta_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], folds_sim, B4, eta2=eta2, n_perm=150, seed=1000 + r_i, mode="interior_na", fast_fp32_lmax=True)
            obs_l.append(rb["obs_delta"])
            p_bnd_l.append(rb["pval"])
            p_int_l.append(ri["pval"])

        kb = int(np.sum(np.array(p_bnd_l) <= 0.05))
        ki = int(np.sum(np.array(p_int_l) <= 0.05))
        sim_cal[cfg_name] = {
            "eta2_true": eta2_true,
            "direction": dir_mode,
            "mean_obs_delta_pct": round(float(np.mean(obs_l) * 100.0), 3),
            "sd_obs_delta_pct": round(float(np.std(obs_l, ddof=1) * 100.0), 3),
            "fpr_or_power_boundary_lf": {"k": kb, "n": n_mc_sim, "rate": round(kb / n_mc_sim, 4), "ci95": clopper_pearson_ci(kb, n_mc_sim)},
            "fpr_or_power_interior_na": {"k": ki, "n": n_mc_sim, "rate": round(ki / n_mc_sim, 4), "ci95": clopper_pearson_ci(ki, n_mc_sim)},
        }
        print(f"  [boundary sim] {cfg_name} ({time.time()-t0:.1f}s): mean_delta={sim_cal[cfg_name]['mean_obs_delta_pct']:+.3f}%, FPR_bnd={kb/n_mc_sim:.3f}, FPR_int={ki/n_mc_sim:.3f}")

    # Full complex128 evaluation on all 14 ds004752 patients + 9 unseen-head hybrid BEM controls
    cfg = json.loads((ROOT / "configs" / "confirm_frozen.json").read_text(encoding="utf-8"))
    r2_prev = json.loads((ROOT / "results" / "calibration" / "r2_wm_reconciled.json").read_text(encoding="utf-8"))
    prev_by_sub = {p["subject"]: p for p in r2_prev["patients"]}
    sessions = list_ds004752_sessions()
    by_sub: dict[str, list[dict]] = {}
    for s in sessions:
        by_sub.setdefault(s["subject"], []).append(s)

    fs_t = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    pat_h3_rows = []
    surr_by_sub = {}

    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        if sub not in prev_by_sub:
            continue
        with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
            loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
        pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == "Hipp"} for ld in loaded]
        shared_bp = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets)))
        common_canon = list(loaded[0]["eeg_canonical"])
        for ld in loaded[1:]:
            common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
        m_key = "__".join(common_canon)
        B_r = subspace_by_key[m_key]
        eta2_sub = 0.065 if B_r.shape[1] >= 3 else 0.30
        bp_ordered = sorted(shared_bp, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))[:4]

        pair_obs, pair_surr = [], []
        for bp_i, bp_name in enumerate(bp_ordered):
            fb_y, fb_h = [[], [], [], []], [[], [], [], []]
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

            ses_blocks = []
            cur = 0
            for kf in range(4):
                for arr_s in fb_y[kf]:
                    ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
                    cur += arr_s.shape[0]
            y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
            h_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_h], axis=0)
            yr, _ = apply_avg_ref(y_cat)
            Yt, Ht, fq = gpu_multitaper_fft(yr, h_cat, fs_t, 2.5, 4)
            bm = (fq >= 2.0) & (fq <= 45.0)
            res_b = eval_delta_a_eta_surrogates_gpu(
                Yt[:, :, bm, :], Ht[:, :, bm], make_folds(yr.shape[0], 4),
                B_r, eta2=eta2_sub, session_blocks=ses_blocks, n_perm=400, seed=20261118 + p_idx * 10 + bp_i, mode="boundary_lf", fast_fp32_lmax=False,
            )
            pair_obs.append(res_b["obs_delta"])
            pair_surr.append(res_b["surr_draws"])

        pat_obs = float(np.mean(pair_obs))
        pat_s = np.mean(np.stack(pair_surr, axis=0), axis=0)
        pat_p_bnd = float((1 + np.sum(pat_s >= pat_obs)) / (1 + 400))
        surr_by_sub[sub] = pat_s
        pat_h3_rows.append({
            "subject": sub,
            "split": prev_by_sub[sub]["split"],
            "full_montage": prev_by_sub[sub]["full_montage"],
            "n_eeg_channels": prev_by_sub[sub]["n_eeg_channels"],
            "r_star": int(B_r.shape[1]),
            "eta2": eta2_sub,
            "obs_delta_pct": round(pat_obs * 100.0, 4),
            "surr_boundary_mean_pct": round(float(np.mean(pat_s) * 100.0), 4),
            "surr_boundary_q95_pct": round(float(np.quantile(pat_s, 0.95) * 100.0), 4),
            "p_boundary_lf": pat_p_bnd,
            "p_old_interior_na": prev_by_sub[sub]["patient_pvals"]["delta_A_eta"],
        })
        print(f"  [H3 Boundary] {sub}: obs={pat_obs*100:+.3f}%, surr_mean={np.mean(pat_s)*100:+.3f}%, p_bnd={pat_p_bnd:.4f}")

    def _grp_h3(rows_sub, seed_g):
        vals = np.array([r["obs_delta_pct"] / 100.0 for r in rows_sub])
        nulls = [surr_by_sub[r["subject"]] for r in rows_sub]
        g = group_null_resampling(vals, nulls, n_mc=100000, seed=seed_g)
        g["n_indiv_sig_p005_boundary"] = int(sum(1 for r in rows_sub if r["p_boundary_lf"] <= 0.05))
        return g

    conf_full = [r for r in pat_h3_rows if r["split"] == "Evaluation" and r["full_montage"]]
    pool_full = [r for r in pat_h3_rows if r["full_montage"]]
    pool_all = pat_h3_rows

    grp_conf_full = _grp_h3(conf_full, 305)
    grp_pool_full = _grp_h3(pool_full, 505)
    grp_pool_all = _grp_h3(pool_all, 405)

    p_h1 = r2_prev["cohort_subsets"]["evaluation_N9"]["R2_total"]["p_group_null_resampling"]
    p_h2 = r2_prev["cohort_subsets"]["evaluation_N9"]["incomp_NT_tau"]["p_group_null_resampling"]
    p_h3_bnd = grp_conf_full["p_group_null_resampling"]
    holm_updated = holm_bonferroni({
        "H1_R2_total": p_h1,
        "H2_incomp_NT_tau": p_h2,
        "H3_delta_A_eta_boundary_lf": p_h3_bnd,
    })
    print(f"  [boundary done] ({time.time()-t0:.1f}s) Evaluation Full H3 p_bnd={p_h3_bnd:.5f}, Holm={holm_updated}")

    return {
        "monte_carlo_boundary_calibration_L144_kappa200": sim_cal,
        "ds004752_patients_boundary_lf": pat_h3_rows,
        "group_evaluation_full_N6": grp_conf_full,
        "group_pooled_full_N9": grp_pool_full,
        "group_pooled_all_N14": grp_pool_all,
        "evaluation_holm_adjusted_p_updated": holm_updated,
    }


# ---------------------------------------------------------------------------
# Module C: CCEP and IED controls
# ---------------------------------------------------------------------------

def is_hipp_mni_box(xyz: tuple[float, float, float]) -> bool:
    x, y, z = xyz
    return (16.0 <= abs(x) <= 35.0) and (-42.0 <= y <= -7.0) and (-28.0 <= z <= -5.0)


def run_v2_c_ccep_and_ied() -> dict:
    t0 = time.time()
    print("[ccep-ied] Running GPU unified-PCA CCEP 35-patient analysis + within-fold template-subtracted IEDs...")
    root = (data_paths.CCEPCOREG / "derivatives/epochs")
    sub_dirs = sorted(root.glob("sub-*"))
    all_rows, hipp_rows, excluded = [], [], []
    all_post_tau_nulls, hipp_post_tau_nulls = [], []

    for idx_s, sd in enumerate(sub_dirs):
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
            excluded.append({"subject": sd.name, "n_valid_runs": len(valid_runs), "reason": "Fewer than 3 valid stimulation runs"})
            continue

        yp_275, hp_275, yc_275, hc_275, yc_400, hc_400 = [], [], [], [], [], []
        for ef, inf_i, ech, ich, meta_j in valid_runs:
            fs = float(ech["sampling_frequency"].iloc[0])
            n0 = int(round(-float(meta_j.get("BaselinePeriod", [-0.3, 0.0])[0]) * fs))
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
            for (s_a, s_b, y_l, h_l) in [(p_st, p_ed, yp_275, hp_275), (c_st, c_ed275, yc_275, hc_275), (c_st, c_ed400, yc_400, hc_400)]:
                yf, hf = harmonize_epoch_pair(y4[:, s_a:s_b, :], h4[:, s_a:s_b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
                yf /= np.sqrt(np.mean(yf ** 2)) + 1e-15
                hf /= np.sqrt(np.mean(hf ** 2)) + 1e-15
                y_l.append(yf)
                h_l.append(hf)

        if len(yc_275) >= 3:
            R_r = len(yc_275)
            L_tot = R_r * 4
            k_eff_cd = (L_tot // 2) * 2
            q_uni = min(12, max(2, (k_eff_cd - 6) // 3))

            def _ev(yl, hl, wf_dem=False):
                ye = np.stack(yl, axis=0).reshape(L_tot, yl[0].shape[1], yl[0].shape[2])
                he = np.stack(hl, axis=0).reshape(L_tot, hl[0].shape[1])
                yr, _ = apply_avg_ref(ye)
                Yt, Ht, fq = gpu_multitaper_fft(yr, he, 200.0, 1.5, 2)
                if wf_dem:
                    for f_ix in make_folds(L_tot, 4, mode="interleaved"):
                        bs = np.sqrt(float(len(f_ix)) / max(float(len(f_ix) - 1), 1.0))
                        Yt[f_ix] = bs * (Yt[f_ix] - np.mean(Yt[f_ix], axis=0, keepdims=True))
                        Ht[f_ix] = bs * (Ht[f_ix] - np.mean(Ht[f_ix], axis=0, keepdims=True))
                return cv_decompose(Yt, Ht, fq, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=q_uni, include_loose_cones=False), Yt, Ht, fq

            r_pre, _, _, _ = _ev(yp_275, hp_275, False)
            r_post, Yt_po, Ht_po, fq_po = _ev(yc_275, hc_275, False)
            r_post400, _, _, _ = _ev(yc_400, hc_400, False)
            r_post_wf, _, _, _ = _ev(yc_275, hc_275, True)
            bm_c = (fq_po >= 3.5) & (fq_po <= 40.0)
            inf_po = gpu_pca_refitted_surrogates(
                Yt_po[:, :, bm_c, :], Ht_po[:, :, bm_c], fq_po[bm_c],
                make_folds(L_tot, 4, mode="interleaved"), q_pca=q_uni, n_perm=200, seed=5500 + idx_s,
            )
            all_post_tau_nulls.append(inf_po["surrogate_draws"]["NT_tau"])
            all_rows.append({
                "subject": sd.name,
                "n_runs": R_r,
                "n_subaverages": L_tot,
                "n_eeg_good": len(common_eeg),
                "q_pca_CD": q_uni,
                "K_eff_CD": k_eff_cd,
                "wishart_factor": round(float(k_eff_cd - q_uni) / float(k_eff_cd), 4),
                "pre_275ms_R2_total": r_pre["total"],
                "pre_275ms_NT_tau": r_pre["cert"]["NT_tau"],
                "post_275ms_R2_total": r_post["total"],
                "post_275ms_NT_tau": r_post["cert"]["NT_tau"],
                "post_275ms_p_NT_tau": inf_po["pvals_refitted"]["NT_tau"],
                "post_400ms_NT_tau": r_post400["cert"]["NT_tau"],
                "post_275ms_within_fold_demeaned_R2_total": r_post_wf["total"],
                "post_275ms_within_fold_demeaned_NT_tau": r_post_wf["cert"]["NT_tau"],
            })

        hipp_names = [nm for nm, xyz in coords_mni.items() if is_hipp_mni_box(xyz)]
        if hipp_names:
            target_h = None
            hp_runs = []
            for ef, inf_i, ech, ich, meta_j in valid_runs:
                gi_names = ich.loc[ich["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
                avail_h = [c for c in gi_names if c in hipp_names]
                desc = str(meta_j.get("Description", ""))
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
                    Lh = Rh * 4
                    kh_cd = (Lh // 2) * 2
                    qh = min(12, max(2, (kh_cd - 6) // 3))
                    yr_p, _ = apply_avg_ref(np.stack(y_pr, axis=0).reshape(Lh, y_pr[0].shape[1], y_pr[0].shape[2]))
                    yr_c, _ = apply_avg_ref(np.stack(y_po, axis=0).reshape(Lh, y_po[0].shape[1], y_po[0].shape[2]))
                    Yp, Hp, fqp = gpu_multitaper_fft(yr_p, np.stack(h_pr, axis=0).reshape(Lh, -1), 200.0, 1.5, 2)
                    Yc, Hc, fqc = gpu_multitaper_fft(yr_c, np.stack(h_po, axis=0).reshape(Lh, -1), 200.0, 1.5, 2)
                    rp = cv_decompose(Yp, Hp, fqp, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=qh, include_loose_cones=False)
                    rc = cv_decompose(Yc, Hc, fqc, band=(3.5, 40.0), fold_mode="interleaved", max_pca_rank=qh, include_loose_cones=False)
                    bm_h = (fqc >= 3.5) & (fqc <= 40.0)
                    inf_hc = gpu_pca_refitted_surrogates(
                        Yc[:, :, bm_h, :], Hc[:, :, bm_h], fqc[bm_h],
                        make_folds(Lh, 4, mode="interleaved"), q_pca=qh, n_perm=200, seed=6500 + idx_s,
                    )
                    hipp_post_tau_nulls.append(inf_hc["surrogate_draws"]["NT_tau"])
                    hipp_rows.append({
                        "subject": sd.name,
                        "hipp_contact": target_h,
                        "mni_mm": [round(float(v), 1) for v in coords_mni[target_h]],
                        "n_runs": Rh,
                        "n_eeg_good": len(common_eeg),
                        "q_pca_CD": qh,
                        "K_eff_CD": kh_cd,
                        "pre_275ms_R2_total": rp["total"],
                        "pre_275ms_NT_tau": rp["cert"]["NT_tau"],
                        "post_275ms_R2_total": rc["total"],
                        "post_275ms_NT_tau": rc["cert"]["NT_tau"],
                        "post_275ms_p_NT_tau": inf_hc["pvals_refitted"]["NT_tau"],
                    })
    print(f"  [ccep-ied 1] CCEP 35-subject + 25-hippocampal done ({time.time()-t0:.1f}s)")

    nets = load_koessler_networks()
    k_rows = []
    by_pat_k: dict[str, list] = {}
    r4_prev = json.loads((ROOT / "results" / "calibration" / "r4_ied_and_units.json").read_text(encoding="utf-8"))
    prev_k_key = "koessler_mesial_ied_9nets_7pats" if "koessler_mesial_ied_9nets_7pats" in r4_prev else "koessler_mesial_spikes"
    prev_k = {r["network_id"]: r for r in r4_prev[prev_k_key]["networks"]}

    for idx_k, net in enumerate(nets):
        eeg_ep, hipp_ep, fs = net["eeg_epochs"], net["hipp_epochs"], net["fs"]
        h_ev = np.mean(hipp_ep, axis=0)
        best_j = int(np.argmax(np.sum((h_ev - h_ev.mean(axis=0, keepdims=True)) ** 2, axis=0)))
        yf, hf = harmonize_epoch_pair(eeg_ep, hipp_ep[:, :, best_j], fs, fs, 200.0, 1.5, 40.0)
        L_k, d_k = yf.shape[0], yf.shape[2] - 1
        k_eff_k = (L_k // 2) * 2
        q_k = None if k_eff_k >= 3 * d_k + 6 else min(14, max(2, (k_eff_k - 6) // 3))
        wf_res = cv_within_fold_template_subtracted_gpu(yf, hf, 200.0, (2.0, 40.0), 1.5, 2, max_pca_rank=q_k, n_perm=400, seed=7100 + idx_k)
        pk_row = prev_k[net["network_id"]]
        row_out = {
            "network_id": net["network_id"],
            "patient_id": net["patient_id"],
            "hipp_bipolar_contact": pk_row["hipp_bipolar_contact"],
            "n_eeg_channels": pk_row["n_eeg_channels"],
            "d_retained": d_k if q_k is None else q_k,
            "n_trials": L_k,
            "K_eff_CD": k_eff_k,
            "R2_total": pk_row["R2_total"],
            "incomp_NT": pk_row["incomp_NT"],
            "incomp_NT_tau": pk_row["incomp_NT_tau"],
            "incomp_share_NT_tau": pk_row["incomp_share_NT_tau"],
            "p_NT_tau": pk_row["pvals_refitted"]["NT_tau"],
            "within_fold_residual_R2_total": wf_res["R2_total_residual"],
            "within_fold_residual_NT_tau": wf_res["incomp_NT_tau_residual"],
            "within_fold_residual_p_total": wf_res["p_R2_total_residual"],
            "_null_res": wf_res["_null_tot_res"],
        }
        k_rows.append(row_out)
        by_pat_k.setdefault(net["patient_id"], []).append(row_out)

    k_pat_agg = []
    for pid, rl in sorted(by_pat_k.items()):
        tot_p = float(np.mean([r["R2_total"] for r in rl]))
        tau_p = float(np.mean([r["incomp_NT_tau"] for r in rl]))
        k_pat_agg.append({
            "patient_id": pid,
            "n_networks": len(rl),
            "R2_total": tot_p,
            "incomp_NT_tau": tau_p,
            "share_NT_tau": float(tau_p / max(tot_p, 1e-12)),
            "within_fold_residual_R2_total": float(np.mean([r["within_fold_residual_R2_total"] for r in rl])),
            "within_fold_residual_NT_tau": float(np.mean([r["within_fold_residual_NT_tau"] for r in rl])),
        })
    k_null_res_pat = [np.mean(np.stack([r["_null_res"] for r in rl], axis=0), axis=0) for _, rl in sorted(by_pat_k.items())]
    for r in k_rows:
        r.pop("_null_res", None)
    k_grp_res = group_null_resampling(np.array([p["within_fold_residual_R2_total"] for p in k_pat_agg]), k_null_res_pat, n_mc=100000, seed=811)
    k_grp_res["n_networks_sig_p005"] = int(sum(1 for r in k_rows if r["within_fold_residual_p_total"] <= 0.05))

    z_root = (data_paths.COREG_SPIKES / "derivatives/epochs")
    prev_z_key = "zauli_256ch_ied_8pats" if "zauli_256ch_ied_8pats" in r4_prev else "zauli_256ch_focal_ieds"
    prev_z = {r["subject"]: r for r in r4_prev[prev_z_key]["patients"]}
    z_rows, z_null_res = [], []
    for idx_z, rf in enumerate(sorted(z_root.glob("sub-*/eeg/*_epochs.npy"))):
        d_z = load_coreg_spikes_run(rf)
        if d_z is None:
            continue
        sub = d_z["subject"]
        eeg, h, fs = d_z["eeg"], d_z["h"], d_z["fs"]
        pk = int(np.argmax(np.mean(np.abs(h), axis=0)))
        hw = int(round(0.250 * fs))
        s0 = max(0, min(h.shape[1] - 2 * hw, pk - hw))
        yf, hf = harmonize_epoch_pair(eeg[:, s0 : s0 + 2 * hw, :], h[:, s0 : s0 + 2 * hw], fs, fs, 200.0, 1.5, 35.0)
        L_z = yf.shape[0]
        k_eff_z = (L_z // 2) * 2
        q_z = min(14, max(2, (k_eff_z - 6) // 3))
        wf_z = cv_within_fold_template_subtracted_gpu(yf, hf, 200.0, (2.0, 35.0), 1.5, 2, max_pca_rank=q_z, n_perm=400, seed=9100 + idx_z)
        z_null_res.append(wf_z.pop("_null_tot_res"))
        pz = prev_z[sub]
        sh_val = pz.get("incomp_share_NT_tau", float(pz["incomp_NT_tau"] / max(pz["R2_total"], 1e-6)))
        z_rows.append({
            "subject": sub,
            "seeg_contact": pz["seeg_contact"],
            "is_coord_hippocampal": pz["is_hippocampal"],
            "region_label": "Coord.-defined ant. Hipp" if pz["is_hippocampal"] else pz["anatomical_region"],
            "mni_mm": pz["mni_mm"],
            "n_eeg_good": pz["n_eeg_good"],
            "q_pca_CD": q_z,
            "n_ied_epochs": L_z,
            "K_eff_CD": k_eff_z,
            "R2_total": pz["R2_total"],
            "incomp_NT_tau": pz["incomp_NT_tau"],
            "incomp_share_NT_tau": sh_val,
            "p_NT_tau": pz["pvals_refitted"]["NT_tau"],
            "within_fold_residual_R2_total": wf_z["R2_total_residual"],
            "within_fold_residual_NT_tau": wf_z["incomp_NT_tau_residual"],
            "within_fold_residual_p_total": wf_z["p_R2_total_residual"],
        })

    z_grp_res = group_null_resampling(np.array([r["within_fold_residual_R2_total"] for r in z_rows]), z_null_res, n_mc=100000, seed=911)
    z_grp_res["n_indiv_sig_p005"] = int(sum(1 for r in z_rows if r["within_fold_residual_p_total"] <= 0.05))
    print(f"  [ccep-ied done] ({time.time()-t0:.1f}s)")

    def _ccep_sum(rows, key):
        v = np.array([r[key] for r in rows], dtype=np.float64)
        lo, hi = bootstrap_ci(v, stat_fn=np.mean, n_boot=10000, seed=77)
        return {
            "n": len(v),
            "mean": float(np.mean(v)),
            "ci95": [float(lo), float(hi)],
            "median": float(np.median(v)),
            "n_positive": int(np.sum(v > 0)),
            "p_sign_flip": float(sign_flip_test(v, "greater")["p_value"]),
        }

    del_all = np.array([r["post_275ms_NT_tau"] - r["pre_275ms_NT_tau"] for r in all_rows])
    del_hipp = np.array([r["post_275ms_NT_tau"] - r["pre_275ms_NT_tau"] for r in hipp_rows])
    ccep_all_post_grp = group_null_resampling(np.array([r["post_275ms_NT_tau"] for r in all_rows]), all_post_tau_nulls, n_mc=100000, seed=78)
    ccep_hipp_post_grp = group_null_resampling(np.array([r["post_275ms_NT_tau"] for r in hipp_rows]), hipp_post_tau_nulls, n_mc=100000, seed=79)

    return {
        "ccep_unified_pca": {
            "pca_rule": "q = min(12, max(2, floor((K_eff - 6) / 3)))",
            "excluded_subjects": excluded,
            "all_seeg_N35": {
                "pre_275ms_NT_tau": _ccep_sum(all_rows, "pre_275ms_NT_tau"),
                "post_275ms_R2_total": _ccep_sum(all_rows, "post_275ms_R2_total"),
                "post_275ms_NT_tau": ccep_all_post_grp,
                "post_400ms_NT_tau": _ccep_sum(all_rows, "post_400ms_NT_tau"),
                "post_275ms_within_fold_demeaned_R2_total": _ccep_sum(all_rows, "post_275ms_within_fold_demeaned_R2_total"),
                "post_275ms_within_fold_demeaned_NT_tau": _ccep_sum(all_rows, "post_275ms_within_fold_demeaned_NT_tau"),
                "post_minus_pre_NT_tau": {
                    "mean": float(np.mean(del_all)),
                    "ci95": [float(x) for x in bootstrap_ci(del_all, stat_fn=np.mean, n_boot=10000, seed=80)],
                    "n_positive": int(np.sum(del_all > 0)),
                    "p_sign_flip": float(sign_flip_test(del_all, "greater")["p_value"]),
                },
                "n_indiv_sig_post_NT_tau": int(sum(1 for r in all_rows if r["post_275ms_p_NT_tau"] <= 0.05)),
                "subjects": all_rows,
            },
            "coord_hipp_seeg_N25": {
                "pre_275ms_NT_tau": _ccep_sum(hipp_rows, "pre_275ms_NT_tau"),
                "post_275ms_R2_total": _ccep_sum(hipp_rows, "post_275ms_R2_total"),
                "post_275ms_NT_tau": ccep_hipp_post_grp,
                "post_minus_pre_NT_tau": {
                    "mean": float(np.mean(del_hipp)),
                    "ci95": [float(x) for x in bootstrap_ci(del_hipp, stat_fn=np.mean, n_boot=10000, seed=81)],
                    "n_positive": int(np.sum(del_hipp > 0)),
                    "p_sign_flip": float(sign_flip_test(del_hipp, "greater")["p_value"]),
                },
                "n_indiv_sig_post_NT_tau": int(sum(1 for r in hipp_rows if r["post_275ms_p_NT_tau"] <= 0.05)),
                "subjects": hipp_rows,
            },
        },
        "koessler_within_fold_reconciled": {
            "patient_aggregates_N7": k_pat_agg,
            "networks_N9": k_rows,
            "group_within_fold_residual_R2_total": k_grp_res,
            "mean_within_fold_residual_NT_tau": float(np.mean([p["within_fold_residual_NT_tau"] for p in k_pat_agg])),
        },
        "zauli_within_fold_reconciled": {
            "patients_N8": z_rows,
            "group_within_fold_residual_R2_total": z_grp_res,
            "coord_hipp_N4_means": {
                "R2_total": float(np.mean([r["R2_total"] for r in z_rows if r["is_coord_hippocampal"]])),
                "incomp_NT_tau": float(np.mean([r["incomp_NT_tau"] for r in z_rows if r["is_coord_hippocampal"]])),
                "within_fold_residual_R2_total": float(np.mean([r["within_fold_residual_R2_total"] for r in z_rows if r["is_coord_hippocampal"]])),
                "within_fold_residual_NT_tau": float(np.mean([r["within_fold_residual_NT_tau"] for r in z_rows if r["is_coord_hippocampal"]])),
            },
            "neocortical_N4_means": {
                "R2_total": float(np.mean([r["R2_total"] for r in z_rows if not r["is_coord_hippocampal"]])),
                "incomp_NT_tau": float(np.mean([r["incomp_NT_tau"] for r in z_rows if not r["is_coord_hippocampal"]])),
                "within_fold_residual_R2_total": float(np.mean([r["within_fold_residual_R2_total"] for r in z_rows if not r["is_coord_hippocampal"]])),
                "within_fold_residual_NT_tau": float(np.mean([r["within_fold_residual_NT_tau"] for r in z_rows if not r["is_coord_hippocampal"]])),
            },
        },
    }


def main() -> int:
    out_dir = ROOT / "results" / "gpu_controls"
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f_a = out_dir / "estimator_and_pca_calibration.json"
    if f_a.exists():
        print(f"[Skip] {f_a} exists.")
    else:
        res_a = run_v2_a_estimator_calibration()
        assert_output_path_safe(f_a)
        f_a.write_text(json.dumps(res_a, indent=2), encoding="utf-8")

    f_b = out_dir / "spatial_boundary_h3.json"
    if f_b.exists():
        print(f"[Skip] {f_b} exists.")
    else:
        res_b = run_v2_b_spatial_boundary_h3()
        assert_output_path_safe(f_b)
        f_b.write_text(json.dumps(res_b, indent=2), encoding="utf-8")

    f_c = out_dir / "ccep_and_ied_controls.json"
    if f_c.exists():
        print(f"[Skip] {f_c} exists.")
    else:
        res_c = run_v2_c_ccep_and_ied()
        assert_output_path_safe(f_c)
        f_c.write_text(json.dumps(res_c, indent=2), encoding="utf-8")

    print("[done] Saved all JSON summaries in results/gpu_controls/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
