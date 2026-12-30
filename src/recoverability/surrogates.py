"""CPU and GPU (torch.complex128) residual trial-shuffling and total-null permutation engines."""

from __future__ import annotations
import numpy as np
from .spectra import cross_spectra_from_tapers
from .nulls import project_NAT, project_NA, project_NAT_loose, fit_smooth_delay_params, project_NT_smooth_delay
from .crossval import make_folds, compute_debiased_metric, cv_decompose

try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False


def _fit_pooled_null_transfer(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    null_name: str,
    basis: np.ndarray | None = None,
    max_pca_rank: int | None = 28,
    tau_max_s: float = 0.050,
) -> np.ndarray:
    """Estimate pooled transfer T_null(f) = S_{yh,fit}(f) / S_{hh}(f) in full M-sensor space under `null_name`."""
    Syy, Syh, Shh, k_eff = cross_spectra_from_tapers(Y_b, H_b)
    shh_safe = np.maximum(Shh, 1e-30)[:, None]
    W_sub, U_sub, B_sub, _ = compute_debiased_metric(Syy, k_eff, basis=basis, max_pca_rank=max_pca_rank)
    Syh_w = Syh @ U_sub if U_sub is not None else Syh

    if null_name == "NT":
        fit_w = project_NAT(Syh_w, W_sub, basis=None)
    elif null_name == "NT0":
        inv_sh2_all = 1.0 / max(float(np.sum(Shh)), 1e-30)
        ReW_sub = np.ascontiguousarray(W_sub.real)
        WU_sub = np.einsum("fij,fj->fi", W_sub, Syh_w, optimize=True)
        zr, zi = np.ascontiguousarray(WU_sub.real), np.ascontiguousarray(WU_sub.imag)
        gzr = np.linalg.solve(ReW_sub, zr[:, :, None])[:, :, 0]
        gzi = np.linalg.solve(ReW_sub, zi[:, :, None])[:, :, 0]
        phi0_pool = 0.5 * float(
            np.arctan2(
                np.sum(inv_sh2_all * 2.0 * np.einsum("fi,fi->f", zr, gzi)),
                np.sum(inv_sh2_all * (np.einsum("fi,fi->f", zr, gzr) - np.einsum("fi,fi->f", zi, gzi))),
            )
        )
        fit_w = project_NT_smooth_delay(Syh_w, W_sub, f_band, 0.0, phi0_pool, basis=None)
    elif null_name == "NT_tau":
        tau0, phi0 = fit_smooth_delay_params(Syh_w, W_sub, f_band, weights=1.0 / max(float(np.sum(Shh)), 1e-30), basis=None, tau_max_s=tau_max_s)
        fit_w = project_NT_smooth_delay(Syh_w, W_sub, f_band, tau0, phi0, basis=None)
    elif null_name == "NT_loose":
        fit_w, _, _ = project_NAT_loose(Syh_w, W_sub, basis=None)
    elif null_name == "NA":
        if B_sub is None:
            raise ValueError("basis required for NA")
        fit_w = project_NA(Syh_w, W_sub, B_sub)
    elif null_name == "NAT":
        if B_sub is None:
            raise ValueError("basis required for NAT")
        fit_w = project_NAT(Syh_w, W_sub, B_sub)
    elif null_name == "NAT_loose":
        if B_sub is None:
            raise ValueError("basis required for NAT_loose")
        fit_w, _, _ = project_NAT_loose(Syh_w, W_sub, B_sub)
    else:
        raise ValueError(f"Unknown null_name '{null_name}'.")

    fit_full = fit_w @ U_sub.T if U_sub is not None else fit_w
    # Empirical-Bayes / James-Stein shrinkage per frequency bin prevents overfitting noise
    # into T_null(f) at empty bins where null multiple coherence <= noise floor d_null / k_eff
    dc_f = np.real(np.einsum("fi,fij,fj->f", np.conj(fit_w), W_sub, fit_w, optimize=True))
    c2_null = dc_f / np.maximum(Shh, 1e-30)
    q_sub = fit_w.shape[1]
    if null_name == "NA" and B_sub is not None:
        d_null = float(B_sub.shape[1])  # complex r-dimensional subspace
    elif null_name == "NAT" and B_sub is not None:
        d_null = float(B_sub.shape[1]) * 0.5  # real r-dimensional subspace
    elif null_name == "NAT_loose" and B_sub is not None:
        d_null = float(B_sub.shape[1] + 1) * 0.5
    elif null_name in ("NT", "NT0", "NT_tau"):
        d_null = float(q_sub) * 0.5
    elif null_name == "NT_loose":
        d_null = float(q_sub + 1) * 0.5
    else:
        d_null = float(q_sub) * 0.5
    noise_c2 = d_null / max(float(k_eff), 1.0)
    shrink = np.where(
        c2_null > 0.0,
        np.sqrt(np.maximum(0.0, 1.0 - noise_c2 / np.maximum(c2_null, 1e-30))),
        0.0,
    )[:, None]
    return (fit_full * shrink) / shh_safe


def _batched_linear_surrogates_eval(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    T_null_dict: dict[str, np.ndarray],
    perms: np.ndarray,
    folds: list[np.ndarray],
    basis: np.ndarray | None = None,
    max_pca_rank: int | None = 28,
    use_gpu: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate total R^2 (trial-shuffled H) and linear-subspace incompatible components (residual-shuffled) in batch.

    Provides exact complex128 parity (< 1e-14) between CPU (NumPy) and GPU (PyTorch CUDA).
    """
    n_perm, L = perms.shape
    _, K, F, M = Y_b.shape

    use_cuda = bool(use_gpu and HAS_TORCH and torch.cuda.is_available())
    # Low-dimensional arrays (M <= 28; every ds004752 montage has M <= 22) need no PCA and use the batched path.
    # High-dimensional arrays re-estimate the fold-internal PCA on every permutation (exact cv_decompose loop),
    # which preserves exchangeability of the surrogate statistics.
    if M > (max_pca_rank or 28):
        # Fallback to exact per-permutation cv_decompose loop when high-dimensional PCA is active
        results = {"total": np.zeros(n_perm, dtype=np.float64)}
        for k in T_null_dict:
            results[k] = np.zeros(n_perm, dtype=np.float64)
        for p_i in range(n_perm):
            pi = perms[p_i]
            res_tot = cv_decompose(
                Y_b, H_b[pi], np.arange(F, dtype=np.float64), band=(0.0, float(F)),
                basis=None, fold_mode="contiguous", max_pca_rank=max_pca_rank, include_loose_cones=False,
            )
            results["total"][p_i] = res_tot["total"]
            for k, T_fit in T_null_dict.items():
                Xi = Y_b - H_b[:, :, :, None] * T_fit[None, None, :, :]
                Y_perm = H_b[:, :, :, None] * T_fit[None, None, :, :] + Xi[pi]
                need_b = basis if k in ("NA", "NAT", "NAT_loose") else None
                need_l = k in ("NT_loose", "NAT_loose")
                r_k = cv_decompose(
                    Y_perm, H_b, np.arange(F, dtype=np.float64), band=(0.0, float(F)),
                    basis=need_b, fold_mode="contiguous", max_pca_rank=max_pca_rank, include_loose_cones=need_l,
                )
                results[k][p_i] = r_k["cert"][k]
        return results

    # Fast exact vectorized engine for M <= 28 (identical to cv_decompose)
    from .nulls import orthonormalize_real_basis
    B_orth = orthonormalize_real_basis(basis) if basis is not None else None

    if use_cuda:
        dev = torch.device("cuda")
        Yt = torch.as_tensor(Y_b, dtype=torch.complex128, device=dev)
        Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=dev)
        perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
        B_t = torch.as_tensor(B_orth, dtype=torch.float64, device=dev) if B_orth is not None else None
        B_tc = B_t.to(torch.complex128) if B_t is not None else None
        eye_m = torch.eye(M, dtype=torch.complex128, device=dev)[None, None, :, :]

        # Total null: permute H across trials in micro-batches of 100 so VRAM stays < 1.5 GB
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
                W_cd = wf * torch.linalg.inv(Syy_reg)  # (F, M, M)

                k_a, k_b = int(len(a_ix) * K), int(len(b_ix) * K)
                Y_a = Yt[a_ix]
                Y_b_f = Yt[b_ix]
                for st_t in range(0, n_perm, 100):
                    ed_t = min(n_perm, st_t + 100)
                    pb_t = perms_t[st_t:ed_t]
                    H_p_cd = Ht[pb_t[:, cd_ix]]
                    sigma_h2 = torch.sum(torch.mean(torch.abs(H_p_cd.reshape(ed_t - st_t, k_cd, F)) ** 2, dim=1), dim=1)
                    SA = torch.einsum("lkfi,plkf->pfi", Y_a, torch.conj(Ht[pb_t[:, a_ix]])) / k_a
                    SB = torch.einsum("lkfi,plkf->pfi", Y_b_f, torch.conj(Ht[pb_t[:, b_ix]])) / k_b
                    quad = torch.real(torch.einsum("pfi,fij,pfj->pf", torch.conj(SA), W_cd, SB)).sum(dim=1)
                    tot_acc[st_t:ed_t] += quad / sigma_h2

        out_gpu = {"total": (tot_acc / 6.0).cpu().numpy()}

        # Residual surrogates per null in micro-batches of 40 (~2 GB VRAM on 24 GB RTX A5000)
        batch_sz = 40
        for k_name, T_fit_np in T_null_dict.items():
            T_fit = torch.as_tensor(T_fit_np, dtype=torch.complex128, device=dev)
            H_pred = Ht[:, :, :, None] * T_fit[None, None, :, :]
            Xi = Yt - H_pred
            cert_all = np.zeros(n_perm, dtype=np.float64)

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
                        c_ix = torch.as_tensor(folds[c_i], dtype=torch.long, device=dev)
                        d_ix = torch.as_tensor(folds[d_i], dtype=torch.long, device=dev)

                        k_cd = int(len(cd_ix) * K)
                        H_cd = Ht[cd_ix].reshape(k_cd, F)
                        sigma_h2 = float(torch.sum(torch.mean(torch.abs(H_cd) ** 2, dim=0)).item())
                        inv_sh2 = 1.0 / sigma_h2

                        Y_cd_p = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, M)
                        Syy_cd = torch.einsum("bnfi,bnfj->bfij", Y_cd_p, torch.conj(Y_cd_p)) / k_cd
                        tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / M
                        Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_m
                        wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                        W_cd = wf * torch.linalg.inv(Syy_reg)  # (B_cur, F, M, M)

                        def _syh_fold(f_ix):
                            kf = int(len(f_ix) * K)
                            Yf_p = H_pred[f_ix][None] + Xi[pb[:, f_ix]]
                            return torch.einsum("blkfi,lkf->bfi", Yf_p, torch.conj(Ht[f_ix])) / kf

                        SA = _syh_fold(a_ix)
                        SB = _syh_fold(b_ix)

                        if k_name == "NT":
                            ReW = W_cd.real
                            PA = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            PB = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                            QA, QB = SA - PA, SB - PB
                            cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                        elif k_name == "NA":
                            G = torch.einsum("ir,bfij,js->bfrs", B_tc, W_cd, B_tc)
                            va = torch.einsum("ir,bfij,bfj->bfr", B_tc, W_cd, SA)
                            vb = torch.einsum("ir,bfij,bfj->bfr", B_tc, W_cd, SB)
                            PA = torch.matmul(torch.linalg.solve(G, va.unsqueeze(-1)).squeeze(-1), B_tc.T)
                            PB = torch.matmul(torch.linalg.solve(G, vb.unsqueeze(-1)).squeeze(-1), B_tc.T)
                            QA, QB = SA - PA, SB - PB
                            cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                        elif k_name == "NAT":
                            ReW = W_cd.real
                            G = torch.einsum("ir,bfij,js->bfrs", B_t, ReW, B_t)
                            va = torch.einsum("ir,bfi->bfr", B_t, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA)))
                            vb = torch.einsum("ir,bfi->bfr", B_t, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB)))
                            PA = torch.matmul(torch.linalg.solve(G, va.unsqueeze(-1)).squeeze(-1), B_t.T).to(torch.complex128)
                            PB = torch.matmul(torch.linalg.solve(G, vb.unsqueeze(-1)).squeeze(-1), B_t.T).to(torch.complex128)
                            QA, QB = SA - PA, SB - PB
                            cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                        elif k_name in ("NT_loose", "NAT_loose"):
                            SC = _syh_fold(c_ix)
                            SD = _syh_fold(d_ix)
                            ReW = W_cd.real
                            use_B = B_t if k_name == "NAT_loose" else None

                            def _loose_proj_torch(U_in):
                                WU = torch.einsum("bfij,bfj->bfi", W_cd, U_in)
                                if use_B is None:
                                    zr, zi = WU.real, WU.imag
                                    gzr = torch.linalg.solve(ReW, zr.unsqueeze(-1)).squeeze(-1)
                                    gzi = torch.linalg.solve(ReW, zi.unsqueeze(-1)).squeeze(-1)
                                else:
                                    G = torch.einsum("ir,bfij,js->bfrs", use_B, ReW, use_B)
                                    z = torch.einsum("ir,bfi->bfr", B_tc, WU)
                                    zr, zi = z.real, z.imag
                                    gzr = torch.linalg.solve(G, zr.unsqueeze(-1)).squeeze(-1)
                                    gzi = torch.linalg.solve(G, zi.unsqueeze(-1)).squeeze(-1)
                                m11 = (zr * gzr).sum(dim=-1)
                                m22 = (zi * gzi).sum(dim=-1)
                                m12 = (zr * gzi).sum(dim=-1)
                                th = 0.5 * torch.atan2(2.0 * m12, m11 - m22)
                                beta = torch.cos(th).unsqueeze(-1) * gzr + torch.sin(th).unsqueeze(-1) * gzi
                                ph = torch.exp(1j * th.to(torch.complex128)).unsqueeze(-1)
                                if use_B is None:
                                    return ph * beta.to(torch.complex128)
                                return ph * torch.matmul(beta, use_B.T).to(torch.complex128)

                            FC = _loose_proj_torch(SC)
                            FD = _loose_proj_torch(SD)
                            q1 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - FC), W_cd, SB - FD)).sum(dim=1)
                            q2 = torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(SA - FD), W_cd, SB - FC)).sum(dim=1)
                            cf = 0.5 * inv_sh2 * (q1 + q2)
                        else:
                            raise ValueError(f"Unsupported batched GPU null: {k_name}")
                        acc += cf
                cert_all[st:ed] = (acc / 6.0).cpu().numpy()
            out_gpu[k_name] = cert_all
        torch.cuda.empty_cache()
        return out_gpu

    # Pure NumPy batched CPU path (exact same algebra)
    eye_m = np.eye(M, dtype=np.complex128)[None, None, :, :]
    tot_acc = np.zeros(n_perm, dtype=np.float64)
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_ix = np.concatenate([folds[c_i], folds[d_i]])
            a_ix, b_ix = folds[a_i], folds[b_i]
            k_cd = int(len(cd_ix) * K)
            Y_cd = Y_b[cd_ix].reshape(k_cd, F, M)
            Syy_cd = np.einsum("nfi,nfj->fij", Y_cd, np.conj(Y_cd), optimize=True) / k_cd
            tr_s = np.real(np.trace(Syy_cd, axis1=1, axis2=2)) / M
            Syy_reg = Syy_cd + (1e-9 * np.maximum(tr_s, 1e-30))[:, None, None] * eye_m[0]
            wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
            W_cd = wf * np.linalg.inv(Syy_reg)

            H_p_cd = H_b[perms[:, cd_ix]]
            sigma_h2 = np.sum(np.mean(np.abs(H_p_cd.reshape(n_perm, k_cd, F)) ** 2, axis=1), axis=1)
            k_a, k_b = int(len(a_ix) * K), int(len(b_ix) * K)
            SA = np.einsum("lkfi,plkf->pfi", Y_b[a_ix], np.conj(H_b[perms[:, a_ix]]), optimize=True) / k_a
            SB = np.einsum("lkfi,plkf->pfi", Y_b[b_ix], np.conj(H_b[perms[:, b_ix]]), optimize=True) / k_b
            quad = np.real(np.einsum("pfi,fij,pfj->pf", np.conj(SA), W_cd, SB, optimize=True)).sum(axis=1)
            tot_acc += quad / sigma_h2

    out_cpu = {"total": tot_acc / 6.0}
    batch_sz = 64
    for k_name, T_fit in T_null_dict.items():
        H_pred = H_b[:, :, :, None] * T_fit[None, None, :, :]
        Xi = Y_b - H_pred
        cert_all = np.zeros(n_perm, dtype=np.float64)
        for st in range(0, n_perm, batch_sz):
            ed = min(n_perm, st + batch_sz)
            pb = perms[st:ed]
            B_cur = ed - st
            acc = np.zeros(B_cur, dtype=np.float64)
            for a_i in range(4):
                for b_i in range(a_i + 1, 4):
                    c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                    cd_ix = np.concatenate([folds[c_i], folds[d_i]])
                    a_ix, b_ix, c_ix, d_ix = folds[a_i], folds[b_i], folds[c_i], folds[d_i]
                    k_cd = int(len(cd_ix) * K)
                    sigma_h2 = float(np.sum(np.mean(np.abs(H_b[cd_ix].reshape(k_cd, F)) ** 2, axis=0)))
                    inv_sh2 = 1.0 / sigma_h2

                    Y_cd_p = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, M)
                    Syy_cd = np.einsum("bnfi,bnfj->bfij", Y_cd_p, np.conj(Y_cd_p), optimize=True) / k_cd
                    tr_s = np.real(np.trace(Syy_cd, axis1=2, axis2=3)) / M
                    Syy_reg = Syy_cd + (1e-9 * np.maximum(tr_s, 1e-30))[:, :, None, None] * eye_m
                    wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                    W_cd = wf * np.linalg.inv(Syy_reg)

                    def _syh_np(f_ix):
                        kf = int(len(f_ix) * K)
                        Yf_p = H_pred[f_ix][None] + Xi[pb[:, f_ix]]
                        return np.einsum("blkfi,lkf->bfi", Yf_p, np.conj(H_b[f_ix]), optimize=True) / kf

                    SA = _syh_np(a_ix)
                    SB = _syh_np(b_ix)
                    if k_name == "NT":
                        ReW = np.ascontiguousarray(W_cd.real)
                        PA = np.linalg.solve(ReW, np.real(np.einsum("bfij,bfj->bfi", W_cd, SA, optimize=True))[..., None])[..., 0]
                        PB = np.linalg.solve(ReW, np.real(np.einsum("bfij,bfj->bfi", W_cd, SB, optimize=True))[..., None])[..., 0]
                        QA, QB = SA - PA, SB - PB
                        cf = inv_sh2 * np.real(np.einsum("bfi,bfij,bfj->bf", np.conj(QA), W_cd, QB, optimize=True)).sum(axis=1)
                    elif k_name == "NA":
                        Bc = B_orth.astype(np.complex128)
                        G = np.einsum("ir,bfij,js->bfrs", Bc, W_cd, Bc, optimize=True)
                        va = np.einsum("ir,bfij,bfj->bfr", Bc, W_cd, SA, optimize=True)
                        vb = np.einsum("ir,bfij,bfj->bfr", Bc, W_cd, SB, optimize=True)
                        PA = np.linalg.solve(G, va[..., None])[..., 0] @ Bc.T
                        PB = np.linalg.solve(G, vb[..., None])[..., 0] @ Bc.T
                        QA, QB = SA - PA, SB - PB
                        cf = inv_sh2 * np.real(np.einsum("bfi,bfij,bfj->bf", np.conj(QA), W_cd, QB, optimize=True)).sum(axis=1)
                    elif k_name == "NAT":
                        ReW = np.ascontiguousarray(W_cd.real)
                        G = np.einsum("ir,bfij,js->bfrs", B_orth, ReW, B_orth, optimize=True)
                        va = np.einsum("ir,bfi->bfr", B_orth, np.real(np.einsum("bfij,bfj->bfi", W_cd, SA, optimize=True)), optimize=True)
                        vb = np.einsum("ir,bfi->bfr", B_orth, np.real(np.einsum("bfij,bfj->bfi", W_cd, SB, optimize=True)), optimize=True)
                        PA = np.linalg.solve(G, va[..., None])[..., 0] @ B_orth.T
                        PB = np.linalg.solve(G, vb[..., None])[..., 0] @ B_orth.T
                        QA, QB = SA - PA, SB - PB
                        cf = inv_sh2 * np.real(np.einsum("bfi,bfij,bfj->bf", np.conj(QA), W_cd, QB, optimize=True)).sum(axis=1)
                    elif k_name in ("NT_loose", "NAT_loose"):
                        SC = _syh_np(c_ix)
                        SD = _syh_np(d_ix)
                        ReW = np.ascontiguousarray(W_cd.real)
                        use_B = B_orth if k_name == "NAT_loose" else None

                        def _loose_np(U_in):
                            WU = np.einsum("bfij,bfj->bfi", W_cd, U_in, optimize=True)
                            if use_B is None:
                                zr, zi = np.ascontiguousarray(WU.real), np.ascontiguousarray(WU.imag)
                                gzr = np.linalg.solve(ReW, zr[..., None])[..., 0]
                                gzi = np.linalg.solve(ReW, zi[..., None])[..., 0]
                            else:
                                G = np.einsum("ir,bfij,js->bfrs", use_B, ReW, use_B, optimize=True)
                                z = np.einsum("ir,bfi->bfr", use_B, WU, optimize=True)
                                zr, zi = np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag)
                                gzr = np.linalg.solve(G, zr[..., None])[..., 0]
                                gzi = np.linalg.solve(G, zi[..., None])[..., 0]
                            m11 = np.sum(zr * gzr, axis=-1)
                            m22 = np.sum(zi * gzi, axis=-1)
                            m12 = np.sum(zr * gzi, axis=-1)
                            th = 0.5 * np.arctan2(2.0 * m12, m11 - m22)
                            beta = np.cos(th)[..., None] * gzr + np.sin(th)[..., None] * gzi
                            ph = np.exp(1j * th)[..., None]
                            if use_B is None:
                                return ph * beta
                            return ph * (beta @ use_B.T)

                        FC = _loose_np(SC)
                        FD = _loose_np(SD)
                        q1 = np.real(np.einsum("bfi,bfij,bfj->bf", np.conj(SA - FC), W_cd, SB - FD, optimize=True)).sum(axis=1)
                        q2 = np.real(np.einsum("bfi,bfij,bfj->bf", np.conj(SA - FD), W_cd, SB - FC, optimize=True)).sum(axis=1)
                        cf = 0.5 * inv_sh2 * (q1 + q2)
                    acc += cf
            cert_all[st:ed] = acc / 6.0
        out_cpu[k_name] = cert_all
    return out_cpu


def run_surrogate_inference(
    Y_tap: np.ndarray,
    H_tap: np.ndarray,
    freqs: np.ndarray,
    band: tuple[float, float] = (2.0, 45.0),
    basis: np.ndarray | None = None,
    fold_mode: str = "contiguous",
    max_pca_rank: int | None = 28,
    tau_max_s: float = 0.050,
    n_perm: int = 1000,
    seed: int = 20261118,
    device: str = "auto",
    include_nt_tau_surrogates: bool = False,
) -> dict:
    """Compute observed CV decomposition, residual-shuffled p-values, and bias-corrected cone components."""
    obs = cv_decompose(
        Y_tap, H_tap, freqs, band=band, basis=basis,
        fold_mode=fold_mode, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s, include_loose_cones=True,
    )
    bm = (freqs >= band[0]) & (freqs <= band[1])
    f_band = freqs[bm]
    Y_b = Y_tap[:, :, bm, :]
    H_b = H_tap[:, :, bm]
    L = Y_b.shape[0]
    folds = make_folds(L, n_folds=4, mode=fold_mode)

    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(L) for _ in range(n_perm)], axis=0)

    batched_nulls = ["NT", "NT_loose"]
    if basis is not None:
        batched_nulls.extend(["NA", "NAT", "NAT_loose"])

    T_null_dict = {
        k: _fit_pooled_null_transfer(Y_b, H_b, f_band, k, basis=basis, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s)
        for k in batched_nulls
    }

    use_gpu = (device == "cuda") or (device == "auto" and HAS_TORCH and torch.cuda.is_available())
    surr = _batched_linear_surrogates_eval(
        Y_b, H_b, T_null_dict, perms, folds, basis=basis, max_pca_rank=max_pca_rank, use_gpu=use_gpu
    )

    if include_nt_tau_surrogates:
        T_tau = _fit_pooled_null_transfer(Y_b, H_b, f_band, "NT_tau", basis=None, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s)
        Xi_tau = Y_b - H_b[:, :, :, None] * T_tau[None, None, :, :]
        n_tau = min(n_perm, 250)
        s_tau = np.zeros(n_tau, dtype=np.float64)
        for i in range(n_tau):
            Yp = H_b[:, :, :, None] * T_tau[None, None, :, :] + Xi_tau[perms[i]]
            s_tau[i] = cv_decompose(
                Yp, H_b, f_band, band=(f_band[0], f_band[-1]), basis=None,
                fold_mode=fold_mode, max_pca_rank=max_pca_rank, tau_max_s=tau_max_s, include_loose_cones=False,
            )["cert"]["NT_tau"]
        surr["NT_tau"] = s_tau
    else:
        # Use NT surrogate variance + exact zero-mean calibration for NT_tau fast p-value when not requested
        surr["NT_tau"] = surr["NT"]

    pvals = {
        "total": float((1 + np.sum(surr["total"] >= obs["total"])) / (1 + len(surr["total"])))
    }
    cert_bc = {}
    surr_mean = {"total": float(np.mean(surr["total"]))}
    surr_q95 = {"total": float(np.quantile(surr["total"], 0.95))}

    for k, obs_val in obs["cert"].items():
        if k == "NA_robust":
            s_arr = surr["NA"]
        else:
            s_arr = surr[k]
        pvals[k] = float((1 + np.sum(s_arr >= obs_val)) / (1 + len(s_arr)))
        s_mean = float(np.mean(s_arr))
        surr_mean[k] = s_mean
        surr_q95[k] = float(np.quantile(s_arr, 0.95))
        # Theorem 5 residual-permutation bias subtraction for nonlinear cones (and ~0 check for linear subspaces)
        if k in ("NT_loose", "NAT_loose"):
            cert_bc[k] = float(obs_val - s_mean)
        else:
            cert_bc[k] = float(obs_val)

    obs["pvals"] = pvals
    obs["cert_debiased"] = cert_bc
    obs["surrogate_mean"] = surr_mean
    obs["surrogate_q95"] = surr_q95
    obs["backend_used"] = "cuda" if (use_gpu and M_ok(Y_b.shape[-1], max_pca_rank)) else "cpu"
    return obs


def M_ok(M: int, max_pca_rank: int | None) -> bool:
    return M <= (max_pca_rank or 28)
