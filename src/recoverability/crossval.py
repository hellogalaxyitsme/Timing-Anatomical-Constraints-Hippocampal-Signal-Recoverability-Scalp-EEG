"""Rao-Blackwellized 4-fold cross-validated variance decomposition with Complex Wishart debiasing."""

from __future__ import annotations
import numpy as np
from .spectra import cross_spectra_from_tapers
from .nulls import (
    inner_product,
    orthonormalize_real_basis,
    project_NAT,
    project_NA,
    project_NAT_loose,
    fit_smooth_delay_params,
    project_NT_smooth_delay,
)


def make_folds(n_trials: int, n_folds: int = 4, mode: str = "contiguous") -> list[np.ndarray]:
    """Partition `n_trials` into `n_folds` disjoint index arrays ('contiguous' or 'interleaved')."""
    if n_trials < n_folds:
        raise ValueError(f"Need at least {n_folds} trials, got {n_trials}.")
    if mode == "interleaved":
        return [np.arange(i, n_trials, n_folds, dtype=np.int64) for i in range(n_folds)]
    if mode == "contiguous":
        return [arr.astype(np.int64) for arr in np.array_split(np.arange(n_trials, dtype=np.int64), n_folds)]
    raise ValueError(f"Unknown fold mode: {mode}")


def compute_debiased_metric(
    Syy_cd: np.ndarray,
    k_eff: int,
    basis: np.ndarray | None = None,
    max_pca_rank: int | None = 28,
    min_dof_margin: int = 6,
    ridge_rel: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Compute Complex Wishart debiased spectral precision matrix W_tilde on folds C U D.

    When channel dimension M is large relative to K_eff (e.g. 185/256-ch HD-EEG or short blocks),
    computes a real orthonormal spatial reduction U_cd in R^{M x q} ONLY from Syy_cd (always
    including col(basis) if provided so N_A is preserved), then applies the exact
    Complex Wishart inverse debiasing factor (K_eff - q) / K_eff.

    Returns
    -------
    W_sub : (F, q, q) complex128 debiased inverse covariance in reduced (or full) space
    U_cd : (M, q) float64 spatial basis (None if no reduction needed)
    B_sub : (q, r) float64 forward basis in reduced space (or original basis)
    q : int effective spatial dimension
    """
    F, M, _ = Syy_cd.shape
    B_orth = orthonormalize_real_basis(basis) if basis is not None else None
    r_b = B_orth.shape[1] if B_orth is not None else 0

    # Only reduce dimension via PCA when M exceeds max_pca_rank (e.g. 185/256-ch HD-EEG)
    # or when sample degrees of freedom cannot invert M (k_eff <= M + 2).
    # Never drop low-variance scalp directions when k_eff > M + 2 and M <= max_pca_rank,
    # because weak deep sources sit in low-variance scalp modes
    need_pca = (max_pca_rank is not None and M > max_pca_rank) or (k_eff <= M + 2)
    if need_pca:
        cap_q = max(r_b + 2, k_eff - min_dof_margin)
        target_q = min(M, max_pca_rank, cap_q) if max_pca_rank is not None else min(M, cap_q)
    else:
        target_q = M

    if target_q < M:
        cov_mean = np.mean(Syy_cd.real, axis=0)
        eigvals, eigvecs = np.linalg.eigh(cov_mean)
        top_pcs = eigvecs[:, ::-1]
        if B_orth is not None and r_b > 0:
            n_extra = max(1, target_q - r_b)
            # Deflate col(B_orth) from top_pcs and combine via QR
            proj_out = top_pcs - B_orth @ (B_orth.T @ top_pcs)
            norms = np.linalg.norm(proj_out, axis=0)
            keep_pc = proj_out[:, norms > 1e-10][:, :n_extra]
            U_cd = orthonormalize_real_basis(np.column_stack([B_orth, keep_pc]))
            B_sub = U_cd.T @ B_orth
        else:
            U_cd = top_pcs[:, :target_q].copy()
            B_sub = None
        q = U_cd.shape[1]
        Syy_work = np.einsum("ir,fij,js->frs", U_cd, Syy_cd, U_cd, optimize=True)
    else:
        U_cd = None
        B_sub = B_orth
        q = M
        Syy_work = Syy_cd.copy()

    # Tiny ridge guard for numerical stability without distorting eigenvalues
    tr_scale = np.real(np.trace(Syy_work, axis1=1, axis2=2)) / max(q, 1)
    eye_q = np.eye(q, dtype=np.complex128)[None, :, :]
    Syy_reg = Syy_work + (ridge_rel * np.maximum(tr_scale, 1e-30))[:, None, None] * eye_q

    wishart_factor = max(float(k_eff - q) / float(k_eff), 0.1) if k_eff > q + 1 else 0.25
    W_sub = wishart_factor * np.linalg.inv(Syy_reg)
    return W_sub, U_cd, B_sub, q


def cv_decompose(
    Y_tap: np.ndarray,
    H_tap: np.ndarray,
    freqs: np.ndarray,
    band: tuple[float, float] = (2.0, 45.0),
    basis: np.ndarray | None = None,
    fold_mode: str = "contiguous",
    max_pca_rank: int | None = 28,
    tau_max_s: float = 0.050,
    include_loose_cones: bool = True,
) -> dict:
    """Compute cross-validated R^2_total, R^2_dc, and R^2_cert across the null lattice.

    Uses the Theorem 4 Rao-Blackwellized split-projector U-statistic in cross-spectral space
    for all linear-subspace nulls (N_T, N_A, N_AT) and smooth-delay N_{T,tau}, plus 4-fold
    cross-validated cone estimators for N_{T'} and N_{AT'}.
    """
    bm = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(bm):
        raise ValueError(f"No frequency bins in band {band}.")
    f_band = freqs[bm]
    Y_b = Y_tap[:, :, bm, :]
    H_b = H_tap[:, :, bm]

    folds = make_folds(Y_b.shape[0], n_folds=4, mode=fold_mode)
    fold_Syh = [cross_spectra_from_tapers(Y_b, H_b, ix)[1] for ix in folds]

    null_names = ["NT", "NT_tau"]
    if include_loose_cones:
        null_names.append("NT_loose")
    if basis is not None:
        null_names.extend(["NA", "NA_robust", "NAT"])
        if include_loose_cones:
            null_names.append("NAT_loose")

    tot_list = []
    tot_per_f = []
    cert_lists = {k: [] for k in null_names}
    dc_lists = {k: [] for k in null_names}
    cert_per_f = {k: [] for k in null_names}
    tau_estimates = []

    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_idx = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, Syh_cd, Shh_cd, k_eff = cross_spectra_from_tapers(Y_b, H_b, cd_idx)
            sigma_h2 = float(np.sum(Shh_cd))
            if sigma_h2 <= 0:
                continue
            inv_sh2 = 1.0 / sigma_h2

            W_cd, U_cd, B_cd, _ = compute_debiased_metric(
                Syy_cd, k_eff, basis=basis, max_pca_rank=max_pca_rank
            )
            if U_cd is not None:
                SA = fold_Syh[a_i] @ U_cd
                SB = fold_Syh[b_i] @ U_cd
                SC = fold_Syh[c_i] @ U_cd
                SD = fold_Syh[d_i] @ U_cd
                SCD = Syh_cd @ U_cd
            else:
                SA, SB = fold_Syh[a_i], fold_Syh[b_i]
                SC, SD = fold_Syh[c_i], fold_Syh[d_i]
                SCD = Syh_cd

            tot_f = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(SA), W_cd, SB, optimize=True))
            tot_val = float(np.sum(tot_f))
            tot_list.append(tot_val)
            tot_per_f.append(tot_f)

            # 1. N_T (Rao-Blackwellized split projector: exact additivity & exact zero bias)
            PA_nt = project_NAT(SA, W_cd, basis=None)
            PB_nt = project_NAT(SB, W_cd, basis=None)
            QA_nt, QB_nt = SA - PA_nt, SB - PB_nt
            cf_nt = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(QA_nt), W_cd, QB_nt, optimize=True))
            df_nt = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(PA_nt), W_cd, PB_nt, optimize=True))
            cert_lists["NT"].append(float(np.sum(cf_nt)))
            dc_lists["NT"].append(float(np.sum(df_nt)))
            cert_per_f["NT"].append(cf_nt)

            # 2. N_{T,tau} (2-parameter smooth chain delay fitted on CD, scored via linear projector)
            tau_cd, phi0_cd = fit_smooth_delay_params(SCD, W_cd, f_band, weights=inv_sh2, basis=None, tau_max_s=tau_max_s)
            tau_estimates.append(tau_cd)
            PA_tau = project_NT_smooth_delay(SA, W_cd, f_band, tau_cd, phi0_cd, basis=None)
            PB_tau = project_NT_smooth_delay(SB, W_cd, f_band, tau_cd, phi0_cd, basis=None)
            QA_tau, QB_tau = SA - PA_tau, SB - PB_tau
            cf_tau = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(QA_tau), W_cd, QB_tau, optimize=True))
            df_tau = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(PA_tau), W_cd, PB_tau, optimize=True))
            cert_lists["NT_tau"].append(float(np.sum(cf_tau)))
            dc_lists["NT_tau"].append(float(np.sum(df_tau)))
            cert_per_f["NT_tau"].append(cf_tau)

            # 3. N_{T'} (Analytic 2x2 loose cone on C and D)
            if include_loose_cones:
                FC_ntl, _, _ = project_NAT_loose(SC, W_cd, basis=None)
                FD_ntl, _, _ = project_NAT_loose(SD, W_cd, basis=None)
                cf_ntl = 0.5 * inv_sh2 * (
                    np.real(np.einsum("fi,fij,fj->f", np.conj(SA - FC_ntl), W_cd, SB - FD_ntl, optimize=True))
                    + np.real(np.einsum("fi,fij,fj->f", np.conj(SA - FD_ntl), W_cd, SB - FC_ntl, optimize=True))
                )
                c_val = float(np.sum(cf_ntl))
                cert_lists["NT_loose"].append(c_val)
                dc_lists["NT_loose"].append(tot_val - c_val)
                cert_per_f["NT_loose"].append(cf_ntl)

            if B_cd is not None:
                # 4. N_A (Complex forward subspace: immune to internal deep lags & chain phase)
                PA_na = project_NA(SA, W_cd, B_cd)
                PB_na = project_NA(SB, W_cd, B_cd)
                QA_na, QB_na = SA - PA_na, SB - PB_na
                cf_na = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(QA_na), W_cd, QB_na, optimize=True))
                df_na = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(PA_na), W_cd, PB_na, optimize=True))
                cert_lists["NA"].append(float(np.sum(cf_na)))
                dc_lists["NA"].append(float(np.sum(df_na)))
                cert_per_f["NA"].append(cf_na)

                # 4b. N_{A,robust} (Loewner-bounded template-robust conic anatomical statistic:
                #     immune to inter-individual skull/cap geometry mismatch up to eta_max^2)
                eta2 = 0.065 if B_cd.shape[1] >= 3 else 0.30
                lam_max_syy = np.linalg.eigvalsh(Syy_cd)[:, -1]
                inv_lmax = 1.0 / np.maximum(lam_max_syy, 1e-30)
                SA_par = (SA @ B_cd) @ B_cd.T
                SB_par = (SB @ B_cd) @ B_cd.T
                SA_perp = SA - SA_par
                SB_perp = SB - SB_par
                cf_narob = inv_sh2 * inv_lmax * (
                    np.real(np.sum(np.conj(SA_perp) * SB_perp, axis=1))
                    - eta2 * np.real(np.sum(np.conj(SA_par) * SB_par, axis=1))
                )
                c_narob_val = float(np.sum(cf_narob))
                cert_lists["NA_robust"].append(c_narob_val)
                dc_lists["NA_robust"].append(tot_val - c_narob_val)
                cert_per_f["NA_robust"].append(cf_narob)

                # 5. N_AT (Real forward subspace)
                PA_nat = project_NAT(SA, W_cd, B_cd)
                PB_nat = project_NAT(SB, W_cd, B_cd)
                QA_nat, QB_nat = SA - PA_nat, SB - PB_nat
                cf_nat = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(QA_nat), W_cd, QB_nat, optimize=True))
                df_nat = inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(PA_nat), W_cd, PB_nat, optimize=True))
                cert_lists["NAT"].append(float(np.sum(cf_nat)))
                dc_lists["NAT"].append(float(np.sum(df_nat)))
                cert_per_f["NAT"].append(cf_nat)

                # 6. N_{AT'} (Joint anatomy + loose timing via 2x2 closed form)
                if include_loose_cones:
                    FC_natl, _, _ = project_NAT_loose(SC, W_cd, B_cd)
                    FD_natl, _, _ = project_NAT_loose(SD, W_cd, B_cd)
                    cf_natl = 0.5 * inv_sh2 * (
                        np.real(np.einsum("fi,fij,fj->f", np.conj(SA - FC_natl), W_cd, SB - FD_natl, optimize=True))
                        + np.real(np.einsum("fi,fij,fj->f", np.conj(SA - FD_natl), W_cd, SB - FC_natl, optimize=True))
                    )
                    c_val_at = float(np.sum(cf_natl))
                    cert_lists["NAT_loose"].append(c_val_at)
                    dc_lists["NAT_loose"].append(tot_val - c_val_at)
                    cert_per_f["NAT_loose"].append(cf_natl)

    out = {
        "freqs": f_band,
        "total": float(np.mean(tot_list)),
        "total_per_freq": np.mean(tot_per_f, axis=0),
        "tau_median_s": float(np.median(tau_estimates)) if tau_estimates else 0.0,
        "tau_all_s": [float(x) for x in tau_estimates],
        "cert": {k: float(np.mean(v)) for k, v in cert_lists.items()},
        "dc": {k: float(np.mean(v)) for k, v in dc_lists.items()},
        "cert_per_freq": {k: np.mean(v, axis=0) for k, v in cert_per_f.items()},
    }
    if basis is not None and include_loose_cones:
        out["synergy_AT_loose"] = float(
            out["cert"]["NAT_loose"] - max(out["cert"]["NA"], out["cert"]["NT_loose"])
        )
    return out
