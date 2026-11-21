"""Exact closed-form and cone-projection solvers for the 7 volume-conduction null sets."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar


def inner_product(U: np.ndarray, V: np.ndarray, W: np.ndarray, weights: np.ndarray | float = 1.0) -> float:
    """Real inner product sum_f weights(f) Re[U(f)^H W(f) V(f)]."""
    quad = np.real(np.einsum("fi,fij,fj->f", np.conj(U), W, V, optimize=True))
    return float(np.sum(weights * quad))


def orthonormalize_real_basis(basis: np.ndarray) -> np.ndarray:
    """Return full-column-rank orthonormal basis spanning col(basis)."""
    q, r = np.linalg.qr(np.asarray(basis, dtype=np.float64), mode="reduced")
    diag = np.abs(np.diag(r))
    keep = diag > 1e-12 * (diag.max() if diag.size else 1.0)
    return q[:, keep]


def project_NAT(U: np.ndarray, W: np.ndarray, basis: np.ndarray | None = None) -> np.ndarray:
    """Exact metric projection onto N_AT: U_fit(f) = B beta(f), beta(f) in R^r (N_T when basis is None)."""
    ReW = np.ascontiguousarray(W.real)
    re_WU = np.real(np.einsum("fij,fj->fi", W, U, optimize=True))
    if basis is None:
        return np.linalg.solve(ReW, re_WU[:, :, None])[:, :, 0].astype(np.complex128)
    B = orthonormalize_real_basis(basis)
    G = np.einsum("ir,fij,js->frs", B, ReW, B, optimize=True)
    v = np.einsum("ir,fi->fr", B, re_WU, optimize=True)
    beta = np.linalg.solve(G, v[:, :, None])[:, :, 0]
    return (beta @ B.T).astype(np.complex128)


def project_NT_schur_cert(U: np.ndarray, Syy: np.ndarray, weights: np.ndarray | float = 1.0) -> float:
    """Direct Schur-complement formula for ||U - Pi_{N_T} U||_W^2 = sum_f weights(f) Im(U)^T (Re Syy)^{-1} Im(U)."""
    C_real = np.ascontiguousarray(Syy.real)
    im_U = np.ascontiguousarray(U.imag)
    sol = np.linalg.solve(C_real, im_U[:, :, None])[:, :, 0]
    quad = np.einsum("fi,fi->f", im_U, sol, optimize=True)
    return float(np.sum(weights * quad))


def project_NA(U: np.ndarray, W: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Exact metric projection onto N_A: U_fit(f) = B beta(f), beta(f) in C^r."""
    B = orthonormalize_real_basis(basis).astype(np.complex128)
    G = np.einsum("ir,fij,js->frs", B, W, B, optimize=True)
    v = np.einsum("ir,fij,fj->fr", B, W, U, optimize=True)
    beta = np.linalg.solve(G, v[:, :, None])[:, :, 0]
    return beta @ B.T


def project_NAT_loose(
    U: np.ndarray,
    W: np.ndarray,
    basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic 2x2 eigenvalue projection onto N_{AT'} (and N_{T'} when basis is None).

    Solves max_{|c(f)|=1, beta(f) in R^r} ||F(f)||_W^2 via the exact closed-form largest
    eigenvalue lambda_max(M_2(f)) of Theorem 2(4), eliminating phase grid search completely.

    Returns
    -------
    fit : (F, M) complex128 optimal null element F*(f)
    theta_opt : (F,) float64 optimal phase in (-pi/2, pi/2]
    dc_per_freq : (F,) float64 ||F*(f)||_{W(f)}^2 = lambda_max(M_2(f))
    """
    ReW = np.ascontiguousarray(W.real)
    WU = np.einsum("fij,fj->fi", W, U, optimize=True)
    if basis is None:
        z = WU
        zr = np.ascontiguousarray(z.real)
        zi = np.ascontiguousarray(z.imag)
        ginv_zr = np.linalg.solve(ReW, zr[:, :, None])[:, :, 0]
        ginv_zi = np.linalg.solve(ReW, zi[:, :, None])[:, :, 0]
    else:
        B = orthonormalize_real_basis(basis)
        G = np.einsum("ir,fij,js->frs", B, ReW, B, optimize=True)
        z = np.einsum("ir,fi->fr", B, WU, optimize=True)
        zr = np.ascontiguousarray(z.real)
        zi = np.ascontiguousarray(z.imag)
        ginv_zr = np.linalg.solve(G, zr[:, :, None])[:, :, 0]
        ginv_zi = np.linalg.solve(G, zi[:, :, None])[:, :, 0]

    m11 = np.einsum("fr,fr->f", zr, ginv_zr, optimize=True)
    m22 = np.einsum("fr,fr->f", zi, ginv_zi, optimize=True)
    m12 = np.einsum("fr,fr->f", zr, ginv_zi, optimize=True)

    half_sum = 0.5 * (m11 + m22)
    half_diff = 0.5 * (m11 - m22)
    rad = np.sqrt(np.maximum(half_diff ** 2 + m12 ** 2, 0.0))
    lam_max = half_sum + rad
    theta_opt = 0.5 * np.arctan2(2.0 * m12, m11 - m22)

    ct = np.cos(theta_opt)[:, None]
    st = np.sin(theta_opt)[:, None]
    beta_opt = ct * ginv_zr + st * ginv_zi
    phase = np.exp(1j * theta_opt)[:, None]
    if basis is None:
        fit = phase * beta_opt
    else:
        fit = phase * (beta_opt @ B.T)
    return fit.astype(np.complex128), theta_opt, lam_max


def fit_smooth_delay_params(
    U: np.ndarray,
    W: np.ndarray,
    freqs: np.ndarray,
    weights: np.ndarray | float = 1.0,
    basis: np.ndarray | None = None,
    tau_max_s: float = 0.050,
    n_coarse: int = 201,
) -> tuple[float, float]:
    """Fit global linear-phase alignment (tau_opt, phi0_opt) for N_{T,tau} (or N_{AT,tau}).

    At any candidate delay tau, rotating U(f) -> exp(i 2 pi f tau) U(f) and summing the 2x2
    Gram matrices M_2(f) across all frequencies yields a single band-pooled 2x2 matrix whose
    largest eigenvalue gives the exact maximum over constant phase phi_0 in closed form.
    """
    ReW = np.ascontiguousarray(W.real)
    WU0 = np.einsum("fij,fj->fi", W, U, optimize=True)
    w_vec = np.broadcast_to(np.asarray(weights, dtype=np.float64), (U.shape[0],))

    if basis is None:
        z0 = WU0
        zr0 = np.ascontiguousarray(z0.real)
        zi0 = np.ascontiguousarray(z0.imag)
        g_zr0 = np.linalg.solve(ReW, zr0[:, :, None])[:, :, 0]
        g_zi0 = np.linalg.solve(ReW, zi0[:, :, None])[:, :, 0]
    else:
        B = orthonormalize_real_basis(basis)
        G = np.einsum("ir,fij,js->frs", B, ReW, B, optimize=True)
        z0 = np.einsum("ir,fi->fr", B, WU0, optimize=True)
        zr0 = np.ascontiguousarray(z0.real)
        zi0 = np.ascontiguousarray(z0.imag)
        g_zr0 = np.linalg.solve(G, zr0[:, :, None])[:, :, 0]
        g_zi0 = np.linalg.solve(G, zi0[:, :, None])[:, :, 0]

    # Precompute base 2x2 entries per frequency before tau rotation
    # Rotating U by exp(+i alpha_f) rotates z = B^T W U by exp(+i alpha_f):
    # zr(tau) = cos(a) zr0 - sin(a) zi0;  zi(tau) = sin(a) zr0 + cos(a) zi0
    a11 = np.einsum("fr,fr->f", zr0, g_zr0, optimize=True)
    a22 = np.einsum("fr,fr->f", zi0, g_zi0, optimize=True)
    a12 = np.einsum("fr,fr->f", zr0, g_zi0, optimize=True)
    tr_f = a11 + a22
    df_f = a11 - a22
    two_a12 = 2.0 * a12
    two_pi_f = 2.0 * np.pi * freqs

    def neg_dc_energy(tau: float) -> float:
        ang = 2.0 * two_pi_f * tau
        c2 = np.cos(ang)
        s2 = np.sin(ang)
        # Under rotation by alpha = 2*pi*f*tau:
        # m11(tau) - m22(tau) = cos(2 alpha)(a11 - a22) - sin(2 alpha)(2 a12)
        # 2 m12(tau)          = sin(2 alpha)(a11 - a22) + cos(2 alpha)(2 a12)
        bar_tr = float(np.sum(w_vec * tr_f))
        bar_df = float(np.sum(w_vec * (c2 * df_f - s2 * two_a12)))
        bar_2m12 = float(np.sum(w_vec * (s2 * df_f + c2 * two_a12)))
        lam = 0.5 * bar_tr + 0.5 * np.sqrt(bar_df ** 2 + bar_2m12 ** 2)
        return -lam

    grid = np.linspace(-tau_max_s, tau_max_s, n_coarse)
    vals = np.array([neg_dc_energy(float(t)) for t in grid])
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(n_coarse - 1, best_i + 1)])
    res = minimize_scalar(neg_dc_energy, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    tau_opt = float(res.x)

    ang = 2.0 * two_pi_f * tau_opt
    c2, s2 = np.cos(ang), np.sin(ang)
    bar_df = float(np.sum(w_vec * (c2 * df_f - s2 * two_a12)))
    bar_2m12 = float(np.sum(w_vec * (s2 * df_f + c2 * two_a12)))
    phi0_opt = 0.5 * float(np.arctan2(bar_2m12, bar_df))
    return tau_opt, phi0_opt


def project_NT_smooth_delay(
    U: np.ndarray,
    W: np.ndarray,
    freqs: np.ndarray,
    tau: float,
    phi0: float,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Apply linear projection onto rotated real subspace exp(-i(2*pi*f*tau - phi0)) span_R(B)."""
    rot = np.exp(1j * (2.0 * np.pi * freqs * tau - phi0))[:, None]
    fit_rot = project_NAT(U * rot, W, basis=basis)
    return fit_rot / rot


def project_N1(
    U: np.ndarray,
    W: np.ndarray,
    weights: np.ndarray | float = 1.0,
    basis: np.ndarray | None = None,
    n_init: int = 5,
    n_iter: int = 250,
    seed: int = 20261118,
) -> dict:
    """Projection onto single compact source cone N_1: U_fit(f) = a q(f), a in R^M, q(f) >= 0."""
    rng = np.random.default_rng(seed)
    ReW = np.ascontiguousarray(W.real)
    WU = np.einsum("fij,fj->fi", W, U, optimize=True)
    w_vec = np.broadcast_to(np.asarray(weights, dtype=np.float64), (U.shape[0],))
    B = orthonormalize_real_basis(basis) if basis is not None else None

    def a_step(q: np.ndarray) -> np.ndarray:
        G = np.einsum("f,fij->ij", w_vec * (q ** 2), ReW, optimize=True)
        v = np.einsum("f,fi->i", w_vec * q, WU.real, optimize=True)
        if B is not None:
            return B @ np.linalg.solve(B.T @ G @ B, B.T @ v)
        return np.linalg.solve(G, v)

    def q_step(a: np.ndarray) -> np.ndarray:
        num = np.einsum("i,fi->f", a, WU.real, optimize=True)
        den = np.einsum("i,fij,j->f", a, ReW, a, optimize=True)
        return np.maximum(num / np.maximum(den, 1e-30), 0.0)

    inits = [np.einsum("f,fi->i", w_vec, U.real)]
    cov = np.real(np.einsum("f,fi,fj->ij", w_vec, U, np.conj(U), optimize=True))
    inits.append(np.linalg.eigh(cov)[1][:, -1])
    for _ in range(max(0, n_init - 2)):
        inits.append(rng.normal(size=U.shape[1]))

    best = None
    tot = inner_product(U, U, W, w_vec)
    for a0 in inits:
        if B is not None:
            a0 = B @ (B.T @ a0)
        for sgn in (1.0, -1.0):
            a_ = a0 * sgn
            for _ in range(n_iter):
                q = q_step(a_)
                if not np.any(q > 0):
                    break
                a_ = a_step(q)
            q = q_step(a_)
            if np.any(q > 0):
                a_ = a_step(q)
            fit = (q[:, None] * a_[None, :]).astype(np.complex128)
            cert = inner_product(U - fit, U - fit, W, w_vec)
            if best is None or cert < best["cert"]:
                best = {"total": tot, "dc": inner_product(fit, fit, W, w_vec), "cert": cert, "fit": fit, "a": a_, "q": q}
    return best
