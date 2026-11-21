"""Numerical verification of the population-level decomposition on a simulated scalp-depth generative model (T1-T13).

Run:  python verification/verify_theory.py
NumPy and SciPy only. Each check prints [PASS]/[FAIL] with its numerical detail.
Convention: S_ab(f) = E[A(f) conj(B(f))]; transfer T(f) = S_yh(f) / S_hh(f) (scalp per unit depth signal).
"""
import numpy as np
import scipy.signal as sg

rng = np.random.default_rng(20261113)
LINES = []
FS, NPS, M, J = 200.0, 400, 19, 30
BAND = (2.0, 45.0)


def report(tag, ok, detail):
    line = f"[{'PASS' if ok else 'FAIL'}] {tag}: {detail}"
    LINES.append(line)
    print(line, flush=True)


# ------------------------------------------------------------------ generative model
class Model:
    """y = a s + Lc (xi + k * s) + n + [1 r];  h = g s + e + [r] + [c^T xi]."""

    # Defaults put the toy in the empirically reported regime: a few per cent of depth variance
    # recoverable by direct conduction alone, under 10 per cent in total.
    def __init__(self, relay=True, zero_lag=False, direct_scale=0.04, relay_scale=0.02,
                 shared_ref=0.0, ieeg_ref_cortical=0.0, h_delay=0, second_direct=0.0):
        g_ = np.random.default_rng(7)                  # fixed geometry across Monte Carlo runs
        self.a = g_.normal(size=M) * 0.5 * direct_scale
        self.Lc = g_.normal(size=(M, J))
        self.poles = g_.uniform(0.80, 0.97, J)
        self.B = [g_.normal(size=(J, J)) * 0.08 for _ in range(3)]
        self.rel_idx = np.arange(5)
        self.kap = np.zeros(J)
        self.tau = np.zeros(J, int)
        if relay:
            self.kap[self.rel_idx] = g_.normal(size=5) * 2.0 * relay_scale
            self.tau[self.rel_idx] = 0 if zero_lag else g_.integers(3, 9, 5)   # 15-40 ms
        self.g, self.sn = 1.0, 0.5
        self.shared_ref, self.cref, self.h_delay = shared_ref, ieeg_ref_cortical, h_delay
        self.cvec = g_.normal(size=J) * 0.15
        # optional second volume-conducted deep source seen by the same depth contact (population spectra only)
        self.a2 = g_.normal(size=M) * 0.5 * second_direct
        self.g2 = 1.0 if second_direct else 0.0
        self.b2 = ([25.0], [1.0, -0.5])
        self.bs1 = ([1.0], [1.0, -2 * 0.97 * np.cos(2 * np.pi * 6 / FS), 0.97 ** 2])
        self.bs2 = ([4.0], [1.0, -0.9])
        self.be = ([30.0], [1.0, -0.7])               # local depth activity that never reaches the scalp
        self.br = ([1.0], [1.0, -0.95])

    # ---- exact population spectra on a frequency grid
    def population(self, f):
        w = 2 * np.pi * f / FS
        z = np.exp(-1j * w)
        H = lambda ba: np.polyval(ba[0][::-1], z) / np.polyval(ba[1][::-1], z)
        Sss = np.abs(H(self.bs1) + H(self.bs2)) ** 2
        See = np.abs(H(self.be)) ** 2
        Srr = np.abs(H(self.br)) ** 2 * self.shared_ref ** 2
        S0 = np.abs(1 / (1 - self.poles[None, :] * z[:, None])) ** 2             # F x J
        Mix = np.eye(J)[None] + sum(self.B[d][None] * (z ** (d + 1))[:, None, None] for d in range(3))
        Sxx = np.einsum('fij,fj,fkj->fik', Mix, S0, np.conj(Mix))
        k = self.kap[None, :] * z[:, None] ** self.tau[None, :]                   # F x J
        v = self.a[None, :] + k @ self.Lc.T                                       # scalp gain of s
        ones = np.ones(M)
        Syy = (np.einsum('fi,fj->fij', v, np.conj(v)) * Sss[:, None, None]
               + np.einsum('ij,fjk,lk->fil', self.Lc, Sxx, self.Lc)
               + self.sn ** 2 * np.eye(M)[None] + Srr[:, None, None] * np.outer(ones, ones)[None])
        Shh = self.g ** 2 * Sss + See + Srr + self.cref ** 2 * np.real(np.einsum('j,fjk,k->f', self.cvec, Sxx, self.cvec))
        Syh = v * (self.g * Sss)[:, None] + Srr[:, None] * ones[None, :] \
            + self.cref * np.einsum('ij,fjk,k->fi', self.Lc, Sxx, self.cvec)
        if self.g2:
            S22 = np.abs(H(self.b2)) ** 2
            Syy = Syy + S22[:, None, None] * np.outer(self.a2, self.a2)[None]
            Shh = Shh + self.g2 ** 2 * S22
            Syh = Syh + (self.g2 * S22)[:, None] * self.a2[None, :]
        Syh = Syh * (z ** (-self.h_delay))[:, None]                               # h recorded late by h_delay samples
        relay_T = (k @ self.Lc.T) * (self.g * Sss / Shh)[:, None]
        return Syy, Syh, Shh, relay_T

    # ---- time-domain simulation
    def simulate(self, N):
        wn = rng.normal(size=N)
        s = sg.lfilter(*self.bs1, wn) + sg.lfilter(*self.bs2, wn)
        e = sg.lfilter(*self.be, rng.normal(size=N))
        xi0 = np.stack([sg.lfilter([1.0], [1.0, -p], rng.normal(size=N)) for p in self.poles], 1)
        xi = xi0.copy()
        for d in range(3):
            xi[d + 1:] += xi0[:-(d + 1)] @ self.B[d].T
        xc = xi.copy()
        for j in np.where(self.kap != 0)[0]:
            t = self.tau[j]
            xc[t:, j] += self.kap[j] * s[:N - t]
        y = np.outer(s, self.a) + xc @ self.Lc.T + self.sn * rng.normal(size=(N, M))
        h = self.g * s + e
        if self.shared_ref:
            r = sg.lfilter(*self.br, rng.normal(size=N)) * self.shared_ref
            y = y + r[:, None]
            h = h + r
        if self.cref:
            h = h + self.cref * (xi @ self.cvec)
        if self.h_delay:
            h = np.r_[np.zeros(self.h_delay), h[:-self.h_delay]]
        return y, h


# ------------------------------------------------------------------ spectra and decomposition
def seg_fft(y, h):
    L = len(h) // NPS
    win = np.hanning(NPS)
    Y = np.fft.rfft(y[:L * NPS].reshape(L, NPS, -1) * win[None, :, None], axis=1)
    H = np.fft.rfft(h[:L * NPS].reshape(L, NPS) * win[None, :], axis=1)
    return Y, H


def spectra(Y, H, idx=None):
    if idx is not None:
        Y, H = Y[idx], H[idx]
    Syy = np.einsum('lfi,lfj->fij', Y, np.conj(Y)) / len(H)
    Syh = np.einsum('lfi,lf->fi', Y, np.conj(H)) / len(H)
    Shh = np.mean(np.abs(H) ** 2, 0)
    return Syy, Syh, Shh


FREQ = np.fft.rfftfreq(NPS, 1 / FS)
BM = (FREQ >= BAND[0]) & (FREQ <= BAND[1])


def prep(Syy, Syh, Shh):
    T = (Syh / Shh[:, None])[BM]
    W = np.linalg.inv(Syy[BM])
    om = Shh[BM] ** 2 / np.sum(Shh[BM])          # weights: R2 is relative to in-band depth variance
    return T, W, om


def energy(U, V, W, om):
    return float(np.sum(om * np.real(np.einsum('fi,fij,fj->f', np.conj(U), W, V))))


def decompose(T, W, om, mode="strict", basis=None, n_init=5, n_iter=300):
    """Best direct-compatible fit a q(f): a real, q >= 0 real (strict) or q complex (loose).
    Returns dict with total, dc, cert energies and the fitted transfer."""
    ReW = W.real
    WT = np.einsum('fij,fj->fi', W, T)

    def a_step(q):
        if mode == "strict":
            G = np.einsum('f,fij->ij', om * q ** 2, ReW)
            v = np.einsum('f,fi->i', om * q, WT.real)
        else:
            G = np.einsum('f,fij->ij', om * np.abs(q) ** 2, ReW)
            v = np.real(np.einsum('f,fi->i', om * np.conj(q), WT))
        if basis is not None:
            return basis @ np.linalg.solve(basis.T @ G @ basis, basis.T @ v)
        return np.linalg.solve(G, v)

    def q_step(a):
        num = np.einsum('i,fi->f', a, WT)
        den = np.einsum('i,fij,j->f', a, ReW, a)
        return np.maximum(num.real / den, 0.0) if mode == "strict" else num / den

    best = None
    inits = [np.einsum('f,fi->i', om, T.real)]
    Cov = np.real(np.einsum('f,fi,fj->ij', om, T, np.conj(T)))
    inits.append(np.linalg.eigh(Cov)[1][:, -1])
    inits += [rng.normal(size=T.shape[1]) for _ in range(n_init - 2)]
    for a in inits:
        if basis is not None:
            a = basis @ np.linalg.lstsq(basis, a, rcond=None)[0]
        for sgn in (1.0, -1.0):
            a_ = a * sgn
            for _ in range(n_iter):
                q = q_step(a_)
                if not np.any(np.abs(q) > 0):
                    break
                a_ = a_step(q)
            q = q_step(a_)
            if np.any(np.abs(q) > 0):
                a_ = a_step(q)                    # finish on an a-step: guarantees the Pythagorean split
            fit = q[:, None] * a_[None, :]
            cert = energy(T - fit, T - fit, W, om)
            if best is None or cert < best["cert"]:
                best = dict(cert=cert, dc=energy(fit, fit, W, om), fit=fit, a=a_, q=q)
    best["total"] = energy(T, T, W, om)
    return best


def decompose_subspace(T, W, om, basis):
    """Anatomical null: T(f) = B beta(f) with beta(f) real, B = deep-structure forward modes (closed form)."""
    ReW = W.real
    G = np.einsum('ai,fij,jb->fab', basis.T, ReW, basis)
    v = np.einsum('ai,fi->fa', basis.T, np.real(np.einsum('fij,fj->fi', W, T)))
    beta = np.linalg.solve(G, v[:, :, None])[:, :, 0]
    fit = beta @ basis.T
    return dict(total=energy(T, T, W, om), dc=energy(fit, fit, W, om), cert=energy(T - fit, T - fit, W, om), fit=fit)


def decompose_real_loose(T, W, om, basis=None, n_phase=360):
    """Null: T(f) = c(f) B beta(f), beta real, c(f) one unknown unit-modulus complex number per frequency
    (unknown acquisition delay / filter phase between the two recording chains). Phase found by grid search."""
    B = np.eye(T.shape[1]) if basis is None else basis
    ph = np.exp(-1j * np.linspace(0, np.pi, n_phase, endpoint=False))
    best_c, best_fit = None, None
    G = np.einsum('ai,fij,jb->fab', B.T, W.real, B)
    Ginv = np.linalg.inv(G)
    for p in ph:
        Tp = T * p
        v = np.einsum('ai,fi->fa', B.T, np.real(np.einsum('fij,fj->fi', W, Tp)))
        fit = np.einsum('fab,fb->fa', Ginv, v) @ B.T
        r = Tp - fit
        c = om * np.real(np.einsum('fi,fij,fj->f', np.conj(r), W, r))
        if best_c is None:
            best_c, best_fit = c.copy(), fit / p
        else:
            m = c < best_c
            best_c[m] = c[m]
            best_fit[m] = (fit / p)[m]
    tot = energy(T, T, W, om)
    return dict(total=tot, cert=float(best_c.sum()), dc=tot - float(best_c.sum()), fit=best_fit)


def cv_estimates(Y, H, mode="strict", basis=None):
    """Four-fold cross-validated total and incompatible energies (noise-unbiased)."""
    L = len(H)
    folds = [np.arange(i, L, 4) for i in range(4)]
    Tp, W, om = prep(*spectra(Y, H))
    Tf = [prep(*spectra(Y, H, ix))[0] for ix in folds]
    tot, cert = [], []
    for A in range(4):
        for B_ in range(A + 1, 4):
            C_, D_ = [i for i in range(4) if i not in (A, B_)]
            # metric, weights and both fits come only from the two folds that are NOT being scored,
            # so every factor in the bilinear form is independent of the two scored transfer estimates
            _, Wm, omm = prep(*spectra(Y, H, np.r_[folds[C_], folds[D_]]))
            fC = decompose(Tf[C_], Wm, omm, mode, basis, n_init=3, n_iter=150)["fit"]
            fD = decompose(Tf[D_], Wm, omm, mode, basis, n_init=3, n_iter=150)["fit"]
            tot.append(energy(Tf[A], Tf[B_], Wm, omm))
            cert.append(0.5 * (energy(Tf[A] - fC, Tf[B_] - fD, Wm, omm)
                               + energy(Tf[A] - fD, Tf[B_] - fC, Wm, omm)))
    plug = decompose(Tp, W, om, mode, basis)
    return dict(total_cv=np.mean(tot), cert_cv=np.mean(cert), total_plug=plug["total"], cert_plug=plug["cert"])


def decompose_subspace_complex(T, W, om, basis):
    """Anatomy-only null: T(f) = B beta(f) with beta(f) COMPLEX (deep sources may lag one another and the
    two recording chains may differ by any common phase). Complex weighted least squares per frequency."""
    G = np.einsum('ai,fij,jb->fab', basis.T, W, basis)
    v = np.einsum('ai,fij,fj->fa', basis.T, W, T)
    beta = np.linalg.solve(G, v[:, :, None])[:, :, 0]
    fit = beta @ basis.T
    return dict(total=energy(T, T, W, om), dc=energy(fit, fit, W, om), cert=energy(T - fit, T - fit, W, om), fit=fit)


def cv_projection(Y, H, basis):
    """Cross-validated incompatible component for the projection nulls (real-transfer null: basis = identity;
    anatomical null: basis = deep forward modes). Same four-fold bilinear construction as cv_estimates."""
    L = len(H)
    folds = [np.arange(i, L, 4) for i in range(4)]
    Tf = [prep(*spectra(Y, H, ix))[0] for ix in folds]
    tot, cert = [], []
    for A in range(4):
        for B_ in range(A + 1, 4):
            C_, D_ = [i for i in range(4) if i not in (A, B_)]
            _, Wm, omm = prep(*spectra(Y, H, np.r_[folds[C_], folds[D_]]))
            fC = decompose_subspace(Tf[C_], Wm, omm, basis)["fit"]
            fD = decompose_subspace(Tf[D_], Wm, omm, basis)["fit"]
            tot.append(energy(Tf[A], Tf[B_], Wm, omm))
            cert.append(0.5 * (energy(Tf[A] - fC, Tf[B_] - fD, Wm, omm) + energy(Tf[A] - fD, Tf[B_] - fC, Wm, omm)))
    return dict(total_cv=np.mean(tot), cert_cv=np.mean(cert))


def main():
    # ---------------- T1 Pythagorean split is exact for arbitrary inputs
    F_ = 40
    worst = 0
    for mode in ("strict", "loose"):
        for _ in range(5):
            T = rng.normal(size=(F_, M)) + 1j * rng.normal(size=(F_, M))
            Aq = rng.normal(size=(F_, M, M)) + 1j * rng.normal(size=(F_, M, M))
            W = np.einsum('fij,fkj->fik', Aq, np.conj(Aq)) + np.eye(M)[None]
            om = rng.uniform(0.1, 1, F_)
            d = decompose(T, W, om, mode)
            worst = max(worst, abs(d["total"] - d["dc"] - d["cert"]) / d["total"])
    report("T1 exact split  R2_total = R2_direct-compatible + R2_incompatible  (random complex inputs, both null classes)", worst < 1e-9,
           f"max relative violation = {worst:.1e}")

    # ---------------- T2 null characterisation with exact population spectra
    m0 = Model(relay=False)
    d0 = decompose(*prep(*m0.population(FREQ)[:3]), "strict")
    report("T2 pure volume conduction (coloured, lagged, independent cortical background) lies in the null set", d0["cert"] / d0["total"] < 1e-8,
           f"population: total R2 = {d0['total']:.4f}, incompatible share = {d0['cert'] / d0['total']:.1e}")

    # ---------------- T3 relay produces incompatibility bounded by the relay component
    m1 = Model(relay=True)
    Syy, Syh, Shh, relT = m1.population(FREQ)
    T, W, om = prep(Syy, Syh, Shh)
    d1 = decompose(T, W, om, "strict")
    true_relay = energy(relT[BM], relT[BM], W, om)
    report("T3 relayed coupling (15-40 ms delays) gives incompatibility; incompatible component <= estimator variance carried by the true relay transfer",
           d1["cert"] > 0.01 and d1["cert"] <= true_relay * (1 + 1e-9),
           f"total R2 = {d1['total']:.3f}; direct-compatible {d1['dc']:.3f}; incompatible {d1['cert']:.3f} <= true-relay component {true_relay:.3f} "
           f"(pure-direct model would give {d0['total']:.3f})")

    # ---------------- T4 blind spot: zero-lag relay with fixed topography; anatomy restores the bound
    m2 = Model(relay=True, zero_lag=True)
    Syy2, Syh2, Shh2, relT2 = m2.population(FREQ)
    T2, W2, om2 = prep(Syy2, Syh2, Shh2)
    d2 = decompose(T2, W2, om2, "strict")
    gb = np.random.default_rng(11)
    basis = np.c_[m2.a, gb.normal(size=(M, 2))]                 # 3 "hippocampal" forward modes containing the true one
    d2b = decompose(T2, W2, om2, "strict", basis=basis)
    report("T4a STRESS documented blind spot: instantaneous relay with a fixed topography is not detectable by timing constraints",
           d2["cert"] / d2["total"] < 1e-6,
           f"total R2 {d2['total']:.3f} (direct-only would be {d0['total']:.3f}); timing-only incompatible component {d2['cert']:.1e}")
    report("T4b anatomy-restricted null (direct gain confined to hippocampal forward modes) recovers incompatibility there",
           d2b["cert"] > 0.2 * d2b["total"],
           f"anatomy-restricted incompatible component {d2b['cert']:.3f} of total {d2b['total']:.3f}")

    # ---------------- T5 reference contamination
    m3 = Model(relay=False, shared_ref=3.0)
    T3, W3, om3 = prep(*m3.population(FREQ)[:3])
    d3 = decompose(T3, W3, om3, "strict")
    P = np.eye(M) - np.ones((M, M)) / M
    Syy3, Syh3, Shh3, _ = m3.population(FREQ)
    Ur = np.linalg.svd(P)[0][:, :M - 1]                        # average reference = project out the constant vector
    Ta, Wa, oma = prep(np.einsum('ai,fij,bj->fab', Ur.T, Syy3, Ur.T), Syh3 @ Ur, Shh3)
    d3a = decompose(Ta, Wa, oma, "strict")
    report("T5a STRESS a reference shared by scalp and depth creates a spurious relay attribution (no relay present)",
           d3["cert"] / d3["total"] > 0.02, f"spurious incompatible share = {d3['cert'] / d3['total']:.3f}")
    report("T5b FIX average-referencing the scalp removes it exactly", d3a["cert"] / d3a["total"] < 1e-8,
           f"incompatible share after re-referencing = {d3a['cert'] / d3a['total']:.1e}")
    m4 = Model(relay=False, ieeg_ref_cortical=2.0)
    T4, W4, om4 = prep(*m4.population(FREQ)[:3])
    d4 = decompose(T4, W4, om4, "strict")
    report("T5c STRESS a depth reference that picks up cortical activity also creates a spurious incompatibility -> bipolar depth derivation is mandatory",
           d4["cert"] / d4["total"] > 0.02, f"spurious incompatible share = {d4['cert'] / d4['total']:.3f}")

    # ---------------- T6 acquisition delay between systems
    m5 = Model(relay=False, h_delay=2)
    T5, W5, om5 = prep(*m5.population(FREQ)[:3])
    d5s, d5l = decompose(T5, W5, om5, "strict"), decompose(T5, W5, om5, "loose")
    Tl, Wl, oml = T, W, om
    d1l = decompose(Tl, Wl, oml, "loose")
    report("T6a STRESS a 10 ms acquisition delay between depth and scalp breaks the strict null (spurious incompatibility)",
           d5s["cert"] / d5s["total"] > 0.05, f"strict false share = {d5s['cert'] / d5s['total']:.3f}")
    report("T6b FIX the loose null (common complex gain per frequency) is exactly invariant to it and still detects multi-delay relay",
           d5l["cert"] / d5l["total"] < 1e-8 and d1l["cert"] > 0.5 * d1["cert"],
           f"loose share under delay-only = {d5l['cert'] / d5l['total']:.1e}; loose incompatible component for the relay model = {d1l['cert']:.3f} (strict {d1['cert']:.3f})")

    # ---------------- T10 several volume-conducted deep sources seen by one depth contact
    m6 = Model(relay=False, second_direct=0.04)
    T6_, W6, om6 = prep(*m6.population(FREQ)[:3])
    d6 = decompose(T6_, W6, om6, "strict")
    B6 = np.c_[m6.a, m6.a2, np.random.default_rng(5).normal(size=M)]
    d6s = decompose_subspace(T6_, W6, om6, B6)
    report("T10a STRESS two volume-conducted deep sources with different spectra break the rank-one null (spurious incompatibility, no relay)",
           d6["cert"] / d6["total"] > 0.02, f"rank-one false share = {d6['cert'] / d6['total']:.3f}")
    report("T10b FIX anatomical subspace null (real combination of deep forward modes per frequency) absorbs any number of them",
           d6s["cert"] / d6s["total"] < 1e-8 and abs(d6s["total"] - d6s["dc"] - d6s["cert"]) < 1e-12,
           f"subspace-null share = {d6s['cert'] / d6s['total']:.1e}; split exact to {abs(d6s['total'] - d6s['dc'] - d6s['cert']):.1e}")
    m7 = Model(relay=True, second_direct=0.04)
    T7_, W7, om7 = prep(*m7.population(FREQ)[:3])
    d7s = decompose_subspace(T7_, W7, om7, np.c_[m7.a, m7.a2, np.random.default_rng(5).normal(size=M)])
    report("T10c the subspace null still detects delayed relay when both deep sources and a relay are present", d7s["cert"] > 0.01,
           f"total {d7s['total']:.3f}, deep-compatible {d7s['dc']:.3f}, incompatible {d7s['cert']:.3f}")

    # ---------------- T11 assumption-light "real-transfer" null (basis = all real topographies)
    I_ = np.eye(M)
    r_two = decompose_subspace(T6_, W6, om6, I_)                      # two direct sources, no relay
    r_rel = decompose_subspace(T, W, om, I_)                          # delayed relay
    r_zero = decompose_subspace(T2, W2, om2, I_)                      # zero-lag relay
    report("T11a real-transfer null: any number of volume-conducted sources gives zero; delayed relay is detected; zero-lag relay is not",
           r_two["cert"] / r_two["total"] < 1e-8 and r_rel["cert"] > 0.005 and r_zero["cert"] / r_zero["total"] < 1e-8,
           f"two direct sources {r_two['cert'] / r_two['total']:.1e}; delayed relay {r_rel['cert']:.3f} of {r_rel['total']:.3f}; zero-lag relay {r_zero['cert'] / r_zero['total']:.1e}")
    ok_nest = r_rel["cert"] <= d1["cert"] + 1e-12 and d1l["cert"] <= d1["cert"] + 1e-9
    report("T11b nesting: a larger null set never gives a larger incompatible component (real <= rank-one strict; rank-one loose <= rank-one strict)", ok_nest,
           f"real {r_rel['cert']:.4f} <= rank-one strict {d1['cert']:.4f}; rank-one loose {d1l['cert']:.4f}")
    m8 = Model(relay=False, second_direct=0.04, h_delay=2)            # two direct sources AND a 10 ms acquisition delay
    T8_, W8, om8 = prep(*m8.population(FREQ)[:3])
    l8 = decompose_real_loose(T8_, W8, om8)
    s8 = decompose_subspace(T8_, W8, om8, I_)
    lrel = decompose_real_loose(T, W, om)
    report("T11c loose real null (one unknown phase per frequency) is immune to acquisition delay with several direct sources, and still detects multi-delay relay",
           l8["cert"] / l8["total"] < 1e-3 and s8["cert"] / s8["total"] > 0.05 and lrel["cert"] > 0.3 * r_rel["cert"],
           f"delay + two direct sources: loose {l8['cert'] / l8['total']:.1e}, strict-real false share {s8['cert'] / s8['total']:.3f}; relay model: loose {lrel['cert']:.4f} vs strict-real {r_rel['cert']:.4f}")

    # ---------------- T13 anatomy-only null with complex coefficients (deep sources that lag one another)
    wv = 2 * np.pi * FREQ[BM] / FS
    q1 = np.abs(T6_ @ m6.a) / (m6.a @ m6.a)                           # any positive spectral profiles will do
    q2 = q1[::-1].copy()
    T_lag = np.outer(q1, m6.a) + np.outer(q2 * np.exp(-1j * wv * 6), m6.a2)   # second deep source lags by 30 ms
    B13 = np.c_[m6.a, m6.a2, np.random.default_rng(5).normal(size=M)]
    c_real = decompose_subspace(T_lag, W6, om6, np.eye(M))
    c_loose = decompose_real_loose(T_lag, W6, om6)
    c_cplx = decompose_subspace_complex(T_lag, W6, om6, B13)
    c_cplx_delay = decompose_subspace_complex(T_lag * np.exp(1j * wv * 2)[:, None], W6, om6, B13)
    relT_b = relT[BM] * (np.linalg.norm(T_lag) / np.linalg.norm(relT[BM]))    # add a relay of comparable size
    c_rel = decompose_subspace_complex(T_lag + relT_b, W6, om6, B13)
    report("T13a STRESS deep sources that lag one another (e.g. a travelling wave inside the structure) give a spurious incompatibility under both timing nulls",
           c_real["cert"] / c_real["total"] > 0.01 and c_loose["cert"] / c_loose["total"] > 0.003,
           f"no relay present: real-transfer null false share = {c_real['cert'] / c_real['total']:.3f}, loose real null = {c_loose['cert'] / c_loose['total']:.3f}")
    report("T13b anatomy-only null (complex combination of deep forward modes) is exactly immune to that and to acquisition delay",
           c_cplx["cert"] / c_cplx["total"] < 1e-8 and c_cplx_delay["cert"] / c_cplx_delay["total"] < 1e-8
           and abs(c_cplx["total"] - c_cplx["dc"] - c_cplx["cert"]) < 1e-9 * c_cplx["total"],
           f"share {c_cplx['cert'] / c_cplx['total']:.1e}; with a 10 ms delay {c_cplx_delay['cert'] / c_cplx_delay['total']:.1e}; split exact")
    report("T13c the anatomy-only null still detects a relay whose scalp pattern leaves the deep forward subspace",
           c_rel["cert"] / c_rel["total"] > 0.05, f"incompatible share = {c_rel['cert'] / c_rel['total']:.3f}")

    # ---------------- T7 finite-sample behaviour: plug-in is biased, cross-validated estimator is not
    N = int(FS) * 1600
    out = {"H0": [], "relay": []}
    outp = {"H0": [], "relay": []}
    for name, mod in (("H0", m0), ("relay", m1)):
        for _ in range(10):
            y, h = mod.simulate(N)
            Yf_, Hf_ = seg_fft(y, h)
            out[name].append(cv_estimates(Yf_, Hf_))
            outp[name].append(cv_projection(Yf_, Hf_, np.eye(M))["cert_cv"])
    p0, p1 = np.array(outp["H0"]), np.array(outp["relay"])
    sep = p0.std(ddof=1) / np.sqrt(len(p0))
    report("T12 cross-validated incompatible component for the real-transfer (projection) null: centred on zero under the null, matches population under relay",
           abs(p0.mean()) < 3 * sep + 2e-4 and abs(p1.mean() - r_rel["cert"]) < 0.2 * r_rel["cert"] and p1.min() > p0.max(),
           f"H0: {p0.mean():+.5f} +- {sep:.5f}; relay: {p1.mean():.4f} +- {p1.std(ddof=1):.4f} vs population {r_rel['cert']:.4f}")
    g = lambda nm, k: np.array([o[k] for o in out[nm]])
    h0_cv, h0_pl = g("H0", "cert_cv"), g("H0", "cert_plug")
    se = h0_cv.std(ddof=1) / np.sqrt(len(h0_cv))
    report("T7a under the null the plug-in incompatible component is biased upward; the 4-fold cross-validated one is centred on zero",
           abs(h0_cv.mean()) < 3 * se + 1e-4 and h0_pl.mean() > 5 * abs(h0_cv.mean()),
           f"H0 (1600 s, 19 channels): plug-in {h0_pl.mean():.4f}, cross-validated {h0_cv.mean():+.5f} +- {se:.5f}; total R2 {g('H0', 'total_cv').mean():.3f}")
    r_cv, r_tot = g("relay", "cert_cv"), g("relay", "total_cv")
    pow_ = np.mean(r_cv > h0_cv.max())
    report("T7b relay model: cross-validated estimates match the population values; every run exceeds every null run",
           abs(r_cv.mean() - d1["cert"]) < 0.2 * d1["cert"] and abs(r_tot.mean() - d1["total"]) < 0.1 * d1["total"] and pow_ == 1.0,
           f"relay incompatibility: CV {r_cv.mean():.3f} +- {r_cv.std(ddof=1):.3f} vs population {d1['cert']:.3f}; total: CV {r_tot.mean():.3f} vs population {d1['total']:.3f}")

    # ---------------- T8 multiple-coherence bias M/L
    Lseg = 200
    vals = []
    for _ in range(20):
        Yn = rng.normal(size=(Lseg, 1, M)) + 1j * rng.normal(size=(Lseg, 1, M))
        Hn = rng.normal(size=(Lseg, 1)) + 1j * rng.normal(size=(Lseg, 1))
        Syy_, Syh_, Shh_ = spectra(Yn, Hn)
        vals.append(np.real(np.conj(Syh_[0]) @ np.linalg.solve(Syy_[0], Syh_[0])) / Shh_[0])
    report("T8 multiple coherence of independent signals is biased to M/L (plug-in totals must not be used)",
           abs(np.mean(vals) - M / Lseg) < 0.01, f"mean = {np.mean(vals):.4f}, M/L = {M / Lseg:.4f}")

    # ---------------- T9 dose-response: incompatible component grows with relay strength, is zero without it
    certs = []
    for sc in (0.0, 0.005, 0.01, 0.02, 0.04):
        mm = Model(relay=True, relay_scale=sc)
        dd = decompose(*prep(*mm.population(FREQ)[:3]), "strict")
        certs.append(dd["cert"])
    report("T9 incompatible component is monotone in relay strength and vanishes at zero strength", certs[0] < 1e-8 and all(np.diff(certs) > 0),
           "relay scale 0, 0.005, 0.01, 0.02, 0.04 -> " + ", ".join(f"{c:.4f}" for c in certs))


if __name__ == "__main__":
    main()
    nfail = sum(l.startswith("[FAIL]") for l in LINES)
    print(f"\nSUMMARY: {len(LINES) - nfail} passed, {nfail} failed")
