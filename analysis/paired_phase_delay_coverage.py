"""Non-overlapping 100-cohort confidence-interval coverage and paired phase-plus-delay benchmark.

Simulates 1,400 independent draws partitioned into 100 non-overlapping 14-patient cohorts
(zero draw reuse) to isolate estimator bias from finite-N percentile-bootstrap undercoverage
and evaluate paired constant-phase (phi_0=24 deg) plus small-delay (tau_0=3.5 ms) contrasts.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from recoverability.crossval import compute_debiased_metric, cross_spectra_from_tapers, make_folds
from recoverability.nulls import fit_smooth_delay_params, project_NAT, project_NT_smooth_delay
from recoverability.spectra import multitaper_fft


def fit_nt0_phi0_np(Syh: np.ndarray, W: np.ndarray, inv_sh2: float) -> float:
    Wr = np.real(W)
    z = np.einsum("fij,fj->fi", W, Syh)
    zr, zi = np.real(z), np.imag(z)
    Gr = np.linalg.solve(Wr, zr[..., None])[..., 0]
    Gi = np.linalg.solve(Wr, zi[..., None])[..., 0]
    M11 = float(inv_sh2 * np.sum(np.sum(zr * Gr, axis=1)))
    M22 = float(inv_sh2 * np.sum(np.sum(zi * Gi, axis=1)))
    M12 = float(inv_sh2 * np.sum(np.sum(zr * Gi, axis=1)))
    return float((0.5 * np.arctan2(2.0 * M12, M11 - M22)) % np.pi)


def make_system():
    rng_sys = np.random.default_rng(20261229)
    fs, n_t, L, d = 200.0, 400, 128, 18
    Q, _ = np.linalg.qr(rng_sys.normal(size=(d, d)))
    Sigma_bg = (Q * np.geomspace(45.0, 0.09, d)) @ Q.T
    L_bg = np.linalg.cholesky(Sigma_bg)
    inv_S = np.linalg.inv(Sigma_bg)

    v1 = Q[:, 3] + 0.5 * Q[:, 6]
    v1 = v1 / np.sqrt(v1 @ inv_S @ v1)
    v2 = Q[:, 4] + 0.5 * Q[:, 7]
    v2 = v2 - (v1 @ inv_S @ v2) * v1
    v2 = v2 / np.sqrt(v2 @ inv_S @ v2)

    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)
    fb_r = rfreqs[bm_r]
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2) + 2.0 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2)
    sigma_nu2 = 0.05
    return {
        "fs": fs, "n_t": n_t, "L": L, "d": d,
        "Sigma_bg": Sigma_bg, "L_bg": L_bg, "v1": v1, "v2": v2,
        "rfreqs": rfreqs, "bm_r": bm_r, "fb_r": fb_r,
        "p_sig": p_sig, "p_bg": p_bg, "sigma_nu2": sigma_nu2,
    }


def pop_truth_scenario(sys_p: dict, c1: float, c2: float, phi0_rad: float, tau0_s: float) -> dict[str, float]:
    bm_r = sys_p["bm_r"]
    fb_r = sys_p["fb_r"]
    p_sig = sys_p["p_sig"]
    p_bg = sys_p["p_bg"]
    sigma_nu2 = sys_p["sigma_nu2"]
    v1, v2, Sigma_bg = sys_p["v1"], sys_p["v2"], sys_p["Sigma_bg"]

    S_hh = p_sig[bm_r] + sigma_nu2 * p_bg[bm_r]
    inv_sh2 = 1.0 / float(np.sum(S_hh))
    K1 = np.exp(1j * (phi0_rad - 2.0 * np.pi * fb_r * tau0_s))
    K2 = (-1j) * np.ones_like(fb_r, dtype=np.complex128)
    F_vec = c1 * K1[:, None] * v1[None, :] + c2 * K2[:, None] * v2[None, :]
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
    return {
        "total": r2_tot,
        "NT": r2_nt,
        "NT0": r2_nt0,
        "NT_tau": r2_ntt,
        "ratio_NT": r2_nt / r2_tot,
        "ratio_NT0": r2_nt0 / r2_tot,
        "ratio_NT_tau": r2_ntt / r2_tot,
        "drop_phi0": r2_nt - r2_nt0,
        "drop_tau": r2_nt0 - r2_ntt,
        "share_drop_phi0": (r2_nt - r2_nt0) / max(r2_nt - r2_ntt, 1e-12),
        "ratio_drop_phi0": (r2_nt - r2_nt0) / r2_tot,
        "ratio_drop_tau": (r2_nt0 - r2_ntt) / r2_tot,
    }


def solve_c1_c2(sys_p: dict, target_tot: float, target_ntt_share: float, phi0_rad: float, tau0_s: float):
    def obj(x):
        c1, c2 = abs(x[0]), abs(x[1])
        tr = pop_truth_scenario(sys_p, c1, c2, phi0_rad, tau0_s)
        sh = tr["NT_tau"] / max(tr["total"], 1e-12)
        return ((tr["total"] - target_tot) / target_tot) ** 2 + ((sh - target_ntt_share) / max(target_ntt_share, 0.05)) ** 2

    res = minimize(obj, [0.30, 0.19], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10})
    c1, c2 = abs(float(res.x[0])), abs(float(res.x[1]))
    return c1, c2, pop_truth_scenario(sys_p, c1, c2, phi0_rad, tau0_s)


def _eval_batch(args):
    c1, c2, phi0_rad, tau0_s, seeds = args
    sys_p = make_system()
    fs, n_t, L, d = sys_p["fs"], sys_p["n_t"], sys_p["L"], sys_p["d"]
    rfreqs, p_sig, p_bg, sigma_nu2 = sys_p["rfreqs"], sys_p["p_sig"], sys_p["p_bg"], sys_p["sigma_nu2"]
    L_bg, v1, v2 = sys_p["L_bg"], sys_p["v1"], sys_p["v2"]

    K1_full = np.exp(1j * (phi0_rad - 2.0 * np.pi * rfreqs * tau0_s))
    K1_full[0] = 1.0
    K2_full = (-1j) * np.ones_like(rfreqs, dtype=np.complex128)
    K2_full[0] = 0.0
    folds = make_folds(L, 4, mode="contiguous")
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]

    out = []
    for sd in seeds:
        rg = np.random.default_rng(sd)
        z1 = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * p_sig[None, :])
        z1[:, 0] = 0.0
        z_nu = (rg.normal(size=(L, len(rfreqs))) + 1j * rg.normal(size=(L, len(rfreqs)))) * np.sqrt(0.5 * sigma_nu2 * p_bg[None, :])
        z_nu[:, 0] = 0.0
        h_t = np.fft.irfft(z1 + z_nu, n=n_t, axis=1)
        z_bg = (rg.normal(size=(L, len(rfreqs), d)) + 1j * rg.normal(size=(L, len(rfreqs), d))) * np.sqrt(0.5 * p_bg[None, :, None])
        z_bg[:, 0, :] = 0.0
        z_bg = np.einsum("lfi,ji->lfj", z_bg, L_bg)
        y_f = c1 * (z1 * K1_full[None, :])[:, :, None] * v1[None, None, :] + c2 * (z1 * K2_full[None, :])[:, :, None] * v2[None, None, :] + z_bg
        y_t = np.fft.irfft(y_f, n=n_t, axis=1)

        Yt, Ht, fq = multitaper_fft(y_t, h_t, fs, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]

        tot_acc = nt_acc = nt0_acc = ntt_acc = 0.0
        for a_i, b_i in pairs:
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, Syh_cd, Shh_cd, k_eff = cross_spectra_from_tapers(Yb, Hb, cd)
            W_cd, _, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=None)
            _, SA, _, _ = cross_spectra_from_tapers(Yb, Hb, folds[a_i])
            _, SB, _, _ = cross_spectra_from_tapers(Yb, Hb, folds[b_i])
            inv_sh2 = 1.0 / max(float(np.sum(Shh_cd)), 1e-30)

            tot_acc += float(inv_sh2 * np.sum(np.real(np.einsum("fi,fij,fj->f", np.conj(SA), W_cd, SB))))

            PA = project_NAT(SA, W_cd, basis=None)
            PB = project_NAT(SB, W_cd, basis=None)
            nt_acc += float(inv_sh2 * np.sum(np.real(np.einsum("fi,fij,fj->f", np.conj(SA - PA), W_cd, SB - PB))))

            phi0_hat = fit_nt0_phi0_np(Syh_cd, W_cd, inv_sh2)
            PA0 = project_NT_smooth_delay(SA, W_cd, fb, 0.0, phi0_hat, basis=None)
            PB0 = project_NT_smooth_delay(SB, W_cd, fb, 0.0, phi0_hat, basis=None)
            nt0_acc += float(inv_sh2 * np.sum(np.real(np.einsum("fi,fij,fj->f", np.conj(SA - PA0), W_cd, SB - PB0))))

            tau_hat, phi_hat = fit_smooth_delay_params(Syh_cd, W_cd, fb, tau_max_s=0.050)
            PAt = project_NT_smooth_delay(SA, W_cd, fb, tau_hat, phi_hat, basis=None)
            PBt = project_NT_smooth_delay(SB, W_cd, fb, tau_hat, phi_hat, basis=None)
            ntt_acc += float(inv_sh2 * np.sum(np.real(np.einsum("fi,fij,fj->f", np.conj(SA - PAt), W_cd, SB - PBt))))

        out.append((tot_acc / 6.0, nt_acc / 6.0, nt0_acc / 6.0, ntt_acc / 6.0))
    return out


def analyze_scenario(name: str, c1: float, c2: float, phi0_deg: float, tau0_ms: float, n_cohorts: int = 100, cohort_size: int = 14, seed_base: int = 800000) -> dict:
    t0 = time.time()
    sys_p = make_system()
    phi0_rad = np.deg2rad(phi0_deg)
    tau0_s = tau0_ms / 1000.0
    truth = pop_truth_scenario(sys_p, c1, c2, phi0_rad, tau0_s)

    n_total = n_cohorts * cohort_size
    n_workers = min(8, os.cpu_count() or 4)
    all_seeds = [seed_base + i for i in range(n_total)]
    chunks = [all_seeds[i::n_workers] for i in range(n_workers)]
    tasks = [(c1, c2, phi0_rad, tau0_s, ch) for ch in chunks]

    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_eval_batch, tasks):
            rows.extend(res)
    arr = np.array(rows)  # shape (n_total, 4): tot, nt, nt0, ntt
    tot, nt, nt0, ntt = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    d_phi0 = nt - nt0
    d_tau = nt0 - ntt

    def _s(x, tv):
        return {
            "truth_pct": round(100.0 * tv, 3),
            "mean_pct": round(100.0 * float(np.mean(x)), 3),
            "se_pct": round(100.0 * float(np.std(x, ddof=1) / np.sqrt(len(x))), 4),
            "sd_pct": round(100.0 * float(np.std(x, ddof=1)), 3),
            "bias_pct": round(100.0 * float(np.mean(x) - tv), 3),
            "rmse_pct": round(100.0 * float(np.sqrt(np.mean((x - tv) ** 2))), 3),
        }

    # Finite-sample estimator expectations (ratio of expectations across all 1,400 draws)
    est_means = {
        "total": float(np.mean(tot)),
        "NT": float(np.mean(nt)),
        "NT0": float(np.mean(nt0)),
        "NT_tau": float(np.mean(ntt)),
        "ratio_NT_tau": float(np.mean(ntt) / np.mean(tot)),
        "drop_phi0": float(np.mean(d_phi0)),
        "drop_tau": float(np.mean(d_tau)),
        "ratio_drop_phi0": float(np.mean(d_phi0) / np.mean(tot)),
        "ratio_drop_tau": float(np.mean(d_tau) / np.mean(tot)),
        "share_drop_phi0": float(np.mean(d_phi0) / max(np.mean(nt - ntt), 1e-12)),
    }

    # Partition into n_cohorts COMPLETELY NON-OVERLAPPING 14-patient cohorts (ZERO reuse!)
    rng_b = np.random.default_rng(seed_base + 99999)
    n_boot = 2000
    cov_truth = {k: 0 for k in ["NT_tau", "ratio_NT_tau", "drop_phi0", "drop_tau", "ratio_drop_phi0", "ratio_drop_tau", "share_drop_phi0"]}
    cov_estmean = {k: 0 for k in cov_truth}

    for c_idx in range(n_cohorts):
        sl = slice(c_idx * cohort_size, (c_idx + 1) * cohort_size)
        tt, n1, n0, n2 = tot[sl], nt[sl], nt0[sl], ntt[sl]
        bix = rng_b.integers(0, cohort_size, size=(n_boot, cohort_size))
        b_tot = tt[bix].mean(axis=1)
        b_nt = n1[bix].mean(axis=1)
        b_nt0 = n0[bix].mean(axis=1)
        b_ntt = n2[bix].mean(axis=1)

        boots = {
            "NT_tau": b_ntt,
            "ratio_NT_tau": b_ntt / b_tot,
            "drop_phi0": b_nt - b_nt0,
            "drop_tau": b_nt0 - b_ntt,
            "ratio_drop_phi0": (b_nt - b_nt0) / b_tot,
            "ratio_drop_tau": (b_nt0 - b_ntt) / b_tot,
            "share_drop_phi0": (b_nt - b_nt0) / np.where(np.abs(b_nt - b_ntt) > 1e-12, b_nt - b_ntt, np.nan),
        }
        for k, bvals in boots.items():
            lo, hi = float(np.nanquantile(bvals, 0.025)), float(np.nanquantile(bvals, 0.975))
            if lo <= truth[k] <= hi:
                cov_truth[k] += 1
            if lo <= est_means[k] <= hi:
                cov_estmean[k] += 1

    res = {
        "scenario": name,
        "elapsed_s": round(time.time() - t0, 1),
        "params": {"c1": round(c1, 5), "c2": round(c2, 5), "phi0_deg": phi0_deg, "tau0_ms": tau0_ms},
        "n_independent_draws": n_total,
        "n_nonoverlapping_cohorts": n_cohorts,
        "cohort_size": cohort_size,
        "truth_pct": {k: round(100.0 * v, 3) for k, v in truth.items()},
        "est": {
            "total": _s(tot, truth["total"]),
            "NT": _s(nt, truth["NT"]),
            "NT0": _s(nt0, truth["NT0"]),
            "NT_tau": _s(ntt, truth["NT_tau"]),
            "drop_phi0": _s(d_phi0, truth["drop_phi0"]),
            "drop_tau": _s(d_tau, truth["drop_tau"]),
        },
        "pooled_ratio_estimates_pct": {
            "ratio_NT_tau": round(100.0 * est_means["ratio_NT_tau"], 2),
            "ratio_drop_phi0": round(100.0 * est_means["ratio_drop_phi0"], 2),
            "ratio_drop_tau": round(100.0 * est_means["ratio_drop_tau"], 2),
            "share_drop_phi0": round(100.0 * est_means["share_drop_phi0"], 2),
        },
        "nonoverlapping_ci95_coverage_of_population_truth": {k: round(v / n_cohorts, 3) for k, v in cov_truth.items()},
        "nonoverlapping_ci95_coverage_of_estimator_mean": {k: round(v / n_cohorts, 3) for k, v in cov_estmean.items()},
    }
    print(f"\n=== {name} ({res['elapsed_s']}s, {n_total} indep. draws = {n_cohorts} non-overlapping cohorts of {cohort_size}) ===", flush=True)
    print(f"  Truth (%): tot={res['truth_pct']['total']:.2f}, NT={res['truth_pct']['NT']:.2f}, NT0={res['truth_pct']['NT0']:.2f}, NTt={res['truth_pct']['NT_tau']:.2f} | drop_phi0={res['truth_pct']['drop_phi0']:.3f}, drop_tau={res['truth_pct']['drop_tau']:.3f}, share_phi0={res['truth_pct']['share_drop_phi0']:.1f}%", flush=True)
    print(f"  Est   (%): tot={res['est']['total']['mean_pct']:.2f}, NT={res['est']['NT']['mean_pct']:.2f}, NT0={res['est']['NT0']['mean_pct']:.2f}, NTt={res['est']['NT_tau']['mean_pct']:.2f} | drop_phi0={res['est']['drop_phi0']['mean_pct']:.3f} (RMSE {res['est']['drop_phi0']['rmse_pct']:.3f}), drop_tau={res['est']['drop_tau']['mean_pct']:.3f} (RMSE {res['est']['drop_tau']['rmse_pct']:.3f}), share_phi0={res['pooled_ratio_estimates_pct']['share_drop_phi0']:.1f}%", flush=True)
    print(f"  Cov (truth)   : {res['nonoverlapping_ci95_coverage_of_population_truth']}", flush=True)
    print(f"  Cov (est_mean): {res['nonoverlapping_ci95_coverage_of_estimator_mean']}", flush=True)
    return res


def main():
    sys_p = make_system()
    # Scenario A: Human-WM-matched constant phase (phi0=24 deg) + small delay (tau0=3.5 ms) + irreducible quadrature (~29% share)
    c1_a, c2_a, tr_a = solve_c1_c2(sys_p, target_tot=0.10, target_ntt_share=0.29, phi0_rad=np.deg2rad(24.0), tau0_s=0.0035)
    c1_b, c2_b, tr_b = solve_c1_c2(sys_p, target_tot=0.10, target_ntt_share=0.30, phi0_rad=0.0, tau0_s=0.0)

    out_a = analyze_scenario("constant_phase_24deg_plus_3p5ms_delay", c1_a, c2_a, 24.0, 3.5, n_cohorts=100, cohort_size=14, seed_base=810000)
    out_b = analyze_scenario("matched_baseline_0deg_0ms_30pct", c1_b, c2_b, 0.0, 0.0, n_cohorts=100, cohort_size=14, seed_base=820000)

    out_path = ROOT / "results" / "derived" / "paired_phase_delay_coverage.json"
    out_path.write_text(json.dumps({"paired_phase_delay": out_a, "baseline_coverage_audit": out_b}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
