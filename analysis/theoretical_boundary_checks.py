"""Numerical verification of theoretical results and exact sign-flip p-values.

Verifies the finite-dimensional isotropic Wishart phase-cone curvature formula across
500,000 Monte Carlo draws (d in {2, 8, 18, 22, 64, 256}), tests the conic spatial
statistic across partially saturated boundary fractions (0%-100% tight bins), and
computes exact sign-flip p-values across human cohorts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]


def run_exp_c_partial_boundary() -> dict:
    """Theorem 5 lambda_max^-1 conic statistic Delta_{A,eta} on partially saturated boundaries."""
    t0 = time.time()
    rng = np.random.default_rng(20261230)
    d = 18
    r = 4
    F = 40
    K_cd = 256
    K_ab = 128
    n_reps = 500

    # Orthonormal basis B in R^{d x r} and realistic ill-conditioned background (kappa = 200)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    B = Q[:, :r]
    B_perp = Q[:, r:]
    u_par = B[:, 0]
    u_perp = B_perp[:, 0]
    eigs_bg = np.geomspace(1.0, 1.0 / 200.0, d)  # lambda_max = 1.0, kappa = 200
    Sigma_bg = (Q * eigs_bg) @ Q.T
    L_bg = np.linalg.cholesky(Sigma_bg)

    regimes = {}
    for rname, eta, amp_scale in [("wm_scale_eta0255_k200", float(np.sqrt(0.065)), 0.35), ("high_snr_eta0255_k200", float(np.sqrt(0.065)), 0.75)]:
        eta2 = eta ** 2
        results = []
        for sat_frac in [0.0, 0.25, 0.50, 0.75, 1.0]:
            n_sat = int(round(sat_frac * F))
            # On n_sat bins: ||S_perp||_2 = eta ||S_par||_2 (tight on boundary); remaining bins: 0 (strictly interior)
            ratios = np.array([eta if f < n_sat else 0.0 for f in range(F)])
            S_true = amp_scale * (u_par[None, :] + ratios[:, None] * u_perp[None, :])  # (F, d)
            # True lambda_max(S_yy(f)): S_yy = Sigma_bg + S_true S_true^H
            lmax_true = np.array([
                float(np.linalg.eigvalsh(Sigma_bg + np.outer(S_true[f], np.conj(S_true[f])))[-1])
                for f in range(F)
            ])
            true_delta = float(np.mean(((amp_scale ** 2) * (ratios ** 2 - eta2)) / lmax_true))

            deltas = np.zeros(n_reps)
            for rep in range(n_reps):
                H_f = (rng.normal(size=(4, K_ab, F)) + 1j * rng.normal(size=(4, K_ab, F))) / np.sqrt(2.0)
                Z_bg = (rng.normal(size=(4, K_ab, F, d)) + 1j * rng.normal(size=(4, K_ab, F, d))) / np.sqrt(2.0)
                Xi_f = np.einsum("tkfi,ji->tkfj", Z_bg, L_bg, optimize=True)
                Y_f = H_f[..., None] * S_true[None, None, :, :] + Xi_f

                # Precompute per-fold cross-spectra and Euclidean projections onto B and B_perp
                fold_S = np.einsum("tkfi,tkf->tfi", Y_f, np.conj(H_f), optimize=True) / K_ab
                fold_par = np.einsum("tfi,ir,jr->tfj", fold_S, B, B, optimize=True)
                fold_perp = fold_S - fold_par
                fold_Syy = np.einsum("tkfi,tkfj->tfij", Y_f, np.conj(Y_f), optimize=True) / K_ab
                fold_Shh = np.mean(np.abs(H_f) ** 2, axis=1)  # (4, F)

                d_acc = 0.0
                for a_i in range(4):
                    for b_i in range(a_i + 1, 4):
                        c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                        Syy_cd = 0.5 * (fold_Syy[c_i] + fold_Syy[d_i])
                        lmax_cd = np.linalg.eigvalsh(Syy_cd)[:, -1]  # (F,)
                        sh2 = float(np.sum(0.5 * (fold_Shh[c_i] + fold_Shh[d_i])))
                        perp_ab = np.real(np.sum(np.conj(fold_perp[a_i]) * fold_perp[b_i], axis=1))
                        par_ab = np.real(np.sum(np.conj(fold_par[a_i]) * fold_par[b_i], axis=1))
                        d_acc += float(np.sum((perp_ab - eta2 * par_ab) / lmax_cd) / sh2)
                deltas[rep] = d_acc / 6.0

            results.append({
                "sat_frac": sat_frac,
                "n_sat_bins": n_sat,
                "n_bins": F,
                "true_delta_x100": round(100.0 * true_delta, 4),
                "mean_delta_x100": round(100.0 * float(np.mean(deltas)), 4),
                "sd_delta_x100": round(100.0 * float(np.std(deltas, ddof=1)), 4),
                "se_delta_x100": round(100.0 * float(np.std(deltas, ddof=1) / np.sqrt(n_reps)), 4),
                "draws": deltas.tolist(),
            })

        null_100 = np.array(results[-1]["draws"])
        crit_z = 1.6448536269514722 * float(np.std(null_100, ddof=1))
        crit_emp = float(np.quantile(null_100, 0.95))
        for row in results:
            d_arr = np.array(row.pop("draws"))
            row["fpr_normal_crit_alpha005"] = round(float(np.mean(d_arr > crit_z)), 4)
            row["fpr_emp_crit_alpha005"] = round(float(np.mean(d_arr > crit_emp)), 4)
            print(
                f"  [Thm5/{rname}] sat={row['sat_frac']:4.2f} | true={row['true_delta_x100']:+7.4f} | "
                f"est={row['mean_delta_x100']:+7.4f} +/- {row['se_delta_x100']:.4f} | "
                f"FPR(norm)={100*row['fpr_normal_crit_alpha005']:4.1f}%, FPR(emp)={100*row['fpr_emp_crit_alpha005']:4.1f}%",
                flush=True,
            )
        regimes[rname] = {"eta2": round(eta2, 4), "amp_scale": amp_scale, "rows": results}
    return {"elapsed_s": round(time.time() - t0, 1), "d": d, "r": r, "F": F, "K_cd": K_cd, "n_reps": n_reps, "regimes": regimes}


def exact_sign_flip_p(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    if np.all(vals > 0):
        return float(2.0 ** (-n))
    if n <= 20:
        obs = float(np.sum(vals))
        idx = np.arange(1 << n, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
        return float(np.mean(((2.0 * bits - 1.0) @ vals) >= obs - 1e-12))
    if n <= 28:
        obs = float(np.sum(vals))
        n1 = n // 2
        def _all_sums(v):
            k = len(v)
            idx = np.arange(1 << k, dtype=np.uint32)
            bits = ((idx[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(np.float64)
            return np.sort((2.0 * bits - 1.0) @ v)
        s1 = _all_sums(vals[:n1])
        s2 = _all_sums(vals[n1:])
        pos = np.searchsorted(s2, obs - 1e-12 - s1, side="left")
        return float(int(np.sum(len(s2) - pos)) / (2 ** n))
    raise ValueError(f"N={n} too large.")


def run_exp_d_exact_audits() -> dict:
    rng = np.random.default_rng(20261231)
    thm4_rows = []
    for d in [2, 8, 18, 22, 64, 256]:
        g_exact = float(0.5 + (np.sqrt(np.pi) * gamma((d + 1) / 2.0)) / (4.0 * gamma((d + 2) / 2.0)))
        lmax_sum = 0.0
        n_tot = 500000
        for _ in range(5):
            u = rng.normal(size=(100000, d))
            v = rng.normal(size=(100000, d))
            a = np.sum(u * u, axis=1)
            b = np.sum(v * v, axis=1)
            c = np.sum(u * v, axis=1)
            lmax_sum += float(np.sum(0.5 * (a + b + np.sqrt((a - b) ** 2 + 4 * c ** 2))))
        g_mc = lmax_sum / (n_tot * 2.0 * d)
        thm4_rows.append({
            "d": d,
            "gamma_exact": round(g_exact, 6),
            "gamma_mc_500k": round(g_mc, 6),
            "bias_frac_exact_pct": round(100.0 * (1.0 - g_exact) ** 2, 3),
            "bias_frac_mc_pct": round(100.0 * (1.0 - g_mc) ** 2, 3),
        })
        print(f"  [Thm4] d={d:3d}: exact={g_exact:.6f}, MC={g_mc:.6f}, (1-g)^2={100*(1-g_exact)**2:.3f}%")

    ccep = json.loads((ROOT / "results" / "primary" / "primary_ccep.json").read_text())["result"]
    sf_exact = {}
    for label, subs in [
        ("ccep_all_seeg_N35", ccep["all_seeg"]["loro"]["subjects"]),
        ("ccep_hipp_N25", ccep["hipp_subset_corrected_shaft_exclusion"]["subjects"]),
    ]:
        for phase in ("pre", "post"):
            for metric in ("total", "NT_tau"):
                vals = np.array([s[phase]["obs"][metric] for s in subs], dtype=np.float64)
                key = f"{label}_{phase}_{metric}"
                p_ex = exact_sign_flip_p(vals) if (len(vals) <= 28 or np.all(vals > 0)) else None
                sf_exact[key] = {
                    "n": len(vals),
                    "n_positive": int(np.sum(vals > 0)),
                    "mean_pct": round(100.0 * float(np.mean(vals)), 3),
                    "p_sign_flip_exact": p_ex,
                }
                print(f"  [SignFlip] {key:36s}: pos={int(np.sum(vals>0)):2d}/{len(vals)}, p_exact={p_ex}")

    pca_ranks = {"ccepcoreg_185ch": {}, "zauli_256ch": {}}
    c_keffs = [int(s["K_eff_CD"]) for s in ccep["all_seeg"]["loro"]["subjects"]]
    for q_req in [2, 4, 6, 8, 10, 12, 16, 20]:
        elig = [k for k in c_keffs if k > q_req + 2]
        ach = [min(q_req, max(2, k - 6)) for k in elig]
        pca_ranks["ccepcoreg_185ch"][str(q_req)] = {
            "n_included": len(elig),
            "n_excluded_low_keff": len(c_keffs) - len(elig),
            "n_clamped": sum(1 for q in ach if q < q_req),
            "q_min": int(min(ach)),
            "q_median": float(np.median(ach)),
            "q_max": int(max(ach)),
        }
    pca_v4 = json.loads((ROOT / "results" / "derived" / "hdeeg_pca_rank_sweeps.json").read_text())["result"]
    for q_req_s, d_obj in pca_v4["coreg_spikes_256ch_screened"].items():
        q_req = int(q_req_s)
        keffs = [p["K_eff"] for p in d_obj["patients"]]
        ach = [min(q_req, max(2, k - 6)) for k in keffs]
        pca_ranks["zauli_256ch"][q_req_s] = {
            "n_included": len(keffs),
            "n_clamped": sum(1 for q in ach if q < q_req),
            "q_min": int(min(ach)),
            "q_median": float(np.median(ach)),
            "q_max": int(max(ach)),
        }
    print("\n  [PCA] CCEP achieved ranks:", json.dumps(pca_ranks["ccepcoreg_185ch"]))
    print("  [PCA] 256-ch IED achieved ranks:", json.dumps(pca_ranks["zauli_256ch"]))

    wm = json.loads((ROOT / "results" / "derived" / "wm_sensitivity_sweeps.json").read_text())["result"]
    lopo = {}
    for grp, use_s3 in [("pooled_label_N14", False), ("pooled_S3_N11", True)]:
        tots_l, ntts_l = [], []
        for p in wm["patients"]:
            if use_s3:
                ix = [i for i, ok in enumerate(p["s3_mask"]) if ok]
                if not ix:
                    continue
                tots_l.append(float(np.mean([p["pair_total_45"][i] for i in ix])))
                ntts_l.append(float(np.mean([p["tau_obs_grid"]["50"][i] for i in ix])))
            else:
                tots_l.append(float(np.mean(p["pair_total_45"])))
                ntts_l.append(float(np.mean(p["tau_obs_grid"]["50"])))
        tots = np.array(tots_l, dtype=np.float64)
        ntts = np.array(ntts_l, dtype=np.float64)
        lopo_r = [float((np.sum(ntts) - ntts[i]) / (np.sum(tots) - tots[i])) for i in range(len(tots))]
        lopo[grp] = {
            "n": len(tots),
            "ratio_full_pct": round(100.0 * float(np.sum(ntts) / np.sum(tots)), 2),
            "lopo_min_pct": round(100.0 * min(lopo_r), 2),
            "lopo_max_pct": round(100.0 * max(lopo_r), 2),
        }
        print(f"  [LOPO] {grp}: full={lopo[grp]['ratio_full_pct']}%, LOPO=[{lopo[grp]['lopo_min_pct']}%, {lopo[grp]['lopo_max_pct']}%]")

    return {"theorem4_wishart": thm4_rows, "exact_sign_flip": sf_exact, "pca_achieved_ranks": pca_ranks, "lopo_wm": lopo}


def main():
    out_dir = ROOT / "results" / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== Running Theorem 4 Wishart & Exact Sign-Flip Checks ===", flush=True)
    exp_d = run_exp_d_exact_audits()
    print("\n=== Running Theorem 5 Partially Saturated Boundary Checks ===", flush=True)
    exp_c = run_exp_c_partial_boundary()
    out = {"exp_c_partial_boundary": exp_c, "exp_d_exact_audits": exp_d}
    out_path = out_dir / "theoretical_wishart_and_boundary_checks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
