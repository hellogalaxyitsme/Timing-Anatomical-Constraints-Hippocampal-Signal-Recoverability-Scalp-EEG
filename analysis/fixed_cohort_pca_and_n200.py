"""Fixed-cohort CCEP PCA rank plateau and high-replication (n=200) human-scale calibration.

Evaluates spatial PCA sensitivity across q_req in {2, 4, 6, 8, 10, 12, 16, 20} on the
fixed n=28 eligible CCEP cohort (K_eff > 22) and verifies null FPR and alternative power
(with exact Clopper-Pearson 95% intervals) at n=200, B=100 for R^2_total=10%.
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
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import primary_analyses as V
from sensitivity_sweeps_and_controls import _null_z_and_dz
from human_scale_benchmarks import eval_draw_and_surrogates_gpu, fit_nt0_phi0_np
from recoverability.crossval import cv_decompose, make_folds
from recoverability.derivations import apply_avg_ref, harmonize_epoch_pair
from recoverability.nulls import fit_smooth_delay_params, project_NAT, project_NT_smooth_delay
from recoverability.spectra import multitaper_fft
from gpu_engines import gpu_multitaper_fft, gpu_pca_refitted_surrogates


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def run_fixed_cohort_ccep_pca() -> dict:
    """Sweep q in {2,4,6,8,10,12,16,20} on the EXACT same n=28 eligible CCEP subjects (K_eff > 22)."""
    t0 = time.time()
    q_grid = (2, 4, 6, 8, 10, 12, 16, 20)
    n_perm = 200
    n_mc = 100000

    by_q: dict[int, list[dict]] = {q: [] for q in q_grid}
    draws_by_q: dict[int, list[dict]] = {q: [] for q in q_grid}
    kept_subs = []

    sub_dirs = sorted(V.CCEP_ROOT.glob("sub-*"))
    for idx_s, sd in enumerate(sub_dirs):
        coords_mni, common_eeg, valid_runs = V._ccep_collect_runs(sd)
        if not common_eeg or len(common_eeg) < 60 or len(valid_runs) < 3:
            continue
        for run in valid_runs:
            fs = float(run["ech"]["sampling_frequency"].iloc[0])
            n0 = int(round(-float(run["meta"].get("BaselinePeriod", [-0.3, 0.0])[0]) * fs))
            gi_mask = (run["ich"]["status"].astype(str).str.lower() == "good").to_numpy()
            gi_names = run["ich"].loc[gi_mask, "name"].astype(str).tolist()
            i_raw = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, gi_mask, :], dtype=np.float64)
            ev = np.mean(i_raw[:, :, n0 + int(0.025 * fs):min(i_raw.shape[2], n0 + int(0.250 * fs))], axis=0)
            finite = np.all(np.isfinite(ev), axis=1)
            fin = finite & (np.max(np.abs(np.where(np.isfinite(ev), ev, 0.0)), axis=1) < 0.02)
            rms_c = np.sqrt(np.mean(np.where(np.isfinite(ev), ev, 0.0) ** 2, axis=1))
            run.update({"fs": fs, "n0": n0, "gi_mask": gi_mask, "gi_names": gi_names, "finite": finite, "fin": fin, "rms": rms_c})
            del i_raw
        usable = [r for r in valid_runs if np.any(r["fin"])]
        for r_i, run in enumerate(usable):
            scores = {}
            for ci_, nm in enumerate(run["gi_names"]):
                if not run["finite"][ci_]:
                    continue
                vals = []
                for q_i, other in enumerate(usable):
                    if q_i == r_i or nm not in other["gi_names"]:
                        continue
                    j = other["gi_names"].index(nm)
                    if other["fin"][j]:
                        vals.append(float(other["rms"][j]))
                if vals:
                    scores[ci_] = float(np.mean(vals))
            run["loro"] = max(scores, key=scores.get) if scores else None

        y_po, h_po = [], []
        for run in usable:
            ci_ = run["loro"]
            if ci_ is None:
                continue
            fs, n0 = run["fs"], run["n0"]
            e_idx = [run["ech"]["name"].astype(str).tolist().index(c) for c in common_eeg]
            e_raw = np.asarray(np.load(run["ef"], mmap_mode="r")[:, e_idx, :], dtype=np.float64)
            i_raw = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, run["gi_mask"], :], dtype=np.float64)
            y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(e_raw, 4, axis=0)], axis=0)
            h4 = np.stack([np.mean(a[:, ci_, :], axis=0) for a in np.array_split(i_raw, 4, axis=0)], axis=0)
            win = V._ccep_windows(fs, n0, y4.shape[1])
            a, b = win["post"]
            yf, hf = harmonize_epoch_pair(y4[:, a:b, :], h4[:, a:b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
            y_po.append(yf / (V.rms(yf) + 1e-15))
            h_po.append(hf / (V.rms(hf) + 1e-15))
            del e_raw, i_raw

        R = len(y_po)
        if R < 3:
            continue
        L = R * 4
        k_eff = (L // 2) * 2
        if k_eff <= 22:
            continue  # Keep ONLY the fixed n=28 cohort eligible at q=20!
        kept_subs.append({"subject": sd.name, "R": R, "K_eff": k_eff})
        yr, _ = apply_avg_ref(V._ccep_stack(y_po))
        Yt, Ht, fq = gpu_multitaper_fft(yr, V._ccep_stack(h_po), 200.0, 1.5, 2)
        bm = (fq >= 3.5) & (fq <= 40.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L, 4, mode="interleaved")

        for q in q_grid:
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), fold_mode="interleaved", max_pca_rank=q, include_loose_cones=False)
            sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q, n_perm=n_perm, seed=15500 + idx_s + 100 * q)
            dr_tot = V.pca_total_surrogates(Yb, Hb, folds, q, n_perm, 15500 + idx_s + 100 * q)
            by_q[q].append({"subject": sd.name, "K_eff": k_eff, "q_req": q, "q_ach": min(q, max(2, k_eff - 6)), "obs": {"total": float(cv["total"]), "NT_tau": float(cv["cert"]["NT_tau"])}})
            draws_by_q[q].append({"total": dr_tot, "NT_tau": sg["surrogate_draws"]["NT_tau"]})

    summary = {}
    for q in q_grid:
        rows = by_q[q]
        drs = draws_by_q[q]
        tot_s = _null_z_and_dz([r["obs"]["total"] for r in rows], [d["total"] for d in drs], n_mc, 6100 + q)
        ntt_s = _null_z_and_dz([r["obs"]["NT_tau"] for r in rows], [d["NT_tau"] for d in drs], n_mc, 6200 + q)
        q_achs = [r["q_ach"] for r in rows]
        summary[str(q)] = {
            "n_subjects": len(rows),
            "q_ach_min": int(min(q_achs)),
            "q_ach_med": float(np.median(q_achs)),
            "n_rank_limited": int(sum(qa < q for qa in q_achs)),
            "total_mean_pct": round(100.0 * tot_s["mean"], 2),
            "total_nc_pct": round(100.0 * tot_s["null_centred_mean"], 2),
            "NT_tau_mean_pct": round(100.0 * ntt_s["mean"], 2),
            "NT_tau_nc_pct": round(100.0 * ntt_s["null_centred_mean"], 2),
            "NT_tau_nc_ci95_pct": [round(100.0 * ntt_s["null_centred_ci95"][0], 2), round(100.0 * ntt_s["null_centred_ci95"][1], 2)],
            "NT_tau_z_null": round(ntt_s["z_null"], 2),
            "NT_tau_dz": round(ntt_s["cohen_dz"], 2),
            "NT_tau_p_pn": ntt_s["p_product_null"],
        }
        print(
            f"  [Fixed-n={len(rows)} CCEP PCA] q={q:2d} (lim={summary[str(q)]['n_rank_limited']}): "
            f"nc_NTt={summary[str(q)]['NT_tau_nc_pct']:.2f}% {summary[str(q)]['NT_tau_nc_ci95_pct']} z={summary[str(q)]['NT_tau_z_null']:.2f}",
            flush=True,
        )
    return {"elapsed_s": round(time.time() - t0, 1), "n_fixed_cohort": len(kept_subs), "subjects": kept_subs, "by_q": summary}


def run_n200_principal_cells() -> dict:
    """Run n=200 draws (B=100 surrogates/draw) at R^2_total=10%, share in {0%, 30%}."""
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
    v2 = Q[:, 4] + 0.5 * Q[:, 7]
    v2 = v2 - (v1 @ inv_S @ v2) * v1
    v2 = v2 / np.sqrt(v2 @ inv_S @ v2)

    rfreqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
    bm_r = (rfreqs >= 2.0) & (rfreqs <= 45.0)
    fb_r = rfreqs[bm_r]
    p_sig = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2) + 2.0 * np.exp(-0.5 * ((rfreqs - 7.0) / 1.5) ** 2)
    p_bg = 1.0 / (np.maximum(rfreqs, 1.0) ** 1.2)
    K2 = (-1j) * np.ones_like(rfreqs, dtype=np.complex128)
    sigma_nu2 = 0.05

    def pop_truth(c1: float, c2: float) -> dict[str, float]:
        S_hh = p_sig[bm_r] + sigma_nu2 * p_bg[bm_r]
        inv_sh2 = 1.0 / float(np.sum(S_hh))
        F_vec = c1 * v1[None, :] + c2 * K2[bm_r, None] * v2[None, :]
        S_yh = p_sig[bm_r, None] * F_vec
        S_yy = p_bg[bm_r, None, None] * Sigma_bg[None, :, :] + p_sig[bm_r, None, None] * np.einsum("fi,fj->fij", F_vec, np.conj(F_vec))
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

    def solve_c(target_tot: float, target_share: float):
        if target_share <= 0.0:
            lo, hi = 0.0, 2.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if pop_truth(mid, 0.0)["total"] < target_tot:
                    lo = mid
                else:
                    hi = mid
            c1 = 0.5 * (lo + hi)
            return c1, 0.0, pop_truth(c1, 0.0)
        def obj(x):
            c1, c2 = abs(x[0]), abs(x[1])
            if c2 > c1:
                c1, c2 = c2, c1
            tr = pop_truth(c1, c2)
            sh = tr["NT_tau"] / max(tr["total"], 1e-12)
            return ((tr["total"] - target_tot) / target_tot) ** 2 + ((sh - target_share) / target_share) ** 2
        res = minimize(obj, [0.35, 0.15], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8})
        c1, c2 = abs(float(res.x[0])), abs(float(res.x[1]))
        if c2 > c1:
            c1, c2 = c2, c1
        return c1, c2, pop_truth(c1, c2)

    n_reps = 200
    n_perm = 100
    cells = []
    for sh_t in [0.0, 0.30]:
        tc0 = time.time()
        c1, c2, truth = solve_c(0.10, sh_t)
        recs = {k: [] for k in ["total", "mim_plugin", "mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]}
        pvals = {k: [] for k in ["mim_marzetti", "NT", "NT0", "NT_tau", "NT_loose_eb"]}
        for rep in range(n_reps):
            rg = np.random.default_rng(700000 + int(round(sh_t * 100)) * 1000 + rep)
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
            r = eval_draw_and_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], tau_max_s=0.050, n_perm=n_perm, seed=90000 + rep, dev=dev)
            for k in recs:
                recs[k].append(r[k])
            for k in pvals:
                pvals[k].append(r[f"{k}_p"])

        def _summ(arr, tv):
            a = np.array(arr)
            return {
                "mean_pct": round(100.0 * float(np.mean(a)), 3),
                "se_pct": round(100.0 * float(np.std(a, ddof=1) / np.sqrt(len(a))), 3),
                "sd_pct": round(100.0 * float(np.std(a, ddof=1)), 3),
                "bias_pct": round(100.0 * float(np.mean(a) - tv), 3),
                "rmse_pct": round(100.0 * float(np.sqrt(np.mean((a - tv) ** 2))), 3),
            }

        # Evaluate 14-patient cohort bootstrap CI coverage of true ratio 30.0% across 1000 random 14-draw cohorts
        cov_info = {}
        if sh_t > 0:
            rng_c = np.random.default_rng(1234)
            t_arr = np.array(recs["total"])
            ntt_arr = np.array(recs["NT_tau"])
            true_ratio = truth["NT_tau"] / truth["total"]
            cov_ratio = 0
            cov_val = 0
            n_cohorts = 500
            for _ in range(n_cohorts):
                pick = rng_c.choice(n_reps, size=14, replace=True)
                tt, nn = t_arr[pick], ntt_arr[pick]
                b_ix = rng_c.integers(0, 14, size=(2000, 14))
                br = nn[b_ix].sum(axis=1) / tt[b_ix].sum(axis=1)
                bm_v = nn[b_ix].mean(axis=1)
                if np.quantile(br, 0.025) <= true_ratio <= np.quantile(br, 0.975):
                    cov_ratio += 1
                if np.quantile(bm_v, 0.025) <= truth["NT_tau"] <= np.quantile(bm_v, 0.975):
                    cov_val += 1
            cov_info = {
                "n_patient_cohort_size": 14,
                "ratio_ci95_coverage": round(cov_ratio / n_cohorts, 3),
                "NT_tau_ci95_coverage": round(cov_val / n_cohorts, 3),
                "ratio_of_means_pct": round(100.0 * float(np.mean(ntt_arr) / np.mean(t_arr)), 2),
                "mean_of_ratios_pct": round(100.0 * float(np.mean(ntt_arr / t_arr)), 2),
            }

        rej = {}
        for k in pvals:
            cnt = int(np.sum(np.array(pvals[k]) <= 0.05))
            rej[k] = {"k": cnt, "n": n_reps, "rate": round(cnt / n_reps, 4), "ci95": clopper_pearson_ci(cnt, n_reps)}

        cell = {
            "target_R2_total_pct": 10.0,
            "target_share_pct": round(100 * sh_t, 1),
            "truth_pct": {k: round(100 * v, 3) for k, v in truth.items()},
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
            "reject_alpha005": rej,
            "cohort_coverage": cov_info,
        }
        cells.append(cell)
        print(
            f"  [n=200] ({time.time()-tc0:.1f}s) sh={100*sh_t:4.1f}% | est tot={cell['est']['total']['mean_pct']:.2f}% "
            f"NTt={cell['est']['NT_tau']['mean_pct']:.2f}% (RMSE={cell['est']['NT_tau']['rmse_pct']:.2f}%) "
            f"MIMp={cell['est']['mim_plugin']['mean_pct']:.2f}% MIMM={cell['est']['mim_marzetti']['mean_pct']:.2f}% | "
            f"rej NTt={rej['NT_tau']['k']}/{n_reps} {rej['NT_tau']['ci95']} | cov={cov_info}",
            flush=True,
        )
    return {"elapsed_s": round(time.time() - t0, 1), "cells": cells}


def main():
    print("=== 1. Fixed-Cohort (n=28) CCEP PCA Rank Sensitivity ===", flush=True)
    ccep_fixed = run_fixed_cohort_ccep_pca()
    print("\n=== 2. High-Replication (n=200) Human-Scale Principal Cells ===", flush=True)
    n200 = run_n200_principal_cells()
    out_dir = ROOT / "results" / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"ccep_fixed_cohort_pca": ccep_fixed, "human_scale_n200": n200}
    out_path = out_dir / "hdeeg_fixed_cohort_pca_and_n200.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
