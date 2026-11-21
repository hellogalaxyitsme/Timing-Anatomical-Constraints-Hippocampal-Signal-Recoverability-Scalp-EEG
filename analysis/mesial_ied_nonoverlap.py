"""Mesial IED cohort on overlap-screened epochs (primary mesial analysis).

The 1-s epochs (512 Hz) of the mesial-network resource overlap in time when discharges occur < 1 s apart. Overlap is
detected with the rule of ied_epoch_screening.py (two epochs sharing >= 32 identical consecutive samples of the
released SEEG derivation at any offset; the later epoch of each pair is dropped). On the retained epochs this script
repeats, per network, the decomposition of the primary `ied` module (same q rule, surrogate engine, seeds 600+idx,
B = 400) and the Bessel-scaled within-fold template residual (seed 7100+idx), then aggregates networks per patient
(equal-weight means; product-null group tests, 10^5 draws; bootstrap CIs).

Networks without detected overlap reproduce the all-epoch values exactly (stored per network as a consistency check).
Output: results/primary/mesial_ied_nonoverlap_results.json.
Usage:  python analysis/mesial_ied_nonoverlap.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import primary_analyses as V
from ied_epoch_screening import overlap_drop
from recoverability import assert_output_path_safe
from recoverability.crossval import cv_decompose, make_folds
from recoverability.derivations import apply_avg_ref, harmonize_epoch_pair
from recoverability.spectra import multitaper_fft

KEYS = ("total", "NT", "NT_tau")


def main() -> int:
    from recoverability.io_datasets import load_koessler_networks
    from calibration_and_cohorts import batched_refitted_surrogates_gpu
    from gpu_engines import cv_within_fold_template_subtracted_gpu, gpu_pca_refitted_surrogates

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    S = {"n_perm": 24, "n_mc": 2000, "max_subjects": 2} if args.smoke else {"n_perm": 400, "n_mc": 100000, "max_subjects": None}
    out_dir = ROOT / "results" / ("primary_smoke" if args.smoke else "primary")
    assert_output_path_safe(out_dir)
    out_path = out_dir / "mesial_ied_nonoverlap_results.json"
    if out_path.exists():
        V.log(f"[skip] {out_path} exists (never overwritten)")
        return 0
    primary_k = {r["network_id"]: r for r in json.loads((ROOT / "results" / "primary" / "primary_ied.json").read_text(encoding="utf-8"))["result"]["koessler"]["networks"]}
    prov = V.provenance("smoke" if args.smoke else "full", S)
    prov["script"] = "analysis/mesial_ied_nonoverlap.py"
    prov["script_sha256"] = V.file_sha256(Path(__file__))
    t0 = time.time()

    nets = load_koessler_networks()
    rows, draws, res_nulls = [], [], []
    for idx_k, net in enumerate(nets):
        if S["max_subjects"] is not None and idx_k >= S["max_subjects"]:
            break
        eeg_ep, hipp_ep, fs = net["eeg_epochs"], net["hipp_epochs"], net["fs"]
        h_ev = np.mean(hipp_ep, axis=0)
        best_j = int(np.argmax(np.sum((h_ev - h_ev.mean(axis=0, keepdims=True)) ** 2, axis=0)))
        keep, n_pairs = overlap_drop(np.asarray(hipp_ep[:, :, best_j], dtype=np.float64))
        yf, hf = harmonize_epoch_pair(eeg_ep[keep], hipp_ep[keep][:, :, best_j], fs, fs, 200.0, 1.5, 40.0)
        yr, _ = apply_avg_ref(yf)
        L_k, d_k = yr.shape[0], yr.shape[2]
        k_eff = (L_k // 2) * 2
        q_k = None if k_eff >= 3 * d_k + 6 else V.q_rule(k_eff, 14)
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 40.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L_k, 4)
        seed = 600 + idx_k
        if q_k is None:
            inf = batched_refitted_surrogates_gpu(Yb, Hb, fb, folds, max_pca_rank=None, n_perm=S["n_perm"], seed=seed)
            obs = {"total": inf["total"], "NT": inf["cert"]["NT"], "NT_tau": inf["cert"]["NT_tau"]}
            dr = {k: inf["surrogate_draws"][k] for k in KEYS}
        else:
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q_k, include_loose_cones=False)
            obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
            sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q_k, n_perm=S["n_perm"], seed=seed)
            dr = {"total": V.pca_total_surrogates(Yb, Hb, folds, q_k, S["n_perm"], seed), "NT": sg["surrogate_draws"]["NT"], "NT_tau": sg["surrogate_draws"]["NT_tau"]}
        # Within-fold template residual (d = avg-ref dimension, as in gpu_engines)
        d_v2 = yf.shape[2] - 1
        q_v2 = None if k_eff >= 3 * d_v2 + 6 else min(14, max(2, (k_eff - 6) // 3))
        wf = cv_within_fold_template_subtracted_gpu(yf, hf, 200.0, (2.0, 40.0), 1.5, 2, max_pca_rank=q_v2, n_perm=S["n_perm"], seed=7100 + idx_k)
        rn = np.asarray(wf.pop("_null_tot_res"), dtype=np.float64)
        prev = primary_k.get(net["network_id"], {})
        row = {"id": net["network_id"], "network_id": net["network_id"], "patient_id": net["patient_id"],
               "hipp_bipolar_contact": net["hipp_seeg_names"][best_j], "n_epochs_all": int(hipp_ep.shape[0]),
               "n_overlap_pairs": int(n_pairs), "n_dropped_overlap": int((~keep).sum()), "n_trials": L_k, "d": d_k,
               "K_eff_CD": k_eff, "q_unified": q_k, "obs": obs, "null": {k: V.null_summary(obs[k], dr[k]) for k in dr},
               "residual": {"R2_total": wf["R2_total_residual"], "NT_tau": wf["incomp_NT_tau_residual"],
                            "null_mean": float(np.mean(rn)), "p": wf["p_R2_total_residual"]}}
        if prev:
            row["all_epoch_obs"] = prev["obs"]
            row["delta_vs_all_epochs"] = {k: obs[k] - prev["obs"][k] for k in KEYS}
        rows.append(row)
        draws.append(dr)
        res_nulls.append(rn)
        V.log(f"  [koessler-noovl] {net['network_id']}: dropped {row['n_dropped_overlap']}/{row['n_epochs_all']} L={L_k} q={q_k} "
              f"tot={obs['total']*100:.2f}% NT_tau={obs['NT_tau']*100:.2f}% (null {np.mean(dr['NT_tau'])*100:.2f}) "
              f"res={wf['R2_total_residual']*100:.2f}% (p={wf['p_R2_total_residual']:.4f})")

    by_pat: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_pat.setdefault(r["patient_id"], []).append(i)
    kp_rows, kp_draws, kp_res_nulls = [], [], []
    for pid, ix in sorted(by_pat.items()):
        obs = {k: float(np.mean([rows[i]["obs"][k] for i in ix])) for k in KEYS}
        dr = {k: np.mean(np.stack([draws[i][k] for i in ix], axis=0), axis=0) for k in KEYS}
        rn = np.mean(np.stack([res_nulls[i] for i in ix], axis=0), axis=0)
        res = {"R2_total": float(np.mean([rows[i]["residual"]["R2_total"] for i in ix])),
               "NT_tau": float(np.mean([rows[i]["residual"]["NT_tau"] for i in ix]))}
        res["null_mean"] = float(np.mean(rn))
        res["p"] = float((1 + np.sum(rn >= res["R2_total"])) / (1 + len(rn)))
        kp_rows.append({"id": pid, "patient_id": pid, "n_networks": len(ix), "n_trials": int(sum(rows[i]["n_trials"] for i in ix)),
                        "obs": obs, "null": {k: V.null_summary(obs[k], dr[k]) for k in dr}, "residual": res})
        kp_draws.append(dr)
        kp_res_nulls.append(rn)

    grp = V._cohort_summary(kp_rows, kp_draws, S["n_mc"], 83)
    grp["residual_total"] = V.group_block([p["residual"]["R2_total"] for p in kp_rows], kp_res_nulls, S["n_mc"], 811)
    grp["obs_means"] = {k: V.obs_block([p["obs"][k] for p in kp_rows], seed=71 + i) for i, k in enumerate(KEYS)}
    grp["residual_NT_tau"] = V.obs_block([p["residual"]["NT_tau"] for p in kp_rows], seed=75)
    fr = [p["obs"]["NT_tau"] / p["obs"]["total"] for p in kp_rows if p["obs"]["total"] > 0]
    nc_fr = [p["null"]["NT_tau"]["obs_minus_null_mean"] / p["null"]["total"]["obs_minus_null_mean"]
             for p in kp_rows if p["null"]["total"]["obs_minus_null_mean"] > 0]
    grp["fraction_NT_tau"] = {"median": float(np.median(fr)), "values": fr}
    grp["null_centred_fraction_NT_tau"] = {"median": float(np.median(nc_fr)), "values": nc_fr}
    grp["n_networks_residual_p005"] = int(sum(r["residual"]["p"] <= 0.05 for r in rows))
    grp["n_networks_NT_tau_p005"] = int(sum(r["null"]["NT_tau"]["p"] <= 0.05 for r in rows))
    net_mono = V._cohort_summary(rows, draws, 2000, 99)["monotonicity_NT_tau_gt_NT"]

    prov["runtime_s"] = round(time.time() - t0, 1)
    V.write_new_json(out_path, {"provenance": prov, "result": {
        "overlap_rule": ">= 32 identical consecutive samples of the released 512-Hz SEEG derivation (62.5 ms), any offset; later epoch dropped",
        "networks": rows, "patients": kp_rows, "group_patients": grp, "network_monotonicity": net_mono}})
    V.log(f"[done] Koessler non-overlap in {prov['runtime_s']:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
