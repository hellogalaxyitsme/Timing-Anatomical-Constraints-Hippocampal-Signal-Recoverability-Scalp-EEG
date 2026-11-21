"""Epoch screening for the single-trial IED cohorts and the screened 256-channel decomposition.

coreg-spikes (256-channel HD-EEG, 2-s epochs at 1000 Hz; analysis window +/-250 ms). Rules are fixed before any
screened decomposition is computed:

  flat-top (primary)   |SEEG| stays >= 99% of the largest absolute value of the released epoch for >= 8 ms
                       contiguous around that sample (no baseline correction)
  flat-top (stricter)  the same with >= 5 ms
  hard clipping        >= 4 identical consecutive SEEG samples (three zero differences), or a scalp channel with
                       >= 3 consecutive samples at its recording-wide maximum |x|
  overlap              two epochs share >= 32 identical consecutive samples of the released SEEG signal at any offset
                       inside the analysed window; the later epoch of each pair is dropped

Variants: all epochs, qc8, qc5, no-overlap, qc8 + no-overlap, and exclusion of sub-03 and sub-07. The decomposition
uses the estimator, q rule, surrogate engine, seeds, and B of the primary `ied` module and the within-fold template
residual of gpu_engines. Mesial networks (1-s epochs at 512 Hz): the same overlap rule, with per-network
decompositions repeated without overlapping epochs.

Output: results/primary/ied_epoch_screening_results.json (--smoke: results/primary_smoke/, two subjects, small B).
Usage:  python analysis/ied_epoch_screening.py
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
from recoverability import assert_output_path_safe
from recoverability.crossval import cv_decompose, make_folds
from recoverability.derivations import apply_avg_ref, harmonize_epoch_pair
from recoverability.spectra import multitaper_fft

OVL_W = 32
EXCL_SUBJECTS = ("sub-03", "sub-07")


def _max_run(mask_1d) -> int:
    best = cur = 0
    for v in mask_1d:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def _plateau_ms(x, frac, fs) -> float:
    a = np.abs(x)
    k = int(np.argmax(a))
    thr = a[k] * frac
    lo = hi = k
    while lo > 0 and a[lo - 1] >= thr:
        lo -= 1
    while hi < len(a) - 1 and a[hi + 1] >= thr:
        hi += 1
    return 1000.0 * (hi - lo + 1) / fs


def overlap_drop(h_win: np.ndarray) -> tuple[np.ndarray, int]:
    """Greedy: drop the later epoch of every pair sharing >= OVL_W identical consecutive samples."""
    n = h_win.shape[0]
    owner: dict[bytes, int] = {}
    pairs = set()
    for i in range(n):
        x = np.ascontiguousarray(h_win[i])
        for s in range(0, x.size - OVL_W + 1):
            key = x[s:s + OVL_W].tobytes()
            j = owner.get(key)
            if j is None:
                owner[key] = i
            elif j != i:
                pairs.add((j, i))
    keep = np.ones(n, dtype=bool)
    for a, b in sorted(pairs):
        if keep[a] and keep[b]:
            keep[b] = False
    return keep, len(pairs)


def zauli_flags(dz: dict, s0: int, hw: int) -> dict:
    h, eeg, fs = dz["h"], dz["eeg"], dz["fs"]
    n = h.shape[0]
    p99 = np.array([_plateau_ms(h[i], 0.99, fs) for i in range(n)])
    ident = np.array([_max_run(np.r_[False, np.diff(h[i]) == 0]) for i in range(n)])
    ae = np.abs(eeg)
    rail_c = ae.max(axis=(0, 1))
    hit = ae >= rail_c[None, None, :] * (1 - 1e-9)
    eeg_run = np.array([max([_max_run(hit[i][:, c]) for c in np.where(hit[i].any(axis=0))[0]], default=0) for i in range(n)])
    keep_ovl, n_pairs = overlap_drop(h[:, s0:s0 + 2 * hw])
    clip = (ident >= 3) | (eeg_run >= 3)
    return {"plateau99_ms": p99, "flat8": p99 >= 8.0, "flat5": p99 >= 5.0, "hard_clip": clip,
            "keep_no_overlap": keep_ovl, "n_overlap_pairs": n_pairs}


def zauli_eval(yf, hf, idx_z, n_perm):
    """Same estimator, q rule, surrogate engine and seeds as primary_analyses run_ied (Zauli) + within-fold template residual."""
    from gpu_engines import cv_within_fold_template_subtracted_gpu, gpu_pca_refitted_surrogates

    yr, _ = apply_avg_ref(yf)
    L = yr.shape[0]
    k_eff = (L // 2) * 2
    q = V.q_rule(k_eff, 14)
    Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
    bm = (fq >= 2.0) & (fq <= 35.0)
    Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
    folds = make_folds(L, 4)
    cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q, include_loose_cones=False)
    obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
    sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q, n_perm=n_perm, seed=800 + idx_z)
    dr = {"total": V.pca_total_surrogates(Yb, Hb, folds, q, n_perm, 800 + idx_z),
          "NT": sg["surrogate_draws"]["NT"], "NT_tau": sg["surrogate_draws"]["NT_tau"]}
    wf = cv_within_fold_template_subtracted_gpu(yf, hf, 200.0, (2.0, 35.0), 1.5, 2, max_pca_rank=q, n_perm=n_perm, seed=9100 + idx_z)
    res_null = wf.pop("_null_tot_res")
    row = {"n_epochs": L, "K_eff_CD": k_eff, "q_pca_CD": q, "obs": obs, "null": {k: V.null_summary(obs[k], dr[k]) for k in dr},
           "residual": {"R2_total": wf["R2_total_residual"], "NT_tau": wf["incomp_NT_tau_residual"],
                        "null_mean": wf["null_mean_R2_total_residual"], "p": wf["p_R2_total_residual"]}}
    return row, dr, res_null


def run_zauli(S, primary_ied):
    from recoverability.io_datasets import load_coreg_spikes_run

    hipp_by_sub = {r["subject"]: bool(r["is_hippocampal"]) for r in primary_ied["zauli"]["patients"]}
    primary_by_sub = {r["subject"]: r for r in primary_ied["zauli"]["patients"]}
    variants = ("all", "qc8", "qc5", "no_overlap", "qc8_no_overlap")
    per_var = {v: {"rows": [], "draws": [], "res_nulls": []} for v in variants}
    flags_out = []
    files = sorted(V.ZAULI_ROOT.glob("sub-*/eeg/*_epochs.npy"))
    for idx_z, rf in enumerate(files):
        if S["max_subjects"] is not None and idx_z >= S["max_subjects"]:
            break
        dz = load_coreg_spikes_run(rf)
        if dz is None:
            continue
        sub = dz["subject"]
        eeg, h, fs = dz["eeg"], dz["h"], dz["fs"]
        pk_t = int(np.argmax(np.mean(np.abs(h), axis=0)))
        hw = int(round(0.250 * fs))
        s0 = max(0, min(h.shape[1] - 2 * hw, pk_t - hw))
        fl = zauli_flags(dz, s0, hw)
        yf_all, hf_all = harmonize_epoch_pair(eeg[:, s0:s0 + 2 * hw, :], h[:, s0:s0 + 2 * hw], fs, fs, 200.0, 1.5, 35.0)
        n = h.shape[0]
        masks = {
            "all": np.ones(n, bool),
            "qc8": ~(fl["flat8"] | fl["hard_clip"]),
            "qc5": ~(fl["flat5"] | fl["hard_clip"]),
            "no_overlap": fl["keep_no_overlap"],
            "qc8_no_overlap": ~(fl["flat8"] | fl["hard_clip"]) & fl["keep_no_overlap"],
        }
        flags_out.append({"subject": sub, "is_hippocampal": hipp_by_sub.get(sub), "n_epochs": n,
                          "n_flat8": int(fl["flat8"].sum()), "n_flat5": int(fl["flat5"].sum()), "n_hard_clip": int(fl["hard_clip"].sum()),
                          "n_overlap_pairs_in_window": fl["n_overlap_pairs"], "n_dropped_overlap": int((~fl["keep_no_overlap"]).sum()),
                          "retained": {v: int(m.sum()) for v, m in masks.items()},
                          "plateau99_ms_quantiles": np.quantile(fl["plateau99_ms"], [0.5, 0.9, 1.0]).tolist()})
        for v, m in masks.items():
            if m.sum() < 12:
                V.log(f"  [qc/Zauli] {sub} {v}: only {int(m.sum())} epochs retained -> skipped")
                continue
            row, dr, rn = zauli_eval(yf_all[m], hf_all[m], idx_z, S["n_perm"])
            row.update({"id": sub, "subject": sub, "is_hippocampal": hipp_by_sub.get(sub)})
            if v == "all" and sub in primary_by_sub:
                row["primary_check_abs_diff"] = {k: abs(row["obs"][k] - primary_by_sub[sub]["obs"][k]) for k in row["obs"]}
            per_var[v]["rows"].append(row)
            per_var[v]["draws"].append(dr)
            per_var[v]["res_nulls"].append(rn)
            V.log(f"  [qc/Zauli] {sub} {v}: L={row['n_epochs']} tot={row['obs']['total']*100:.2f}% NT_tau={row['obs']['NT_tau']*100:.2f}% "
                  f"(null {row['null']['NT_tau']['null_mean']*100:.2f}) res={row['residual']['R2_total']*100:.2f}%")

    def _groups(rows, draws, res_nulls, seed):
        out = {}
        for gname, sel in (("all", lambda r: True), ("hipp", lambda r: r["is_hippocampal"]), ("cortical", lambda r: not r["is_hippocampal"])):
            ix = [i for i, r in enumerate(rows) if sel(r)]
            if not ix:
                continue
            g = V._cohort_summary([rows[i] for i in ix], [draws[i] for i in ix], S["n_mc"], seed)
            g["residual_total"] = V.group_block([rows[i]["residual"]["R2_total"] for i in ix], [res_nulls[i] for i in ix], S["n_mc"], seed + 50)
            g["subjects"] = [rows[i]["subject"] for i in ix]
            out[gname] = g
            seed += 100
        return out

    summary = {}
    for vi, v in enumerate(variants):
        pv = per_var[v]
        summary[v] = {"patients": pv["rows"], "groups": _groups(pv["rows"], pv["draws"], pv["res_nulls"], 4000 + 1000 * vi)}
    for v in ("all", "qc8_no_overlap"):
        pv = per_var[v]
        ix = [i for i, r in enumerate(pv["rows"]) if r["subject"] not in EXCL_SUBJECTS]
        summary[f"{v}__without_sub03_sub07"] = {"groups": _groups([pv["rows"][i] for i in ix], [pv["draws"][i] for i in ix],
                                                                   [pv["res_nulls"][i] for i in ix], 9000 if v == "all" else 9500)}
    return {"rules": __doc__.split("Variants:")[0].strip(), "flags": flags_out, "variants": summary}


def run_koessler_overlap(S, primary_ied):
    from recoverability.io_datasets import load_koessler_networks
    from calibration_and_cohorts import batched_refitted_surrogates_gpu
    from gpu_engines import gpu_pca_refitted_surrogates

    nets = load_koessler_networks()
    rows, draws, flags = [], [], []
    for idx_k, net in enumerate(nets):
        if S["max_subjects"] is not None and idx_k >= S["max_subjects"]:
            break
        eeg_ep, hipp_ep, fs = net["eeg_epochs"], net["hipp_epochs"], net["fs"]
        h_ev = np.mean(hipp_ep, axis=0)
        best_j = int(np.argmax(np.sum((h_ev - h_ev.mean(axis=0, keepdims=True)) ** 2, axis=0)))
        keep, n_pairs = overlap_drop(np.asarray(hipp_ep[:, :, best_j], dtype=np.float64))
        flags.append({"network_id": net["network_id"], "patient_id": net["patient_id"], "n_epochs": int(hipp_ep.shape[0]),
                      "n_overlap_pairs": n_pairs, "n_dropped_overlap": int((~keep).sum())})
        if n_pairs == 0:
            continue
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
            dr = {k: inf["surrogate_draws"][k] for k in ("total", "NT", "NT_tau")}
        else:
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q_k, include_loose_cones=False)
            obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
            sg = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q_k, n_perm=S["n_perm"], seed=seed)
            dr = {"total": V.pca_total_surrogates(Yb, Hb, folds, q_k, S["n_perm"], seed), "NT": sg["surrogate_draws"]["NT"], "NT_tau": sg["surrogate_draws"]["NT_tau"]}
        rows.append({"id": net["network_id"], "network_id": net["network_id"], "patient_id": net["patient_id"], "n_trials": L_k, "q": q_k,
                     "obs": obs, "null": {k: V.null_summary(obs[k], dr[k]) for k in dr}})
        draws.append(dr)
        V.log(f"  [qc/Koessler] {net['network_id']} no-overlap: L={L_k} tot={obs['total']*100:.2f}% NT_tau={obs['NT_tau']*100:.2f}%")
    return {"flags": flags, "no_overlap_networks": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    S = {"n_perm": 24, "n_mc": 2000, "max_subjects": 2} if args.smoke else {"n_perm": 400, "n_mc": 100000, "max_subjects": None}
    out_dir = ROOT / "results" / ("primary_smoke" if args.smoke else "primary")
    assert_output_path_safe(out_dir)
    out_path = out_dir / "ied_epoch_screening_results.json"
    if out_path.exists():
        V.log(f"[skip] {out_path} exists (never overwritten)")
        return 0
    primary_ied = json.loads((ROOT / "results" / "primary" / "primary_ied.json").read_text(encoding="utf-8"))["result"]
    prov = V.provenance("smoke" if args.smoke else "full", S)
    prov["script"] = "analysis/ied_epoch_screening.py"
    prov["script_sha256"] = V.file_sha256(Path(__file__))
    t0 = time.time()
    res = {"zauli": run_zauli(S, primary_ied), "koessler_overlap": run_koessler_overlap(S, primary_ied)}
    prov["runtime_s"] = round(time.time() - t0, 1)
    V.write_new_json(out_path, {"provenance": prov, "result": res})
    V.log(f"[done] IED QC in {prov['runtime_s']:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
