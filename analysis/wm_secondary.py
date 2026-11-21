"""Secondary working-memory analyses on common trial sets (follows primary_analyses.py --modules wm).

  * band profile: five canonical bands, total / N_T / N_{T,tau}, on the patient's hippocampal common trial set
    (identical to the primary `wm` set; checked against its broadband totals);
  * paired ROI comparison: for each comparator ROI (amygdala, entorhinal, lateral temporal; <= 2 pairs) the hippocampal
    and comparator pairs are evaluated on one joint trial set (trials clean on every hippocampal and comparator pair),
    for all hippocampal pairs (S0) and for name- and hemisphere-consistent pairs (S1);
  * rank sensitivity and ipsilateral subspace, common 8-channel subset, and the first pair alone.

Point estimates use `cv_decompose`; group tests are patient-level sign-flip tests.
Output: results/primary/wm_secondary_results.json (--smoke: results/primary_smoke/, two patients).

Usage:
    python analysis/wm_secondary.py --smoke
    python analysis/wm_secondary.py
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import primary_analyses as V  # helpers only (log, write_new_json, rms, anatomy audit); its modules are not run
from recoverability import assert_output_path_safe
from recoverability.crossval import cv_decompose
from recoverability.derivations import apply_avg_ref, detect_clean_epochs, harmonize_epoch_pair
from recoverability.spectra import multitaper_fft
from recoverability.stats import bootstrap_ci, sign_flip_test

ROIS_CMP = ("Amyg", "EC", "LatTemp")
SMOKE_SUBJECTS = ("sub-01", "sub-15")
BROAD = (2.0, 45.0)


def load_subspaces() -> tuple[dict, dict]:
    """Forward-subspace bases for every (montage, hemisphere): r* basis and the full ordered basis (rank sensitivity)."""
    npz = np.load(ROOT / "results" / "forward_subspaces" / "montage_subspaces_50hcp.npz")
    meta = json.loads((ROOT / "results" / "forward_subspaces" / "subspace_summary.json").read_text(encoding="utf-8"))
    out = {}
    for row in meta["subspaces"]:
        tag_h = f"{row['tag']}_{row['hemisphere']}"
        out[(row["montage_key"], row["hemisphere"])] = {
            "r": np.asarray(npz[f"{tag_h}__basis_r_star"], dtype=np.float64),
            "all": np.asarray(npz[f"{tag_h}__basis_all"], dtype=np.float64),
        }
    return meta, out


def shared_sorted(pair_sets: list[dict]) -> list[str]:
    """Pairs present in every session, pure-ROI pairs first, then by name (same rule as the baseline and primary `wm` analyses)."""
    if not pair_sets:
        return []
    shared = set.intersection(*(set(ps.keys()) for ps in pair_sets))
    return sorted(shared, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))


def build_set(ses: list[dict], keys: list[tuple]) -> dict | None:
    """Trials clean on every pair in `keys`; per-session scalar RMS scaling and 4 contiguous blocks with guard gap
    (identical construction to primary `wm_patient`)."""
    fb_y = [[] for _ in range(4)]
    fb_h = {k: [[] for _ in range(4)] for k in keys}
    n_clean = 0
    for s in ses:
        m = np.logical_and.reduce([s["masks"][k] for k in keys])
        n_clean += int(m.sum())
        if m.sum() < 12:
            continue
        yc = s["yf"][m]
        yc = yc / (V.rms(yc) + 1e-12)
        hc = {k: s["h"][k][m] / (V.rms(s["h"][k][m]) + 1e-12) for k in keys}
        n_s = yc.shape[0]
        guard = 1 if n_s >= 20 else 0
        b_sz = (n_s - 3 * guard) // 4
        if b_sz < 2:
            continue
        for kf in range(4):
            st = kf * (b_sz + guard)
            fb_y[kf].append(yc[st:st + b_sz])
            for k in keys:
                fb_h[k][kf].append(hc[k][st:st + b_sz])
    if not fb_y[0]:
        return None
    y = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
    h = {k: np.concatenate([np.concatenate(b, axis=0) for b in fb_h[k]], axis=0) for k in keys}
    return {"y": y, "h": h, "L": int(y.shape[0]), "n_clean": n_clean}


class Tapers:
    """Scalp tapers computed once per trial set; depth tapers per pair (NW 2.5, K 4, as in the baseline and primary analyses)."""

    def __init__(self, y: np.ndarray, fs: float):
        self.fs = fs
        self.yr, _ = apply_avg_ref(y)
        self.Y = None
        self.fq = None

    def get(self, h: np.ndarray):
        if self.Y is None:
            self.Y, Ht, self.fq = multitaper_fft(self.yr, h, self.fs, nw=2.5, k_tapers=4)
            return self.Y, Ht, self.fq
        _, Ht, _ = multitaper_fft(self.yr[:, :, :1], h, self.fs, nw=2.5, k_tapers=4)
        return self.Y, Ht, self.fq


def cvd(Y, Ht, fq, band, basis, fold_mode):
    r = cv_decompose(Y, Ht, fq, band=tuple(band), basis=basis, fold_mode=fold_mode, max_pca_rank=None,
                     tau_max_s=0.050, include_loose_cones=False)
    return {"total": float(r["total"]), "cert_NT": float(r["cert"]["NT"]), "cert_NT_tau": float(r["cert"]["NT_tau"]),
            "cert_NA": float(r["cert"]["NA"]), "dc_NT_tau": float(r["dc"]["NT_tau"])}


def analyze_patient(sub, s_list, cfg, subs, common8_key, primary_dir):
    from recoverability.io_datasets import load_ds004752_session

    fs = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    fold_mode = cfg["crossval"]["fold_mode"]
    with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
        loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
    psets = {roi: [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == roi} for ld in loaded]
             for roi in ("Hipp",) + ROIS_CMP}
    hipp_sel = shared_sorted(psets["Hipp"])[:4]
    if not hipp_sel:
        return None
    cmp_sel = {roi: shared_sorted(psets[roi])[:2] for roi in ROIS_CMP}
    common_canon = list(loaded[0]["eeg_canonical"])
    for ld in loaded[1:]:
        common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
    m_key = "__".join(common_canon)
    B = subs[(m_key, "bilateral")]["r"]
    B_all = subs[(m_key, "bilateral")]["all"]
    r_star = int(B.shape[1])
    el = pd.read_csv(s_list[0]["ieeg_electrodes_tsv"], sep="\t")
    coords = {str(r["name"]).strip(): (float(r["x"]), float(r["y"]), float(r["z"])) for _, r in el.iterrows()}
    anatomy = [V._pair_anatomy(psets["Hipp"][0][bp], coords) for bp in hipp_sel]
    s1_mask = [V._anatomy_sets(a)["S1_name_consistent"] for a in anatomy]

    # Per-session harmonised data and per-pair clean masks (hippocampal pair 0 first, exactly as in the primary `wm` module).
    order = [("Hipp", nm) for nm in hipp_sel] + [(roi, nm) for roi in ROIS_CMP for nm in cmp_sel[roi]]
    ses = []
    for si, ld in enumerate(loaded):
        if ld["y_epochs"].shape[0] == 0:
            continue
        c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
        y_raw = ld["y_epochs"][:, :, c_idx]
        yf, h_all = None, {}
        for roi, nm in order:
            pi = psets[roi][si][nm]
            h_raw = ld["ieeg_epochs"][:, :, pi["idx1"]] - ld["ieeg_epochs"][:, :, pi["idx2"]]
            y_in = y_raw if yf is None else y_raw[:, :, :2]
            yf_j, hf_j = harmonize_epoch_pair(y_in, h_raw, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs, fmin=f_lo, fmax=f_hi)
            if yf is None:
                yf = yf_j
            h_all[(roi, nm)] = hf_j
        ses.append({"yf": yf, "h": h_all, "masks": {k: detect_clean_epochs(yf, v) for k, v in h_all.items()}})
    del loaded

    hk = [("Hipp", nm) for nm in hipp_sel]
    H = build_set(ses, hk)
    if H is None:
        return None
    T = Tapers(H["y"], fs)
    bands = cfg["canonical_bands_hz"]
    common8 = cfg["common_8ch_montage"]
    has8 = all(c in common_canon for c in common8)
    T8 = None
    if has8:
        idx8 = [common_canon.index(c) for c in common8]
        T8 = Tapers(H["y"][:, :, idx8], fs)
        B8 = subs[(common8_key, "bilateral")]["r"]
    d_avg = T.yr.shape[2]
    r_cands = sorted({max(1, r_star - 1), r_star, min(d_avg - 2, r_star + 1)})
    hpairs = []
    for k in hk:
        Y, Ht, fq = T.get(H["h"][k])
        rec = {"broadband": cvd(Y, Ht, fq, BROAD, B, fold_mode),
               "bands": {bn: cvd(Y, Ht, fq, bl, B, fold_mode) for bn, bl in bands.items()},
               "rank_sensitivity": {str(r): cvd(Y, Ht, fq, BROAD, B_all[:, :r], fold_mode)["cert_NA"] for r in r_cands}}
        pi0 = psets["Hipp"][0][k[1]]
        hemi = "left" if float(pi0["mid_mni"][0]) < 0 else "right"
        Bi = subs.get((m_key, hemi))
        rec["ipsilateral_NA_cert"] = cvd(Y, Ht, fq, BROAD, Bi["r"], fold_mode)["cert_NA"] if Bi is not None else None
        if has8:
            Y8, Ht8, fq8 = T8.get(H["h"][k])
            rec["common8"] = cvd(Y8, Ht8, fq8, BROAD, B8, fold_mode)
        hpairs.append(rec)

    # Consistency check against the primary `wm` per-patient record (same trials, same estimator family).
    check = None
    pj = primary_dir / "wm_patients" / f"{sub}.json"
    if pj.exists():
        prev = json.loads(pj.read_text(encoding="utf-8"))
        primary_tot = prev["pair_obs"]["total"]
        check = {"primary_L": prev["n_trials_retained_common"], "L": H["L"], "primary_pairs": prev["pairs"], "pairs": hipp_sel,
                 "max_abs_diff_total": float(max(abs(a["broadband"]["total"] - b) for a, b in zip(hpairs, primary_tot)))}

    roi_out = {}
    for roi in ROIS_CMP:
        if not cmp_sel[roi]:
            continue
        ck = [(roi, nm) for nm in cmp_sel[roi]]
        J = build_set(ses, hk + ck)
        if J is None:
            roi_out[roi] = {"pairs": cmp_sel[roi], "skipped": "joint trial set empty after session rules"}
            continue
        TJ = Tapers(J["y"], fs)
        hip_j = [cvd(*TJ.get(J["h"][k]), BROAD, B, fold_mode) for k in hk]
        roi_j = [cvd(*TJ.get(J["h"][k]), BROAD, B, fold_mode) for k in ck]
        roi_out[roi] = {"pairs": cmp_sel[roi], "L_joint": J["L"], "n_clean_joint": J["n_clean"],
                        "hipp_on_joint": hip_j, "roi_on_joint": roi_j}

    split = "Discovery" if int(sub.split("-")[1]) <= 5 else "Evaluation"
    return {"subject": sub, "split": split, "n_eeg_channels": len(common_canon), "full_montage": len(common_canon) >= 18,
            "r_star": r_star, "hipp_pairs": hipp_sel, "anatomy": anatomy, "s1_mask": s1_mask, "L_H": H["L"],
            "n_clean_H": H["n_clean"], "hipp_pairs_on_H": hpairs, "roi": roi_out, "primary_check": check}


def _pm(vals, mask=None):
    v = np.asarray(vals, dtype=np.float64)
    m = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
    return float(np.mean(v[m])) if m.any() else None


def _desc(x):
    x = np.asarray([v for v in x if v is not None], dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    sf = sign_flip_test(x, "greater")
    return {"n": int(x.size), "mean": float(x.mean()), "sem": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else None,
            "median": float(np.median(x)), "ci95": bootstrap_ci(x), "n_positive": int((x > 0).sum()), "p_sign_flip_greater": sf["p_value"],
            "values": x.tolist()}


def _paired(a, b):
    """Contrast b - a (comparator minus hippocampus); one-sided 'greater' (baseline rule) and two-sided."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if d.size == 0:
        return {"n": 0}
    g = sign_flip_test(d, "greater")
    t = sign_flip_test(d, "two-sided")
    return {"n": int(d.size), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "n_comparator_higher": int((d > 0).sum()),
            "p_greater": g["p_value"], "p_two_sided": t["p_value"], "hipp_mean": float(np.mean(a)), "comparator_mean": float(np.mean(b))}


def summarize(recs, baseline, r2_prev, bands_cfg):
    out = {}
    sets = {"S0_all": lambda r: None, "S1_name_consistent": lambda r: r["s1_mask"]}
    # Band profile
    bp = {}
    for sname, mk in sets.items():
        blk = {}
        for bn in bands_cfg:
            blk[bn] = {k: _desc([_pm([p["bands"][bn][k] for p in r["hipp_pairs_on_H"]], mk(r)) for r in recs])
                       for k in ("total", "cert_NT", "cert_NT_tau")}
        bp[sname] = blk
    old = {bn: {k: float(np.mean([p["bands"][bn][k] for p in baseline])) for k in ("total", "cert_NT", "cert_NT_tau")} for bn in bands_cfg}
    bp["wm_baseline_per_pair_trial_sets"] = old
    out["band_profile"] = bp
    # Broadband on H (sanity) and single first pair
    out["broadband_H_total"] = _desc([_pm([p["broadband"]["total"] for p in r["hipp_pairs_on_H"]]) for r in recs])
    out["single_first_pair"] = {k: _desc([r["hipp_pairs_on_H"][0]["broadband"][k] for r in recs]) for k in ("total", "cert_NT_tau")}
    out["single_first_pair"]["previous_R2_reconciled"] = {"total": float(np.mean([p["first_pair_R2_total"] for p in r2_prev])),
                                                          "cert_NT_tau": float(np.mean([p["first_pair_NT_tau"] for p in r2_prev]))}
    # Common 8-channel subset
    c8 = [r for r in recs if r["hipp_pairs_on_H"][0].get("common8")]
    out["common8"] = {k: _desc([_pm([p["common8"][k] for p in r["hipp_pairs_on_H"]]) for r in c8]) for k in ("total", "cert_NT_tau", "cert_NT")}
    out["common8"]["baseline"] = {k: float(np.mean([np.mean([pr["common8"][k] for pr in p["pairs"] if pr.get("common8")]) for p in baseline
                                                  if any(pr.get("common8") for pr in p["pairs"])])) for k in ("total", "cert_NT_tau")}
    # Rank sensitivity (full montage)
    full = [r for r in recs if r["full_montage"]]
    rk = sorted({k for r in full for k in r["hipp_pairs_on_H"][0]["rank_sensitivity"]}, key=int)
    out["rank_sensitivity_full_montage"] = {k: _desc([_pm([p["rank_sensitivity"][k] for p in r["hipp_pairs_on_H"] if k in p["rank_sensitivity"]])
                                                      for r in full if any(k in p["rank_sensitivity"] for p in r["hipp_pairs_on_H"])]) for k in rk}
    out["rank_sensitivity_full_montage"]["ipsilateral"] = _desc([_pm([p["ipsilateral_NA_cert"] for p in r["hipp_pairs_on_H"]
                                                                     if p["ipsilateral_NA_cert"] is not None]) for r in full])
    # Paired ROI comparison on joint trial sets
    roi = {}
    for sname, mk in sets.items():
        blk = {}
        for rn in ROIS_CMP:
            pats = [r for r in recs if rn in r["roi"] and "hipp_on_joint" in r["roi"][rn]
                    and _pm([0.0] * len(r["hipp_pairs"]), mk(r)) is not None]
            res = {"n_patients": len(pats), "subjects": [r["subject"] for r in pats]}
            for k in ("total", "dc_NT_tau", "cert_NT_tau"):
                a = [_pm([p[k] for p in r["roi"][rn]["hipp_on_joint"]], mk(r)) for r in pats]
                b = [_pm([p[k] for p in r["roi"][rn]["roi_on_joint"]]) for r in pats]
                res[k] = _paired(a, b)
            res["median_L_joint"] = float(np.median([r["roi"][rn]["L_joint"] for r in pats])) if pats else None
            blk[rn] = res
        roi[sname] = blk
    sc = {}
    for rn in ROIS_CMP:
        pp = [p for p in baseline if rn in p["roi_controls"]]
        sc[rn] = {"n": len(pp), "total": float(np.mean([p["roi_controls"][rn]["total"] for p in pp])) if pp else None,
                  "dc_NT_tau": float(np.mean([p["roi_controls"][rn]["dc_NT_tau"] for p in pp])) if pp else None}
    roi["wm_baseline_per_pair_trial_sets"] = {"comparators": sc, "LatTemp_minus_Hipp_total_p_greater": 0.20556640625}
    out["roi_comparison"] = roi
    out["primary_consistency"] = {"max_abs_diff_total": max([r["primary_check"]["max_abs_diff_total"] for r in recs if r["primary_check"]], default=None),
                             "L_mismatch": [r["subject"] for r in recs if r["primary_check"] and r["primary_check"]["primary_L"] != r["primary_check"]["L"]],
                             "pair_mismatch": [r["subject"] for r in recs if r["primary_check"] and r["primary_check"]["primary_pairs"] != r["primary_check"]["pairs"]]}
    return out


def main() -> int:
    from recoverability.io_datasets import list_ds004752_sessions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="two patients; writes to results/primary_smoke")
    args = ap.parse_args()
    out_dir = ROOT / "results" / ("primary_smoke" if args.smoke else "primary")
    assert_output_path_safe(out_dir)
    out_path = out_dir / "wm_secondary_results.json"
    if out_path.exists():
        V.log(f"[skip] {out_path} exists (never overwritten)")
        return 0
    cfg = json.loads((ROOT / "configs" / "confirm_frozen.json").read_text(encoding="utf-8"))
    meta, subs = load_subspaces()
    baseline = json.loads((ROOT / "results" / "wm_baseline" / "wm_baseline_all14_pooled_results.json").read_text(encoding="utf-8"))["patients"]
    r2_prev = json.loads((ROOT / "results" / "calibration" / "r2_wm_reconciled.json").read_text(encoding="utf-8"))["patients"]
    primary_dir = ROOT / "results" / "primary"
    by_sub: dict[str, list[dict]] = {}
    for s in list_ds004752_sessions():
        by_sub.setdefault(s["subject"], []).append(s)
    prov = V.provenance("smoke" if args.smoke else "full", {"smoke_subjects": SMOKE_SUBJECTS if args.smoke else None})
    prov["script"] = "analysis/wm_secondary.py"
    prov["script_sha256"] = V.file_sha256(Path(__file__))
    t_all = time.time()
    recs, skipped = [], []
    for sub, s_list in sorted(by_sub.items()):
        if args.smoke and sub not in SMOKE_SUBJECTS:
            continue
        t0 = time.time()
        rec = analyze_patient(sub, s_list, cfg, subs, meta["common8_key"], primary_dir)
        if rec is None:
            skipped.append(sub)
            V.log(f"  [secondary] {sub} skipped (no hippocampal pairs / trials)")
            continue
        recs.append(rec)
        chk = rec["primary_check"]
        V.log(f"  [secondary] {sub} done in {time.time()-t0:.0f}s (L_H={rec['L_H']}, rois="
              + ",".join(f"{k}:L={v.get('L_joint')}" for k, v in rec["roi"].items())
              + (f", primary max|dTotal|={chk['max_abs_diff_total']:.2e}, L match={chk['primary_L'] == chk['L']}" if chk else ", no primary record") + ")")
    out = {"patients": recs, "skipped_subjects": skipped, "summary": summarize(recs, baseline, r2_prev, cfg["canonical_bands_hz"])}
    prov["runtime_s"] = round(time.time() - t_all, 1)
    V.write_new_json(out_path, {"provenance": prov, "result": out})
    V.log(f"[done] secondary WM analyses in {prov['runtime_s']:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
