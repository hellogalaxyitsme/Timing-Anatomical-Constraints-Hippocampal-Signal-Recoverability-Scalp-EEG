"""Baseline working-memory decomposition (OpenNeuro ds004752) with a frozen-configuration workflow.

  --split dev          discovery cohort (sub-01..05)
  --freeze-config      write configs/confirm_frozen.json and its SHA-256 lock from configs/dev_config.json
  --split confirm      evaluation cohort (sub-06..15; requires a valid SHA-256 lock), then the pooled 14-patient summary

This analysis uses pair-specific trial sets. The reported working-memory analysis, on one common trial set per
patient, is the `wm` module of primary_analyses.py.

Output: results/wm_baseline/.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recoverability import assert_output_path_safe
from recoverability.derivations import (
    canonical_channel_name,
    apply_avg_ref,
    harmonize_epoch_pair,
    detect_clean_epochs,
)
from recoverability.spectra import multitaper_fft, extract_band_envelopes
from recoverability.crossval import cv_decompose
from recoverability.surrogates import run_surrogate_inference
from recoverability.io_datasets import list_ds004752_sessions, load_ds004752_session
from recoverability.forward_subspace import build_montage_forward_subspace
from recoverability.stats import sign_flip_test, bootstrap_ci, holm_bonferroni


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_config() -> int:
    src = ROOT / "configs" / "dev_config.json"
    dst = ROOT / "configs" / "confirm_frozen.json"
    sha_file = ROOT / "configs" / "confirm_frozen.sha256"
    assert_output_path_safe(dst)
    assert_output_path_safe(sha_file)
    cfg = json.loads(src.read_text(encoding="utf-8"))
    cfg["version"] = "1.0.0-FROZEN-CONFIRM"
    dst.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    digest = file_sha256(dst)
    sha_file.write_text(f"{digest}  confirm_frozen.json\n", encoding="utf-8")
    print(f"[config-freeze] Frozen {dst.name} with SHA-256 = {digest}")
    return 0


def load_subspace_lookup() -> tuple[dict, dict]:
    sub_dir = ROOT / "results" / "forward_subspaces"
    meta = json.loads((sub_dir / "subspace_summary.json").read_text(encoding="utf-8"))
    npz = np.load(sub_dir / "montage_subspaces_50hcp.npz")
    by_key_hemi = {}
    for row in meta["subspaces"]:
        tag_h = f"{row['tag']}_{row['hemisphere']}"
        by_key_hemi[(row["montage_key"], row["hemisphere"])] = {
            "info": row,
            "basis_all": np.asarray(npz[f"{tag_h}__basis_all"], dtype=np.float64),
            "basis_r_star": np.asarray(npz[f"{tag_h}__basis_r_star"], dtype=np.float64),
        }
    return meta, by_key_hemi


def pool_subject_roi_epochs(
    sub_sessions: list[dict],
    roi: str,
    cfg: dict,
) -> list[dict]:
    """Pool clean harmonized 200 Hz epochs across sessions per bipolar contact pair for one patient.

    Applies scalar-only session RMS standardization (preserving exact scalp spatial geometry and
    all null subspaces by Theorem 3(4)) before concatenating contiguous session blocks.
    """
    loaded = [load_ds004752_session(s, only_artifact_free=True) for s in sub_sessions]
    if not loaded:
        return []

    # Check common EEG channel intersection across sessions of this patient
    common_canon = list(loaded[0]["eeg_canonical"])
    for ld in loaded[1:]:
        common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
    if len(common_canon) < 6:
        return []

    # Discover bipolar pairs of target ROI present across all sessions
    pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == roi} for ld in loaded]
    shared_bipolar = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets))) if pair_sets else []
    if not shared_bipolar:
        return []

    fs_t = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    pooled_pairs = []

    for bp_name in shared_bipolar:
        fold_buckets_y = [[], [], [], []]
        fold_buckets_h = [[], [], [], []]
        p_ref = pair_sets[0][bp_name]
        for ld, ps in zip(loaded, pair_sets):
            if ld["y_epochs"].shape[0] == 0:
                continue
            p_info = ps[bp_name]
            c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
            y_raw = ld["y_epochs"][:, :, c_idx]
            h_raw = ld["ieeg_epochs"][:, :, p_info["idx1"]] - ld["ieeg_epochs"][:, :, p_info["idx2"]]

            yf, hf = harmonize_epoch_pair(y_raw, h_raw, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
            clean = detect_clean_epochs(yf, hf)
            if clean.sum() < 12:
                continue
            yc, hc = yf[clean], hf[clean]
            # Global scalar normalization per session (Theorem 3(4) invariant)
            sy = float(np.sqrt(np.mean(yc ** 2))) + 1e-12
            sh = float(np.sqrt(np.mean(hc ** 2))) + 1e-12
            yc = yc / sy
            hc = hc / sh

            # Split session into 4 equal-sized contiguous sub-blocks (with 1-trial guard drop when L >= 20)
            n_ses = yc.shape[0]
            guard = 1 if n_ses >= 20 else 0
            b_sz = (n_ses - 3 * guard) // 4
            if b_sz < 2:
                continue
            for k_f in range(4):
                st_k = k_f * (b_sz + guard)
                ed_k = st_k + b_sz
                fold_buckets_y[k_f].append(yc[st_k:ed_k])
                fold_buckets_h[k_f].append(hc[st_k:ed_k])

        if not fold_buckets_y[0]:
            continue
        # Concatenate bucket 0..3 in order so `contiguous` 4-fold split gives exact equal-size,
        # session-stratified contiguous folds (zero cross-day Syy mismatch & zero adjacent-trial leakage)
        y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fold_buckets_y], axis=0)
        h_cat = np.concatenate([np.concatenate(b, axis=0) for b in fold_buckets_h], axis=0)
        if y_cat.shape[0] < 20:
            continue
        pooled_pairs.append(
            {
                "bipolar_name": bp_name,
                "roi": roi,
                "pure_roi": bool(p_ref["pure_roi"]),
                "mid_mni": p_ref["mid_mni"],
                "hemisphere": "left" if float(p_ref["mid_mni"][0]) < 0 else "right",
                "eeg_canonical": common_canon,
                "y_epochs": y_cat,
                "h_epochs": h_cat,
                "n_trials": int(y_cat.shape[0]),
            }
        )
    # Prefer pure_roi pairs first
    pooled_pairs.sort(key=lambda d: (not d["pure_roi"], d["bipolar_name"]))
    return pooled_pairs


def analyze_subject(
    sub: str,
    sub_sessions: list[dict],
    cfg: dict,
    subspace_lookup: dict,
    common8_key: str,
    n_perm: int,
) -> dict | None:
    hipp_pairs = pool_subject_roi_epochs(sub_sessions, "Hipp", cfg)
    if not hipp_pairs:
        return None

    fs = float(cfg["fs_target_hz"])
    mt_8s = cfg["multitaper"]["full_trial_8s"]
    mt_ph = cfg["multitaper"]["phase_window_2s_3s"]
    bands = cfg["canonical_bands_hz"]

    pair_results = []
    # Analyze up to 4 hippocampal bipolar pairs per patient and average within patient (patient is the unit)
    for p_item in hipp_pairs[:4]:
        y_ep = p_item["y_epochs"]
        h_ep = p_item["h_epochs"]
        canon = p_item["eeg_canonical"]
        m_key = "__".join(canon)
        yr, _ = apply_avg_ref(y_ep)

        if (m_key, "bilateral") not in subspace_lookup:
            for hm in ("bilateral", "left", "right"):
                sr_dyn = build_montage_forward_subspace(
                    canon,
                    hemisphere=hm,
                    variance_target=cfg["forward_subspace"]["variance_target"],
                    max_rank_full=cfg["forward_subspace"]["max_rank_full_montage"],
                    max_rank_sparse=cfg["forward_subspace"]["max_rank_sparse_montage"],
                )
                subspace_lookup[(m_key, hm)] = {
                    "basis_all": sr_dyn["basis_all"],
                    "basis_r_star": sr_dyn["basis_r_star"],
                }

        B_bilat = subspace_lookup[(m_key, "bilateral")]["basis_r_star"]
        B_all = subspace_lookup[(m_key, "bilateral")]["basis_all"]
        r_star = B_bilat.shape[1]
        B_ipsi = subspace_lookup[(m_key, p_item["hemisphere"])]["basis_r_star"]

        Yt, Ht, fq = multitaper_fft(yr, h_ep, fs, nw=mt_8s["nw"], k_tapers=mt_8s["k_tapers"])
        inf_broad = run_surrogate_inference(
            Yt, Ht, fq, band=tuple(cfg["broadband_hz"]), basis=B_bilat,
            fold_mode=cfg["crossval"]["fold_mode"], max_pca_rank=None,
            tau_max_s=cfg["crossval"]["tau_max_s"], n_perm=n_perm,
            seed=cfg["surrogates"]["seed"], device="auto",
        )

        # Canonical frequency bands (using exact same tapers)
        band_res = {}
        for b_name, b_lim in bands.items():
            b_cv = cv_decompose(Yt, Ht, fq, band=tuple(b_lim), basis=B_bilat, fold_mode=cfg["crossval"]["fold_mode"], max_pca_rank=None)
            band_res[b_name] = {
                "total": b_cv["total"],
                "cert_NT": b_cv["cert"]["NT"],
                "cert_NT_tau": b_cv["cert"]["NT_tau"],
                "cert_NA": b_cv["cert"]["NA"],
                "cert_NAT": b_cv["cert"]["NAT"],
                "dc_NA": b_cv["dc"]["NA"],
                "dc_NT_tau": b_cv["dc"]["NT_tau"],
            }

        # Subspace rank sensitivity (r* - 1, r*, r* + 1) & ipsilateral sheet check
        sens_ranks = {}
        for r_cand in sorted({max(1, r_star - 1), r_star, min(yr.shape[2] - 2, r_star + 1)}):
            sr = cv_decompose(Yt, Ht, fq, band=tuple(cfg["broadband_hz"]), basis=B_all[:, :r_cand], include_loose_cones=False, max_pca_rank=None)
            sens_ranks[str(r_cand)] = {"cert_NA": sr["cert"]["NA"], "cert_NAT": sr["cert"]["NAT"]}
        ipsi_cv = cv_decompose(Yt, Ht, fq, band=tuple(cfg["broadband_hz"]), basis=B_ipsi, include_loose_cones=False, max_pca_rank=None)

        # Common 8-channel intersection comparison
        common8 = cfg["common_8ch_montage"]
        c8_res = None
        if all(c in canon for c in common8):
            idx8 = [canon.index(c) for c in common8]
            yr8, _ = apply_avg_ref(y_ep[:, :, idx8])
            B8 = subspace_lookup[(common8_key, "bilateral")]["basis_r_star"]
            Yt8, Ht8, fq8 = multitaper_fft(yr8, h_ep, fs, nw=mt_8s["nw"], k_tapers=mt_8s["k_tapers"])
            cv8 = cv_decompose(Yt8, Ht8, fq8, band=tuple(cfg["broadband_hz"]), basis=B8, max_pca_rank=None)
            c8_res = {"total": cv8["total"], "cert_NT": cv8["cert"]["NT"], "cert_NT_tau": cv8["cert"]["NT_tau"], "cert_NA": cv8["cert"]["NA"]}

        # Task-phase windows (H4): Encoding [0,2]s vs Maintenance [2,5]s & matched [2.5,4.5]s
        phase_res = {}
        for ph_name, (t0, t1) in cfg["task_windows_s"].items():
            if ph_name == "full_trial":
                continue
            i0, i1 = int(round(t0 * fs)), int(round(t1 * fs))
            Yt_p, Ht_p, fq_p = multitaper_fft(yr[:, i0:i1, :], h_ep[:, i0:i1], fs, nw=mt_ph["nw"], k_tapers=mt_ph["k_tapers"])
            cv_p = cv_decompose(Yt_p, Ht_p, fq_p, band=tuple(cfg["broadband_hz"]), basis=B_bilat, max_pca_rank=None)
            cv_p_th = cv_decompose(Yt_p, Ht_p, fq_p, band=(4.0, 8.0), basis=B_bilat, max_pca_rank=None)
            phase_res[ph_name] = {
                "broadband": {"total": cv_p["total"], "cert_NT": cv_p["cert"]["NT"], "cert_NT_tau": cv_p["cert"]["NT_tau"], "cert_NA": cv_p["cert"]["NA"], "dc_NA": cv_p["dc"]["NA"], "dc_NT_tau": cv_p["dc"]["NT_tau"]},
                "theta": {"total": cv_p_th["total"], "cert_NT": cv_p_th["cert"]["NT"], "cert_NT_tau": cv_p_th["cert"]["NT_tau"], "cert_NA": cv_p_th["cert"]["NA"], "dc_NA": cv_p_th["dc"]["NA"]},
            }

        # Envelope-level theta power modulation decomposition (Section 4.7; modulation band 0.5-10 Hz)
        yp_th, hp_th = extract_band_envelopes(y_ep, h_ep, fs, carrier_band=(4.0, 8.0))
        ypr_th, _ = apply_avg_ref(yp_th)
        Yt_env, Ht_env, fq_env = multitaper_fft(ypr_th, hp_th, fs, nw=2.0, k_tapers=3)
        inf_env = run_surrogate_inference(
            Yt_env, Ht_env, fq_env, band=(0.5, 10.0), basis=None,
            fold_mode=cfg["crossval"]["fold_mode"], max_pca_rank=None,
            tau_max_s=0.250, n_perm=min(n_perm, 500), seed=cfg["surrogates"]["seed"] + 7, device="auto",
        )

        pair_results.append(
            {
                "bipolar_name": p_item["bipolar_name"],
                "hemisphere": p_item["hemisphere"],
                "n_trials": p_item["n_trials"],
                "r_star": r_star,
                "broadband": {
                    "total": inf_broad["total"],
                    "cert": inf_broad["cert"],
                    "cert_debiased": inf_broad["cert_debiased"],
                    "dc": inf_broad["dc"],
                    "synergy_AT_loose": inf_broad.get("synergy_AT_loose", 0.0),
                    "pvals": inf_broad["pvals"],
                    "tau_median_ms": float(inf_broad["tau_median_s"] * 1000.0),
                },
                "bands": band_res,
                "rank_sensitivity": sens_ranks,
                "ipsilateral_NA_cert": ipsi_cv["cert"]["NA"],
                "common8": c8_res,
                "task_phases": phase_res,
                "theta_envelope_4_8Hz": {
                    "total": inf_env["total"],
                    "cert_NT": inf_env["cert"]["NT"],
                    "cert_NT_tau": inf_env["cert"]["NT_tau"],
                    "cert_NT_loose_debiased": inf_env["cert_debiased"]["NT_loose"],
                    "pvals": inf_env["pvals"],
                },
            }
        )

    # Also evaluate secondary ROIs (Amyg, EC, and superficial LatTemp shaft control)
    roi_controls = {}
    for sec_roi in ("Amyg", "EC", "LatTemp"):
        sec_pairs = pool_subject_roi_epochs(sub_sessions, sec_roi, cfg)[:2]
        if sec_pairs:
            s_vals = []
            for sp in sec_pairs:
                yr_s, _ = apply_avg_ref(sp["y_epochs"])
                Yt_s, Ht_s, fq_s = multitaper_fft(yr_s, sp["h_epochs"], fs, nw=mt_8s["nw"], k_tapers=mt_8s["k_tapers"])
                m_k = "__".join(sp["eeg_canonical"])
                B_h = subspace_lookup[(m_k, "bilateral")]["basis_r_star"]
                cv_s = cv_decompose(Yt_s, Ht_s, fq_s, band=tuple(cfg["broadband_hz"]), basis=B_h, max_pca_rank=None)
                s_vals.append(
                    {
                        "total": cv_s["total"],
                        "cert_NT": cv_s["cert"]["NT"],
                        "cert_NT_tau": cv_s["cert"]["NT_tau"],
                        "cert_NA_hipp": cv_s["cert"]["NA"],
                        "dc_NT_tau": cv_s["dc"]["NT_tau"],
                    }
                )
            roi_controls[sec_roi] = {
                k: float(np.mean([x[k] for x in s_vals])) for k in s_vals[0]
            }

    # Aggregate patient-level hippocampal summary across contacts
    def _m(fn):
        return float(np.mean([fn(pr) for pr in pair_results]))

    full_montage = len(hipp_pairs[0]["eeg_canonical"]) >= cfg["forward_subspace"]["full_montage_min_channels"]
    pat_summary = {
        "subject": sub,
        "n_eeg_channels": len(hipp_pairs[0]["eeg_canonical"]),
        "full_montage": full_montage,
        "n_hipp_pairs_analyzed": len(pair_results),
        "n_trials": pair_results[0]["n_trials"],
        "r_star": pair_results[0]["r_star"],
        "R2_total": _m(lambda p: p["broadband"]["total"]),
        "min_pval_total": float(min(p["broadband"]["pvals"]["total"] for p in pair_results)),
        "cert_NT": _m(lambda p: p["broadband"]["cert"]["NT"]),
        "cert_NT_tau": _m(lambda p: p["broadband"]["cert"]["NT_tau"]),
        "cert_NT_loose_debiased": _m(lambda p: p["broadband"]["cert_debiased"]["NT_loose"]),
        "cert_NA": _m(lambda p: p["broadband"]["cert"]["NA"]),
        "cert_NA_robust": _m(lambda p: p["broadband"]["cert"]["NA_robust"]),
        "cert_NAT": _m(lambda p: p["broadband"]["cert"]["NAT"]),
        "cert_NAT_loose_debiased": _m(lambda p: p["broadband"]["cert_debiased"]["NAT_loose"]),
        "dc_NA": _m(lambda p: p["broadband"]["dc"]["NA"]),
        "dc_NT_tau": _m(lambda p: p["broadband"]["dc"]["NT_tau"]),
        "min_pval_NT": float(min(p["broadband"]["pvals"]["NT"] for p in pair_results)),
        "min_pval_NA": float(min(p["broadband"]["pvals"]["NA"] for p in pair_results)),
        "bands": {
            b_n: {
                k: _m(lambda p, bn=b_n, kk=k: p["bands"][bn][kk])
                for k in ("total", "cert_NT", "cert_NT_tau", "cert_NA", "dc_NA", "dc_NT_tau")
            }
            for b_n in bands
        },
        "encoding_vs_maintenance": {
            "enc_total": _m(lambda p: p["task_phases"]["encoding"]["broadband"]["total"]),
            "maint_total": _m(lambda p: p["task_phases"]["maintenance_full"]["broadband"]["total"]),
            "maint2s_total": _m(lambda p: p["task_phases"]["maintenance_matched_2s"]["broadband"]["total"]),
            "enc_cert_NA": _m(lambda p: p["task_phases"]["encoding"]["broadband"]["cert_NA"]),
            "maint_cert_NA": _m(lambda p: p["task_phases"]["maintenance_full"]["broadband"]["cert_NA"]),
            "maint2s_cert_NA": _m(lambda p: p["task_phases"]["maintenance_matched_2s"]["broadband"]["cert_NA"]),
            "enc_dc_NA": _m(lambda p: p["task_phases"]["encoding"]["broadband"]["dc_NA"]),
            "maint_dc_NA": _m(lambda p: p["task_phases"]["maintenance_full"]["broadband"]["dc_NA"]),
            "maint2s_dc_NA": _m(lambda p: p["task_phases"]["maintenance_matched_2s"]["broadband"]["dc_NA"]),
            "enc_cert_NT": _m(lambda p: p["task_phases"]["encoding"]["broadband"]["cert_NT"]),
            "maint_cert_NT": _m(lambda p: p["task_phases"]["maintenance_full"]["broadband"]["cert_NT"]),
            "theta_enc_cert_NA": _m(lambda p: p["task_phases"]["encoding"]["theta"]["cert_NA"]),
            "theta_maint_cert_NA": _m(lambda p: p["task_phases"]["maintenance_full"]["theta"]["cert_NA"]),
        },
        "theta_envelope": {
            "total": _m(lambda p: p["theta_envelope_4_8Hz"]["total"]),
            "cert_NT": _m(lambda p: p["theta_envelope_4_8Hz"]["cert_NT"]),
            "cert_NT_tau": _m(lambda p: p["theta_envelope_4_8Hz"]["cert_NT_tau"]),
            "cert_NT_loose_debiased": _m(lambda p: p["theta_envelope_4_8Hz"]["cert_NT_loose_debiased"]),
            "min_pval_total": float(min(p["theta_envelope_4_8Hz"]["pvals"]["total"] for p in pair_results)),
        },
        "roi_controls": roi_controls,
        "pairs": pair_results,
    }
    return pat_summary


def compute_group_statistics(patients: list[dict]) -> dict:
    full_pats = [p for p in patients if p["full_montage"]]

    def _arr(plist, key_fn):
        return np.array([key_fn(p) for p in plist], dtype=np.float64)

    t_tot = sign_flip_test(_arr(patients, lambda p: p["R2_total"]), "greater")
    t_nt = sign_flip_test(_arr(patients, lambda p: p["cert_NT"]), "greater")
    t_nt_tau = sign_flip_test(_arr(patients, lambda p: p["cert_NT_tau"]), "greater")
    t_ntl = sign_flip_test(_arr(patients, lambda p: p["cert_NT_loose_debiased"]), "greater")
    t_na_full = sign_flip_test(_arr(full_pats, lambda p: p["cert_NA_robust"]), "greater")
    t_na_unreg_full = sign_flip_test(_arr(full_pats, lambda p: p["cert_NA"]), "greater")
    t_na_all = sign_flip_test(_arr(patients, lambda p: p["cert_NA_robust"]), "greater")
    t_nat_full = sign_flip_test(_arr(full_pats, lambda p: p["cert_NAT"]), "greater")

    # H4 paired contrasts: maintenance minus encoding
    diff_cert_na = _arr(full_pats, lambda p: p["encoding_vs_maintenance"]["maint_cert_NA"] - p["encoding_vs_maintenance"]["enc_cert_NA"])
    diff_dc_na = _arr(full_pats, lambda p: p["encoding_vs_maintenance"]["maint_dc_NA"] - p["encoding_vs_maintenance"]["enc_dc_NA"])
    diff_cert_nt = _arr(patients, lambda p: p["encoding_vs_maintenance"]["maint_cert_NT"] - p["encoding_vs_maintenance"]["enc_cert_NT"])

    # Envelope-level group tests
    env_tot = sign_flip_test(_arr(patients, lambda p: p["theta_envelope"]["total"]), "greater")
    env_nt = sign_flip_test(_arr(patients, lambda p: p["theta_envelope"]["cert_NT"]), "greater")
    env_tau = sign_flip_test(_arr(patients, lambda p: p["theta_envelope"]["cert_NT_tau"]), "greater")

    # Superficial LatTemp vs Deep Hipp direct-compatible contrast (within-patient paired)
    lt_pats = [p for p in patients if "LatTemp" in p["roi_controls"]]
    lt_vs_hipp_dc = sign_flip_test(
        _arr(lt_pats, lambda p: p["roi_controls"]["LatTemp"]["dc_NT_tau"] - p["dc_NT_tau"]), "greater"
    )
    lt_vs_hipp_tot = sign_flip_test(
        _arr(lt_pats, lambda p: p["roi_controls"]["LatTemp"]["total"] - p["R2_total"]), "greater"
    )

    holm = holm_bonferroni(
        {
            "H1_R2_total": t_tot["p_value"],
            "H2_timing_NT_tau": t_nt_tau["p_value"],
            "H3_anatomy_NA_full": t_na_full["p_value"],
        }
    )

    return {
        "n_patients_all": len(patients),
        "n_patients_full_montage": len(full_pats),
        "H1_R2_total_all": {**t_tot, "ci95": bootstrap_ci(_arr(patients, lambda p: p["R2_total"]))},
        "H1_R2_total_full_montage": {**sign_flip_test(_arr(full_pats, lambda p: p["R2_total"]), "greater"), "ci95": bootstrap_ci(_arr(full_pats, lambda p: p["R2_total"]))},
        "H2_timing_NT_strict": {**t_nt, "ci95": bootstrap_ci(_arr(patients, lambda p: p["cert_NT"]))},
        "H2_timing_NT_tau": {**t_nt_tau, "ci95": bootstrap_ci(_arr(patients, lambda p: p["cert_NT_tau"]))},
        "H2_timing_NT_loose_debiased": {**t_ntl, "ci95": bootstrap_ci(_arr(patients, lambda p: p["cert_NT_loose_debiased"]))},
        "H3_anatomy_NA_robust_full_montage": {**t_na_full, "ci95": bootstrap_ci(_arr(full_pats, lambda p: p["cert_NA_robust"]))},
        "H3_anatomy_NA_unreg_full_montage": {**t_na_unreg_full, "ci95": bootstrap_ci(_arr(full_pats, lambda p: p["cert_NA"]))},
        "H3_anatomy_NA_robust_all": {**t_na_all, "ci95": bootstrap_ci(_arr(patients, lambda p: p["cert_NA_robust"]))},
        "H3_joint_NAT_full_montage": {**t_nat_full, "ci95": bootstrap_ci(_arr(full_pats, lambda p: p["cert_NAT"]))},
        "holm_adjusted_p_H1_H3": holm,
        "H4_maint_minus_enc_cert_NA_full": sign_flip_test(diff_cert_na, "two-sided"),
        "H4_maint_minus_enc_dc_NA_full": sign_flip_test(diff_dc_na, "two-sided"),
        "H4_maint_minus_enc_cert_NT_all": sign_flip_test(diff_cert_nt, "two-sided"),
        "theta_envelope_group": {
            "total": env_tot,
            "cert_NT": env_nt,
            "cert_NT_tau": env_tau,
        },
        "superficial_LatTemp_vs_Hipp": {
            "n_paired_patients": len(lt_pats),
            "LatTemp_minus_Hipp_R2_total": lt_vs_hipp_tot,
            "LatTemp_minus_Hipp_R2_dc": lt_vs_hipp_dc,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm"], default="dev")
    ap.add_argument("--freeze-config", action="store_true")
    args = ap.parse_args()

    if args.freeze_config:
        return freeze_config()

    out_dir = ROOT / "results" / "wm_baseline"
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split == "dev":
        cfg = json.loads((ROOT / "configs" / "dev_config.json").read_text(encoding="utf-8"))
        target_subs = cfg["ds004752_splits"]["dev_patients"]
        n_perm = int(cfg["surrogates"]["n_perm_dev"])
    else:
        frozen_path = ROOT / "configs" / "confirm_frozen.json"
        sha_path = ROOT / "configs" / "confirm_frozen.sha256"
        if not (frozen_path.exists() and sha_path.exists()):
            raise RuntimeError("Frozen-config lock missing; run `--freeze-config` after reviewing dev results.")
        expected_sha = sha_path.read_text(encoding="utf-8").split()[0].strip()
        actual_sha = file_sha256(frozen_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Frozen-config SHA-256 mismatch: {actual_sha} != {expected_sha}")
        cfg = json.loads(frozen_path.read_text(encoding="utf-8"))
        target_subs = cfg["ds004752_splits"]["confirm_patients"]
        n_perm = int(cfg["surrogates"]["n_perm_confirm"])

    meta_d, subspace_lookup = load_subspace_lookup()
    common8_key = meta_d["common8_key"]
    all_sessions = list_ds004752_sessions()

    ckpt_dir = out_dir / "per_patient"
    assert_output_path_safe(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pat_results = []
    for sub in target_subs:
        ckpt_file = ckpt_dir / f"{args.split}_{sub}.json"
        if ckpt_file.exists():
            res = json.loads(ckpt_file.read_text(encoding="utf-8"))
            pat_results.append(res)
            print(f"[wm-baseline:{args.split}] Loaded checkpoint for {sub}: R2_tot={res['R2_total']:+.4f}")
            continue
        s_list = [s for s in all_sessions if s["subject"] == sub]
        print(f"[wm-baseline:{args.split}] Processing {sub} ({len(s_list)} sessions)...")
        res = analyze_subject(sub, s_list, cfg, subspace_lookup, common8_key, n_perm=n_perm)
        if res is None:
            print(f"  {sub}: 0 eligible hippocampal bipolar contacts -> skipped.")
            continue
        assert_output_path_safe(ckpt_file)
        ckpt_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        pat_results.append(res)
        print(
            f"  {sub} ({res['n_eeg_channels']}ch, L={res['n_trials']}): "
            f"R2_tot={res['R2_total']:+.4f} (p={res['min_pval_total']:.3f}) | "
            f"cert_NT={res['cert_NT']:+.4f}, cert_NT_tau={res['cert_NT_tau']:+.4f}, "
            f"cert_NA_rob={res['cert_NA_robust']:+.5f}, cert_NA_unreg={res['cert_NA']:+.4f} | "
            f"env_tot={res['theta_envelope']['total']:+.4f}"
        )

    grp = compute_group_statistics(pat_results)
    payload = {
        "split": args.split,
        "config_version": cfg["version"],
        "group_statistics": grp,
        "patients": pat_results,
    }

    if args.split == "dev":
        n_sig_wf = sum(1 for p in pat_results if p["min_pval_total"] < 0.05)
        n_sig_env = sum(1 for p in pat_results if p["theta_envelope"]["min_pval_total"] < 0.05)
        payload["dev_summary"] = {
            "n_dev_patients": len(pat_results),
            "n_sig_waveform_p05": n_sig_wf,
            "n_sig_theta_envelope_p05": n_sig_env,
            "waveform_pass_ge_3_of_5": bool(n_sig_wf >= 3),
            "envelope_fallback_available": bool(n_sig_env >= 3),
        }
        out_file = out_dir / "wm_baseline_dev_results.json"
        assert_output_path_safe(out_file)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[wm-baseline:dev] development-cohort summary: {payload['dev_summary']}")
    else:
        out_file = out_dir / "wm_baseline_confirm_results.json"
        assert_output_path_safe(out_file)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Also combine frozen dev + confirm for full 14-patient cohort report
        dev_file = out_dir / "wm_baseline_dev_results.json"
        if dev_file.exists():
            dev_data = json.loads(dev_file.read_text(encoding="utf-8"))
            all_14 = dev_data["patients"] + pat_results
            pooled_payload = {
                "cohort": "all_14_hippocampal_patients",
                "group_statistics": compute_group_statistics(all_14),
                "patients": all_14,
            }
            p_file = out_dir / "wm_baseline_all14_pooled_results.json"
            assert_output_path_safe(p_file)
            p_file.write_text(json.dumps(pooled_payload, indent=2), encoding="utf-8")
            print(f"[wm-baseline:all14] Saved full 14-patient summary to {p_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
