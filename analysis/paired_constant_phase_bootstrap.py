"""Paired patient-level percentile bootstrap (200,000 draws) and leave-one-patient-out
analysis contrasting strictly real (N_T), zero-delay constant-phase (N_{T,0}), and
affine-delay (N_{T,tau}, tau_max = 50 ms) incompatibility in working memory (ds004752).

Reads derived patient-level summaries in results/derived/ and writes
results/derived/wm_paired_constant_phase_bootstrap.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "results" / "derived"


def run_paired_bootstrap(tot: np.ndarray, nt: np.ndarray, nt0: np.ndarray, ntt: np.ndarray, subs: list[str], n_boot: int = 200_000, seed: int = 20261230) -> dict:
    n = len(tot)
    r_nt = float(np.sum(nt) / np.sum(tot))
    r_nt0 = float(np.sum(nt0) / np.sum(tot))
    r_ntt = float(np.sum(ntt) / np.sum(tot))
    d_phi0_ratio = r_nt - r_nt0
    d_tau_ratio = r_nt0 - r_ntt
    d_tot_ratio = r_nt - r_ntt
    share_phi0 = d_phi0_ratio / d_tot_ratio

    d_phi0_abs = float(np.mean(nt - nt0))
    d_tau_abs = float(np.mean(nt0 - ntt))
    per_pat_dtau = nt0 - ntt
    sub01_share = float(per_pat_dtau[subs.index("sub-01")] / np.sum(per_pat_dtau)) if "sub-01" in subs else None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bt = tot[idx].sum(axis=1)
    b_nt = nt[idx].sum(axis=1) / bt
    b_nt0 = nt0[idx].sum(axis=1) / bt
    b_ntt = ntt[idx].sum(axis=1) / bt
    b_dphi0 = b_nt - b_nt0
    b_dtau = b_nt0 - b_ntt
    b_share = b_dphi0 / (b_nt - b_ntt)
    b_dtau_abs = (nt0 - ntt)[idx].mean(axis=1)

    lopo_dtau, lopo_share = [], []
    for i in range(n):
        m = np.arange(n) != i
        rn = float(nt[m].sum() / tot[m].sum())
        r0 = float(nt0[m].sum() / tot[m].sum())
        rt = float(ntt[m].sum() / tot[m].sum())
        lopo_dtau.append(r0 - rt)
        lopo_share.append((rn - r0) / (rn - rt))

    def _ci(x):
        return [round(100.0 * float(np.quantile(x, 0.025)), 2), round(100.0 * float(np.quantile(x, 0.975)), 2)]

    return {
        "n_patients": n,
        "n_boot": n_boot,
        "ratios_pct": {
            "NT": round(100.0 * r_nt, 2),
            "NT_ci95": _ci(b_nt),
            "NT0": round(100.0 * r_nt0, 2),
            "NT0_ci95": _ci(b_nt0),
            "NT_tau_50ms": round(100.0 * r_ntt, 2),
            "NT_tau_50ms_ci95": _ci(b_ntt),
        },
        "paired_ratio_contrasts_pp": {
            "constant_phase_drop": round(100.0 * d_phi0_ratio, 2),
            "constant_phase_drop_ci95": _ci(b_dphi0),
            "incremental_delay_drop": round(100.0 * d_tau_ratio, 2),
            "incremental_delay_drop_ci95": _ci(b_dtau),
            "incremental_delay_drop_lopo": [round(100.0 * min(lopo_dtau), 2), round(100.0 * max(lopo_dtau), 2)],
            "constant_phase_share_of_reduction_pct": round(100.0 * share_phi0, 2),
            "constant_phase_share_ci95_pct": _ci(b_share),
            "constant_phase_share_lopo_pct": [round(100.0 * min(lopo_share), 2), round(100.0 * max(lopo_share), 2)],
        },
        "absolute_variance_contrasts_pp": {
            "constant_phase_drop_pp": round(100.0 * d_phi0_abs, 3),
            "incremental_delay_drop_pp": round(100.0 * d_tau_abs, 3),
            "incremental_delay_drop_ci95_pp": _ci(b_dtau_abs),
            "sub01_contribution_pct": round(100.0 * sub01_share, 1) if sub01_share is not None else None,
        },
    }


def main() -> None:
    nt0_d = json.loads((DERIVED / "wm_constant_phase_decomposition.json").read_text(encoding="utf-8"))
    sw_d = json.loads((DERIVED / "wm_sensitivity_sweeps.json").read_text(encoding="utf-8"))["result"]

    nt0_by_sub = {p["subject"]: p for p in nt0_d["patients"]}
    sw_by_sub = {p["subject"]: p for p in sw_d["patients"]}
    subs_all = sorted(nt0_by_sub.keys())

    tot_all = np.array([nt0_by_sub[s]["total_mean"] for s in subs_all])
    nt_all = np.array([nt0_by_sub[s]["NT_mean"] for s in subs_all])
    nt0_all = np.array([nt0_by_sub[s]["NT0_mean"] for s in subs_all])
    ntt_all = np.array([float(np.mean(sw_by_sub[s]["tau_obs_grid"]["50"])) for s in subs_all])

    subs_s3, tot_s3, nt_s3, nt0_s3, ntt_s3 = [], [], [], [], []
    for s in subs_all:
        p0 = nt0_by_sub[s]
        mask = [bool(m) for m in p0["s3_mask"]]
        if not any(mask):
            continue
        subs_s3.append(s)
        tot_s3.append(float(np.mean([v for v, m in zip(p0["pair_obs"]["total"], mask) if m])))
        nt_s3.append(float(np.mean([v for v, m in zip(p0["pair_obs"]["NT"], mask) if m])))
        nt0_s3.append(float(np.mean([v for v, m in zip(p0["pair_obs"]["NT0"], mask) if m])))
        ps = sw_by_sub[s]["tau_obs_grid"]["50"]
        ntt_s3.append(float(np.mean([v for v, m in zip(ps, mask) if m])))

    disc_subs = [s for s in subs_all if nt0_by_sub[s]["split"] == "discovery"]
    eval_subs = [s for s in subs_all if nt0_by_sub[s]["split"] == "evaluation"]

    def _subset_arrays(sub_list):
        return (
            np.array([nt0_by_sub[s]["total_mean"] for s in sub_list]),
            np.array([nt0_by_sub[s]["NT_mean"] for s in sub_list]),
            np.array([nt0_by_sub[s]["NT0_mean"] for s in sub_list]),
            np.array([float(np.mean(sw_by_sub[s]["tau_obs_grid"]["50"])) for s in sub_list]),
        )

    out = {
        "pooled_all_label": run_paired_bootstrap(tot_all, nt_all, nt0_all, ntt_all, subs_all, seed=20261230),
        "discovery_retrospective_label": run_paired_bootstrap(*_subset_arrays(disc_subs), disc_subs, seed=20261232),
        "evaluation_retrospective_label": run_paired_bootstrap(*_subset_arrays(eval_subs), eval_subs, seed=20261233),
        "pooled_S3_coord": run_paired_bootstrap(np.array(tot_s3), np.array(nt_s3), np.array(nt0_s3), np.array(ntt_s3), subs_s3, seed=20261231),
    }
    out_path = DERIVED / "wm_paired_constant_phase_bootstrap.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
