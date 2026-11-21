"""Montage-matched hippocampal forward subspaces from 50 HCP-YA/HippUnfold BEM leadfields.

Finds every distinct scalp montage in ds004752 (plus the common 8-channel subset), builds bilateral and ipsilateral
orthonormal hippocampal subspaces in average-reference coordinates using the rank rule in configs/dev_config.json,
and measures how much random cortical-dipole energy each subspace captures.

Output: results/forward_subspaces/ (montage_subspaces_50hcp.npz, subspace_summary.json).
Usage:  python analysis/forward_subspaces.py
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from recoverability import assert_output_path_safe
from recoverability.derivations import canonical_channel_name
from recoverability.io_datasets import list_ds004752_sessions
from recoverability.forward_subspace import build_montage_forward_subspace


def main() -> int:
    with open(ROOT / "configs" / "dev_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = ROOT / "results" / "forward_subspaces"
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = list_ds004752_sessions()
    montage_registry: dict[str, list[str]] = {}
    subject_montage_key: dict[str, str] = {}

    for ses in sessions:
        ch_df = pd.read_csv(ses["eeg_channels_tsv"], sep="\t")
        eeg_chs = ch_df.loc[ch_df["type"].astype(str).str.upper() == "EEG", "name"].astype(str).tolist()
        canon = [canonical_channel_name(c) for c in eeg_chs]
        m_key = "__".join(canon)
        montage_registry[m_key] = eeg_chs
        subject_montage_key[ses["subject"]] = m_key

    common8 = cfg["common_8ch_montage"]
    common8_key = "__".join([canonical_channel_name(c) for c in common8])
    montage_registry[common8_key] = common8

    print(f"[forward-subspaces] Found {len(montage_registry)} distinct scalp EEG montages across {len(subject_montage_key)} subjects.")

    summary_rows = []
    npz_payload = {}

    for m_idx, (m_key, raw_chs) in enumerate(sorted(montage_registry.items())):
        tag = f"montage_{m_idx:02d}_{len(raw_chs)}ch"
        if m_key == common8_key:
            tag = "montage_common_08ch"
        print(f"  Building 50-anatomy subspaces for {tag}: {raw_chs}")

        for hemi in ("bilateral", "left", "right"):
            sub_res = build_montage_forward_subspace(
                raw_chs,
                hemisphere=hemi,
                variance_target=cfg["forward_subspace"]["variance_target"],
                max_rank_full=cfg["forward_subspace"]["max_rank_full_montage"],
                max_rank_sparse=cfg["forward_subspace"]["max_rank_sparse_montage"],
            )
            prefix = f"{tag}_{hemi}"
            npz_payload[f"{prefix}__basis_all"] = sub_res["basis_all"]
            npz_payload[f"{prefix}__basis_r_star"] = sub_res["basis_r_star"]
            npz_payload[f"{prefix}__eigvals"] = sub_res["eigvals"]
            npz_payload[f"{prefix}__cumvar"] = sub_res["cumvar"]

            r_star = sub_res["r_star"]
            cort_at_r = sub_res["cortical_capture_by_rank"].get(r_star, np.nan)
            iso_at_r = sub_res["isotropic_chance_by_rank"].get(r_star, np.nan)
            summary_rows.append(
                {
                    "tag": tag,
                    "montage_key": m_key,
                    "hemisphere": hemi,
                    "n_channels": sub_res["n_channels_raw"],
                    "dim_avg_ref": sub_res["dim_avg_ref"],
                    "n_anatomies": sub_res["n_anatomies"],
                    "r_95_uncapped": sub_res["r_95_uncapped"],
                    "r_star": r_star,
                    "cumvar_at_r_star": float(sub_res["cumvar"][r_star - 1]),
                    "cumvar_r1": float(sub_res["cumvar"][0]),
                    "cumvar_r2": float(sub_res["cumvar"][min(1, len(sub_res["cumvar"]) - 1)]),
                    "cumvar_r3": float(sub_res["cumvar"][min(2, len(sub_res["cumvar"]) - 1)]),
                    "cumvar_r4": float(sub_res["cumvar"][min(3, len(sub_res["cumvar"]) - 1)]),
                    "cortical_capture_at_r_star": float(cort_at_r),
                    "isotropic_chance_at_r_star": float(iso_at_r),
                    "cortical_capture_by_rank": sub_res["cortical_capture_by_rank"],
                    "channels_canonical": sub_res["montage_canonical"],
                }
            )
            if hemi == "bilateral":
                print(
                    f"    [{hemi}] d={sub_res['dim_avg_ref']}, r_95={sub_res['r_95_uncapped']}, "
                    f"r*={r_star} (var={sub_res['cumvar'][r_star-1]:.3f}), "
                    f"cortical_capture={cort_at_r:.3f} (chance r*/d={iso_at_r:.3f})"
                )

    npz_path = out_dir / "montage_subspaces_50hcp.npz"
    assert_output_path_safe(npz_path)
    np.savez_compressed(npz_path, **npz_payload)

    manifest = {
        "subject_montage_key": subject_montage_key,
        "common8_key": common8_key,
        "subspaces": summary_rows,
    }
    json_path = out_dir / "subspace_summary.json"
    assert_output_path_safe(json_path)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[forward-subspaces] Saved {npz_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
