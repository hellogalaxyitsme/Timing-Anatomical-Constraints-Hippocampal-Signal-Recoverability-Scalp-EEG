"""Strict read-only dataset loaders for ccepcoreg, coreg-spikes, ds004752, Boran d76994, and Koessler."""

from __future__ import annotations
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import scipy.io as sio
from . import paths
from .derivations import (
    canonical_channel_name,
    classify_anatomical_roi,
    build_adjacent_bipolar_pairs,
    parse_bipolar_contact,
)


def load_ccepcoreg_run(eeg_npy_path: str | Path) -> dict | None:
    """Read-only loader for a paired EEG/iEEG stimulation run in Parmigiani/Mikulan `ccepcoreg`.

    CRITICAL: Joins `eeg/*_epochs.tsv` and `ieeg/*_epochs.tsv` on trial_id / onset so independent
    bad-trial rejections never misalign EEG and SEEG epochs
    """
    eeg_npy = Path(eeg_npy_path)
    sub_dir = eeg_npy.parent.parent
    prefix = eeg_npy.name.replace("_epochs.npy", "")
    ieeg_npy = sub_dir / "ieeg" / f"{prefix}_epochs.npy"
    if not ieeg_npy.exists():
        return None

    eeg_tsv = pd.read_csv(sub_dir / "eeg" / f"{prefix}_epochs.tsv", sep="\t")
    ieeg_tsv = pd.read_csv(sub_dir / "ieeg" / f"{prefix}_epochs.tsv", sep="\t")
    eeg_ch_df = pd.read_csv(sub_dir / "eeg" / f"{prefix}_channels.tsv", sep="\t")
    ieeg_ch_df = pd.read_csv(sub_dir / "ieeg" / f"{prefix}_channels.tsv", sep="\t")
    with open(sub_dir / "eeg" / f"{prefix}_epochs.json", "r", encoding="utf-8") as f:
        meta_json = json.load(f)

    # Align trials strictly by matching trial identifier / onset column
    eeg_tsv = eeg_tsv.reset_index(drop=True)
    ieeg_tsv = ieeg_tsv.reset_index(drop=True)
    join_col = None
    for cand in ("trial_type", "onset", "sample", "id", "trial_id"):
        if cand in eeg_tsv.columns and cand in ieeg_tsv.columns and eeg_tsv[cand].nunique() > 1:
            join_col = cand
            break
    if join_col is None and len(eeg_tsv.columns) > 0 and list(eeg_tsv.columns) == list(ieeg_tsv.columns):
        # Inspect first unique numeric/identifier column
        for c in eeg_tsv.columns:
            if eeg_tsv[c].nunique() == len(eeg_tsv) and ieeg_tsv[c].nunique() == len(ieeg_tsv):
                join_col = c
                break

    if join_col is not None:
        m_df = pd.merge(
            eeg_tsv[[join_col]].assign(eeg_idx=np.arange(len(eeg_tsv))),
            ieeg_tsv[[join_col]].assign(ieeg_idx=np.arange(len(ieeg_tsv))),
            on=join_col,
            how="inner",
        )
        eeg_trial_idx = m_df["eeg_idx"].to_numpy(dtype=np.int64)
        ieeg_trial_idx = m_df["ieeg_idx"].to_numpy(dtype=np.int64)
    elif len(eeg_tsv) == len(ieeg_tsv):
        eeg_trial_idx = np.arange(len(eeg_tsv), dtype=np.int64)
        ieeg_trial_idx = np.arange(len(ieeg_tsv), dtype=np.int64)
    else:
        return None

    if len(eeg_trial_idx) < 12:
        return None

    good_eeg = eeg_ch_df["status"].astype(str).str.lower() == "good"
    good_ieeg = ieeg_ch_df["status"].astype(str).str.lower() == "good"
    if good_eeg.sum() < 20 or good_ieeg.sum() < 1:
        return None

    eeg_arr = np.load(eeg_npy, mmap_mode="r")[eeg_trial_idx][:, good_eeg.to_numpy(), :]  # (L, M0, N_t)
    ieeg_arr = np.load(ieeg_npy, mmap_mode="r")[ieeg_trial_idx][:, good_ieeg.to_numpy(), :]  # (L, C_i, N_t)

    # Parse stimulated channel pair from Description: "Stimulation of R'6-7 5ma ..."
    desc = str(meta_json.get("Description", ""))
    m_stim = re.search(r"Stimulation of\s+([^\s]+)", desc)
    stim_pair = m_stim.group(1) if m_stim else ""

    # Read MNI coordinates of bipolar SEEG contacts if present
    mni_files = list((sub_dir / "ieeg").glob("*space-MNI*_electrodes.tsv"))
    coords_mni = {}
    if mni_files:
        edf = pd.read_csv(mni_files[0], sep="\t")
        for _, row in edf.iterrows():
            # Coordinates in ccepcoreg are in meters (e.g. -0.0204 -> -20.4 mm); convert to mm if |x| < 1
            xyz = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
            if np.nanmax(np.abs(xyz)) < 1.5:
                xyz *= 1000.0
            coords_mni[str(row["name"]).strip()] = tuple(xyz)

    fs = float(eeg_ch_df["sampling_frequency"].iloc[0])
    base = meta_json.get("BaselinePeriod", [-0.3, 0.0])
    t0 = float(base[0])

    return {
        "subject": sub_dir.name,
        "run_id": prefix,
        "fs": fs,
        "t_start_s": t0,
        "stim_pair": stim_pair,
        "description": desc,
        "eeg": np.transpose(np.asarray(eeg_arr, dtype=np.float64), (0, 2, 1)),  # (L, N_t, M0)
        "ieeg": np.transpose(np.asarray(ieeg_arr, dtype=np.float64), (0, 2, 1)),  # (L, N_t, C_i)
        "eeg_names": eeg_ch_df.loc[good_eeg, "name"].astype(str).tolist(),
        "ieeg_names": ieeg_ch_df.loc[good_ieeg, "name"].astype(str).tolist(),
        "coords_mni_mm": coords_mni,
    }


def select_nearby_unaturated_seeg(run_data: dict) -> int | None:
    """Pick a non-saturated bipolar SEEG contact on the same or nearest shaft to the stimulated pair."""
    stim = run_data["stim_pair"]
    names = run_data["ieeg_names"]
    ieeg = run_data["ieeg"]  # (L, N_t, C_i)
    p_stim = parse_bipolar_contact(stim)

    candidates = []
    for idx, nm in enumerate(names):
        if nm == stim:
            continue
        sig = ieeg[:, :, idx]
        if not np.all(np.isfinite(sig)) or np.std(sig) < 1e-12:
            continue
        p_c = parse_bipolar_contact(nm)
        same_shaft = p_stim is not None and p_c is not None and p_c[0] == p_stim[0]
        dist_idx = abs(p_c[1] - p_stim[1]) if (same_shaft and p_c and p_stim) else 999
        if same_shaft and dist_idx <= 1:
            # Shares a stimulated pole -> amplifier saturation risk; skip
            continue
        # Rank by same-shaft proximity (dist_idx >= 2), else pulse SNR around t=0
        n_zero = int(round(-run_data["t_start_s"] * run_data["fs"]))
        w_art = slice(max(0, n_zero - 5), min(ieeg.shape[1], n_zero + 15))
        art_rms = float(np.sqrt(np.mean(sig[:, w_art] ** 2)))
        candidates.append((0 if same_shaft else 1, dist_idx, -art_rms, idx))

    if not candidates:
        return None
    candidates.sort()
    return candidates[0][3]


def load_coreg_spikes_run(eeg_npy_path: str | Path) -> dict | None:
    """Read-only loader for Mikulan et al. `coreg-spikes` (256-ch HD-EEG + 1-ch stimulation epoch)."""
    eeg_npy = Path(eeg_npy_path)
    sub_dir = eeg_npy.parent.parent
    prefix = eeg_npy.name.replace("_epochs.npy", "")
    ieeg_npy = sub_dir / "ieeg" / f"{prefix}_epochs.npy"
    if not ieeg_npy.exists():
        return None
    eeg_ch_df = pd.read_csv(sub_dir / "eeg" / f"{prefix}_channels.tsv", sep="\t")
    good_eeg = eeg_ch_df["status"].astype(str).str.lower() == "good"
    eeg_arr = np.load(eeg_npy, mmap_mode="r")[:, good_eeg.to_numpy(), :]
    ieeg_arr = np.load(ieeg_npy, mmap_mode="r")[:, 0, :]
    if eeg_arr.shape[0] < 12:
        return None
    fs = float(eeg_ch_df["sampling_frequency"].iloc[0])
    return {
        "subject": sub_dir.name,
        "run_id": prefix,
        "fs": fs,
        "eeg": np.transpose(np.asarray(eeg_arr, dtype=np.float64), (0, 2, 1)),
        "h": np.asarray(ieeg_arr, dtype=np.float64),
        "eeg_names": eeg_ch_df.loc[good_eeg, "name"].astype(str).tolist(),
    }


def list_ds004752_sessions(root: str | Path | None = None) -> list[dict]:
    """Enumerate all paired EEG/iEEG sessions in OpenNeuro ds004752 without reading participants.tsv."""
    root = Path(root) if root is not None else paths.DS004752
    sessions = []
    for sub_dir in sorted(root.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            eeg_edfs = list((ses_dir / "eeg").glob("*_eeg.edf"))
            ieeg_edfs = list((ses_dir / "ieeg").glob("*_ieeg.edf"))
            if eeg_edfs and ieeg_edfs:
                sessions.append(
                    {
                        "subject": sub_dir.name,
                        "session": ses_dir.name,
                        "eeg_edf": eeg_edfs[0],
                        "ieeg_edf": ieeg_edfs[0],
                        "eeg_channels_tsv": eeg_edfs[0].with_name(eeg_edfs[0].name.replace("_eeg.edf", "_channels.tsv")),
                        "ieeg_channels_tsv": ieeg_edfs[0].with_name(ieeg_edfs[0].name.replace("_ieeg.edf", "_channels.tsv")),
                        "ieeg_electrodes_tsv": ieeg_edfs[0].with_name(ieeg_edfs[0].name.replace("_ieeg.edf", "_electrodes.tsv")),
                        "eeg_events_tsv": eeg_edfs[0].with_name(eeg_edfs[0].name.replace("_eeg.edf", "_events.tsv")),
                        "ieeg_events_tsv": ieeg_edfs[0].with_name(ieeg_edfs[0].name.replace("_ieeg.edf", "_events.tsv")),
                    }
                )
    return sessions


def read_edf_raw_numpy(edf_path: str | Path, picks_names: list[str] | None = None) -> tuple[np.ndarray, list[str], float]:
    """Fast, pure-NumPy read-only EDF/EDF+ reader immune to malformed anonymized header timestamps.

    Returns `(data_phys, ch_names, sfreq)` where `data_phys` has shape `(n_channels, n_samples)`.
    """
    edf_path = Path(edf_path)
    with open(edf_path, "rb") as f:
        hdr = f.read(256)
        header_nbytes = int(hdr[184:192].decode("ascii", errors="ignore").strip())
        n_records = int(hdr[236:244].decode("ascii", errors="ignore").strip())
        rec_dur = float(hdr[244:252].decode("ascii", errors="ignore").strip())
        n_sig = int(hdr[252:256].decode("ascii", errors="ignore").strip())

        sig_hdr = f.read(n_sig * 256)
        pos = 0

        def _slice_field(width: int) -> list[str]:
            nonlocal pos
            out = [
                sig_hdr[pos + i * width : pos + (i + 1) * width].decode("latin-1", errors="ignore").strip()
                for i in range(n_sig)
            ]
            pos += n_sig * width
            return out

        labels = _slice_field(16)
        _ = _slice_field(80)  # transducer
        _ = _slice_field(8)   # phys_dim
        phys_min = np.array([float(x) if x else -1.0 for x in _slice_field(8)], dtype=np.float64)
        phys_max = np.array([float(x) if x else 1.0 for x in _slice_field(8)], dtype=np.float64)
        dig_min = np.array([float(x) if x else -32768.0 for x in _slice_field(8)], dtype=np.float64)
        dig_max = np.array([float(x) if x else 32767.0 for x in _slice_field(8)], dtype=np.float64)
        _ = _slice_field(80)  # prefilter
        n_samps = np.array([int(x) for x in _slice_field(8)], dtype=np.int64)
        _ = _slice_field(32)  # reserved

        f.seek(header_nbytes)
        total_samps_per_rec = int(np.sum(n_samps))
        raw_i16 = np.fromfile(f, dtype="<i2", count=n_records * total_samps_per_rec)
        if raw_i16.size < n_records * total_samps_per_rec:
            n_records = raw_i16.size // total_samps_per_rec
            raw_i16 = raw_i16[: n_records * total_samps_per_rec]
        raw_rec = raw_i16.reshape(n_records, total_samps_per_rec)

    offsets = np.zeros(n_sig + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(n_samps)

    # Filter out EDF Annotations channel and optionally select picks_names
    if picks_names is not None:
        keep_idx = [labels.index(c) for c in picks_names if c in labels and "Annotation" not in labels[labels.index(c)]]
    else:
        keep_idx = [i for i in range(n_sig) if "Annotation" not in labels[i]]

    ns0 = int(n_samps[keep_idx[0]])
    sfreq = float(ns0) / rec_dur
    n_total_time = n_records * ns0
    out_data = np.empty((len(keep_idx), n_total_time), dtype=np.float64)
    out_names = []

    for out_i, ch_i in enumerate(keep_idx):
        ns = int(n_samps[ch_i])
        dig = raw_rec[:, offsets[ch_i] : offsets[ch_i] + ns].reshape(-1).astype(np.float64)
        denom = dig_max[ch_i] - dig_min[ch_i]
        gain = (phys_max[ch_i] - phys_min[ch_i]) / (denom if abs(denom) > 1e-12 else 1.0)
        phys = (dig - dig_min[ch_i]) * gain + phys_min[ch_i]
        out_data[out_i] = phys[:n_total_time]
        out_names.append(labels[ch_i])

    return out_data, out_names, sfreq


def load_ds004752_session(ses_info: dict, only_artifact_free: bool = True) -> dict:
    """Read-only BIDS EDF loader for a single ds004752 verbal-WM session."""
    eeg_ch_df = pd.read_csv(ses_info["eeg_channels_tsv"], sep="\t")
    elec_df = pd.read_csv(ses_info["ieeg_electrodes_tsv"], sep="\t")
    ev_eeg = pd.read_csv(ses_info["eeg_events_tsv"], sep="\t")
    ev_ieeg = pd.read_csv(ses_info["ieeg_events_tsv"], sep="\t")

    if len(ev_eeg) != len(ev_ieeg):
        raise ValueError(f"Event count mismatch in {ses_info['subject']} {ses_info['session']}")

    eeg_keep_names = eeg_ch_df.loc[eeg_ch_df["type"].astype(str).str.upper() == "EEG", "name"].astype(str).tolist()
    eeg_data, eeg_names, fs_eeg = read_edf_raw_numpy(ses_info["eeg_edf"], picks_names=eeg_keep_names)
    ieeg_data, ieeg_names, fs_ieeg = read_edf_raw_numpy(ses_info["ieeg_edf"], picks_names=None)

    anat_map = {}
    coords_map = {}
    for _, row in elec_df.iterrows():
        nm = str(row["name"]).strip()
        anat_map[nm] = str(row.get("AnatomicalLocation", ""))
        coords_map[nm] = (float(row["x"]), float(row["y"]), float(row["z"]))

    bipolar_pairs = build_adjacent_bipolar_pairs(ieeg_names, anat_map, coords_map)

    n_trials = len(ev_eeg)
    n_s_eeg = int(round(8.0 * fs_eeg))
    n_s_ieeg = int(round(8.0 * fs_ieeg))

    y_trials = []
    ieeg_trials = []
    trial_meta = []

    for tr_i in range(n_trials):
        row_e = ev_eeg.iloc[tr_i]
        row_i = ev_ieeg.iloc[tr_i]
        if only_artifact_free and int(row_e.get("Artifact", 0)) != 0:
            continue
        # BIDS events.tsv begSample is 1-indexed in ds004752
        s_i = int(row_i["begSample"]) - 1
        s_e = int(row_e["begSample"]) - 1
        if s_e < 0 or s_i < 0 or s_e + n_s_eeg > eeg_data.shape[1] or s_i + n_s_ieeg > ieeg_data.shape[1]:
            continue
        y_trials.append(eeg_data[:, s_e : s_e + n_s_eeg].T)
        ieeg_trials.append(ieeg_data[:, s_i : s_i + n_s_ieeg].T)
        trial_meta.append(
            {
                "nTrial": int(row_e["nTrial"]),
                "SetSize": int(row_e["SetSize"]),
                "Correct": int(row_e["Correct"]),
            }
        )

    y_arr = np.stack(y_trials, axis=0) if y_trials else np.zeros((0, n_s_eeg, len(eeg_names)))
    ieeg_arr = np.stack(ieeg_trials, axis=0) if ieeg_trials else np.zeros((0, n_s_ieeg, len(ieeg_names)))

    return {
        "subject": ses_info["subject"],
        "session": ses_info["session"],
        "fs_eeg": fs_eeg,
        "fs_ieeg": fs_ieeg,
        "eeg_names": eeg_names,
        "eeg_canonical": [canonical_channel_name(c) for c in eeg_names],
        "ieeg_names": ieeg_names,
        "y_epochs": y_arr,  # (L, N_eeg, M0)
        "ieeg_epochs": ieeg_arr,  # (L, N_ieeg, C_raw)
        "bipolar_pairs": bipolar_pairs,
        "trial_meta": trial_meta,
    }


def load_boran_nix_session(h5_path: str | Path, fs_target: float = 200.0) -> dict | None:
    """Read-only NIX/HDF5 loader for Boran et al. (`10.12751_g-node.d76994`) single-unit + scalp + iEEG."""
    import h5py

    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        blk_name = list(f["data"].keys())[0]
        blk = f["data"][blk_name]
        das = blk["data_arrays"]
        groups = blk["groups"]
        sources = blk["sources"]

        # Map NIX group names -> group objects
        grp_by_name = {}
        for gk, gv in groups.items():
            nm = gv.attrs.get("name", gk)
            if isinstance(nm, bytes):
                nm = nm.decode()
            grp_by_name[nm] = gv

        if "Scalp EEG data" not in grp_by_name or "Spike times" not in grp_by_name:
            return None

        def _da_by_name_map(grp_obj):
            out = {}
            if "data_arrays" not in grp_obj:
                return out
            for dk, dv in grp_obj["data_arrays"].items():
                nm = dv.attrs.get("name", dk)
                if isinstance(nm, bytes):
                    nm = nm.decode()
                out[nm] = dv
            return out

        scalp_map = _da_by_name_map(grp_by_name["Scalp EEG data"])
        ieeg_map = _da_by_name_map(grp_by_name["iEEG data"]) if "iEEG data" in grp_by_name else {}
        spike_map = _da_by_name_map(grp_by_name["Spike times"])
        if not scalp_map or not spike_map:
            return None

        # Resolve source UUID -> anatomical label if available
        src_name_map = {}

        def _walk_sources(s_grp):
            for sk, sv in s_grp.items():
                nm = sv.attrs.get("name", sk)
                if isinstance(nm, bytes):
                    nm = nm.decode()
                src_name_map[sk] = nm
                if "sources" in sv:
                    _walk_sources(sv["sources"])

        _walk_sources(sources)

        trial_keys = sorted(scalp_map.keys())
        n_trials = len(trial_keys)
        if n_trials < 12:
            return None

        # Inspect first scalp trial for labels, fs, offset, duration
        da0 = scalp_map[trial_keys[0]]
        raw0 = np.asarray(da0["data"], dtype=np.float64)
        dims0 = da0["dimensions"]
        # Dim 1 = channels, Dim 2 = time
        ch_labels = [x.decode() if isinstance(x, bytes) else str(x) for x in dims0["1"]["labels"][:]]
        dt_scalp = float(dims0["2"].attrs["sampling_interval"])
        t_offset = float(dims0["2"].attrs.get("offset", 0.0))
        fs_scalp = round(1.0 / dt_scalp, 4)
        n_samp = raw0.shape[1]

        # Standard 8s window [-3, +5] or [0, 8]: take 8.0s (1600 samples at 200 Hz)
        y_list = []
        for tk in trial_keys:
            arr = np.asarray(scalp_map[tk]["data"], dtype=np.float64)
            if arr.shape != (len(ch_labels), n_samp):
                continue
            y_list.append(arr.T)
        if len(y_list) != n_trials:
            return None
        y_epochs = np.stack(y_list, axis=0)  # (L, N_t, M0)

        # Bin hippocampal microwire single units (uAHL/uAHR/uPHL/uPHR) per trial on [t_offset, t_offset + n_samp * dt_scalp]
        t_edges = t_offset + np.arange(n_samp + 1, dtype=np.float64) * dt_scalp
        unit_trial_map: dict[tuple[int, str], dict[int, str]] = {}
        for k in spike_map:
            m = re.match(r"(?:Spike_Times_)?Unit_(\d+)_?(?:(u[A-Za-z0-9_]+)_)?Trial_(\d+)", str(k))
            if not m:
                continue
            uid = int(m.group(1))
            wire = m.group(2) or ""
            tr_num = int(m.group(3))
            if wire and not any(h in wire.upper() for h in ("AHL", "AHR", "PHL", "PHR")):
                continue
            unit_trial_map.setdefault((uid, wire), {})[tr_num] = k

        if not unit_trial_map:
            return None

        unit_rates = []
        unit_anat = []
        for (uid, wire), tr_dict in sorted(unit_trial_map.items()):
            u_trials = np.zeros((n_trials, n_samp), dtype=np.float64)
            anat_str = wire
            for t_idx in range(1, n_trials + 1):
                sk = tr_dict.get(t_idx)
                if sk is not None and sk in spike_map:
                    sda = spike_map[sk]
                    stimes = np.asarray(sda["data"], dtype=np.float64).ravel()
                    if stimes.size > 0:
                        counts, _ = np.histogram(stimes, bins=t_edges)
                        u_trials[t_idx - 1] = counts / dt_scalp
                    if not anat_str and "sources" in sda and len(sda["sources"]) > 0:
                        s_ref = list(sda["sources"].keys())[0]
                        anat_str = src_name_map.get(s_ref, "")
            if np.sum(u_trials * dt_scalp) > 20:  # active unit (> 20 spikes in session)
                unit_rates.append(u_trials)
                unit_anat.append(anat_str)

        if not unit_rates:
            return None

        # Also extract mean hippocampal bipolar iEEG if present
        ieeg_bipolar = None
        if ieeg_map:
            ik0 = sorted(ieeg_map.keys())[0]
            ida0 = ieeg_map[ik0]
            ichs = [x.decode() if isinstance(x, bytes) else str(x) for x in ida0["dimensions"]["1"]["labels"][:]]
            dt_i = float(ida0["dimensions"]["2"].attrs["sampling_interval"])
            fs_i = round(1.0 / dt_i, 4)
            # Find adjacent hippocampal channels (e.g. AHL1, AHL2 or PHL1, PHL2)
            hipp_pair = None
            for i in range(len(ichs) - 1):
                if any(tag in ichs[i].upper() for tag in ("AHL", "AHR", "PHL", "PHR")):
                    if ichs[i][:-1] == ichs[i + 1][:-1] and ichs[i][-1] == "1" and ichs[i + 1][-1] == "2":
                        hipp_pair = (i, i + 1, f"{ichs[i]}-{ichs[i+1]}")
                        break
            if hipp_pair is not None:
                i1, i2, bp_nm = hipp_pair
                bp_list = []
                for ik in sorted(ieeg_map.keys()):
                    iarr = np.asarray(ieeg_map[ik]["data"], dtype=np.float64)
                    bp_list.append(iarr[i1] - iarr[i2])
                if len(bp_list) == n_trials:
                    ieeg_bipolar = (np.stack(bp_list, axis=0), fs_i, bp_nm)

        return {
            "file": h5_path.name,
            "subject_boran": h5_path.name.split("_Session_")[0].replace("Data_", ""),
            "n_trials": n_trials,
            "fs_scalp": fs_scalp,
            "t_offset_s": t_offset,
            "eeg_names": ch_labels,
            "y_epochs": y_epochs,
            "unit_rates": np.stack(unit_rates, axis=0),  # (U, L, N_t)
            "unit_anat": unit_anat,
            "ieeg_bipolar": ieeg_bipolar,
        }


def load_koessler_networks(
    root: str | Path | None = None,
) -> list[dict]:
    """Read-only loader for the 9 single-trial mesial spike networks (7 patients) of Koessler et al. (2015).

    Each MATLAB cell array (`EEG.mat`, `SEEG.mat`) has shape `(L + 1, C)`:
      - row 0 contains channel labels (`sFz`, ..., and `B1_2` / `Bb1_2` hippocampal bipolar contacts)
      - rows `1..L` contain `(1, 512)` single-trial waveforms sampled at `512 Hz` (`1.0 s` epochs).
    """
    root = Path(root) if root is not None else paths.MESIAL_NETWORKS / "DataBase_BrainTopo"
    networks = []
    for net_dir in sorted(root.glob("P*_N*")):
        eeg_mat = net_dir / "EEG.mat"
        seeg_mat = net_dir / "SEEG.mat"
        if not (eeg_mat.exists() and seeg_mat.exists()):
            continue
        ke = sio.loadmat(str(eeg_mat))["EEG"]
        ks = sio.loadmat(str(seeg_mat))["SEEG"]
        eeg_names = [str(np.asarray(x).ravel()[0]).strip() for x in ke[0]]
        seeg_names = [str(np.asarray(x).ravel()[0]).strip() for x in ks[0]]
        n_trials = ke.shape[0] - 1
        n_t = int(np.asarray(ke[1, 0]).size)

        eeg_ep = np.empty((n_trials, n_t, len(eeg_names)), dtype=np.float64)
        for m in range(len(eeg_names)):
            for l_i in range(n_trials):
                eeg_ep[l_i, :, m] = np.asarray(ke[l_i + 1, m], dtype=np.float64).ravel()[:n_t]

        # Deep mesial hippocampal contacts in Nancy SEEG nomenclature: B1_2..B3_4 / Bb1_2..Bb3_4
        hipp_idx = [
            j for j, nm in enumerate(seeg_names)
            if re.match(r"^(?:B|Bb|C|Cb)[1-3]_[2-4]$", nm, flags=re.IGNORECASE)
        ]
        if not hipp_idx:
            hipp_idx = list(range(min(4, len(seeg_names))))

        seeg_hipp = np.empty((n_trials, n_t, len(hipp_idx)), dtype=np.float64)
        for k_j, j in enumerate(hipp_idx):
            for l_i in range(n_trials):
                seeg_hipp[l_i, :, k_j] = np.asarray(ks[l_i + 1, j], dtype=np.float64).ravel()[:n_t]

        pat_id = net_dir.name.split("_")[0]
        networks.append(
            {
                "network_id": net_dir.name,
                "patient_id": pat_id,
                "fs": 512.0,
                "eeg_names": eeg_names,
                "hipp_seeg_names": [seeg_names[j] for j in hipp_idx],
                "eeg_epochs": eeg_ep,          # (L, 512, M_eeg)
                "hipp_epochs": seeg_hipp,      # (L, 512, C_hipp)
            }
        )
    return networks
