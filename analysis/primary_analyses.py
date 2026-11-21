"""Primary analyses (seven modules; each writes results/primary/primary_<module>.json).

Existing outputs are read, never modified; a module whose output already exists is skipped.

  population  population-spectrum dose-response and two-direct-source model (verification/verify_theory.py model);
              CPU only
  overlap     check for patient overlap between ccepcoreg and coreg-spikes (age, sex, contact names and coordinates)
  mc          un-debiased estimators in the coherent-conduction Monte Carlo (same generator and seeds as calibration
              module 1) against a large-L population truth
  ied         hippocampal units, mesial IEDs, and 256-channel focal IEDs (B = 400) with surrogate means,
              null-centred values, individual significance, and N_T versus N_{T,tau} monotonicity
  ccep        ccepcoreg: pre/post surrogate nulls, depth-channel selection from the other runs (leave-one-run-out),
              within-fold within-site demeaning, and same-shaft exclusion for the hippocampal subset
  wm          ds004752 on one common trial set per patient with one within-session permutation stream shared by all
              pairs; task windows (encoding 1-3 s, maintenance 3-6 s, matched 3.5-5.5 s); eta^2 sensitivity with
              boundary surrogates; leave-one-patient/pair-out and median tests; contact-anatomy sensitivity sets
  unseen      unseen-head BEM control with electrode-position jitter (5 and 10 mm) and skull-conductivity scaling
              (x0.5, x2) of the generating forward model; the template subspace is unchanged

Usage:
    python analysis/primary_analyses.py --modules all
    python analysis/primary_analyses.py --modules wm --smoke     # reduced run on two patients
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import copy
import datetime as _dt
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from recoverability import assert_output_path_safe
from recoverability import paths as data_paths
from recoverability.derivations import (
    apply_avg_ref,
    avg_ref_basis,
    harmonize_epoch_pair,
    detect_clean_epochs,
    parse_bipolar_contact,
)
from recoverability.spectra import multitaper_fft, cross_spectra_from_tapers, extract_band_envelopes
from recoverability.nulls import project_NAT
from recoverability.crossval import make_folds, compute_debiased_metric, cv_decompose
from recoverability.stats import sign_flip_test, bootstrap_ci, holm_bonferroni

SETTINGS = {
    "full": {
        "n_perm": 400,
        "n_perm_phase": 200,
        "n_perm_unseen": 300,
        "n_mc": 100000,
        "max_subjects": None,
        "n_jitter": 3,
        "mc_reps": 200,
        "mc_L_pop": 8000,
    },
    "smoke": {
        "n_perm": 24,
        "n_perm_phase": 16,
        "n_perm_unseen": 20,
        "n_mc": 2000,
        "max_subjects": 2,
        "n_jitter": 1,
        "mc_reps": 4,
        "mc_L_pop": 400,
        # one Discovery and one Evaluation full-montage patient so every summary path is exercised
        "wm_subjects": ("sub-01", "sub-15"),
    },
}

WIN_CORRECTED = {
    # ds004752 / Boran trial timing (8-s epoch from fixation onset): fixation 0-1 s,
    # encoding 1-3 s, maintenance 3-6 s, probe 6-8 s.
    "encoding": (1.0, 3.0),
    "maintenance_full": (3.0, 6.0),
    "maintenance_matched_2s": (3.5, 5.5),
}
ETA2_GRID = (0.065, 0.0955, 0.10, 0.12, 0.30)
HCP_FWD_ROOT = data_paths.HIPP_FORWARD
HCP_DERIV_ROOT = data_paths.FORWARD_ROOT
CCEP_ROOT = (data_paths.CCEPCOREG / "derivatives/epochs")
ZAULI_ROOT = (data_paths.COREG_SPIKES / "derivatives/epochs")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def eta_key(eta2: float) -> str:
    return "dA_eta" + f"{eta2:g}".replace(".", "p")


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, Path):
        return str(o)
    return o


def write_new_json(path: Path, obj) -> None:
    """Write a NEW json file; refuses to overwrite an existing file."""
    assert_output_path_safe(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    assert_output_path_safe(tmp)
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")
    tmp.rename(path)


def write_new_npz(path: Path, arrays: dict) -> None:
    assert_output_path_safe(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(mode: str, settings: dict) -> dict:
    info = {
        "script": "analysis/primary_analyses.py",
        "script_sha256": file_sha256(Path(__file__)),
        "mode": mode,
        "settings": settings,
        "started_utc": _dt.datetime.utcnow().isoformat() + "Z",
        "numpy": np.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def null_summary(obs: float, draws) -> dict:
    d = np.asarray(draws, dtype=np.float64)
    return {
        "obs": float(obs),
        "null_mean": float(np.mean(d)),
        "null_sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
        "null_q95": float(np.quantile(d, 0.95)),
        "obs_minus_null_mean": float(obs - np.mean(d)),
        "p": float((1 + np.sum(d >= obs)) / (1 + len(d))),
        "n_perm": int(len(d)),
    }


def product_null_draws(nulls: list[np.ndarray], n_mc: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.asarray(n)[rng.integers(0, len(n), size=n_mc)] for n in nulls], axis=1)


def group_block(vals, nulls, n_mc: int, seed: int) -> dict:
    """Product-null group test (mean and median), bootstrap CIs, sign-flip, and null-centred values."""
    from calibration_and_cohorts import group_null_resampling_test

    vals = np.asarray(vals, dtype=np.float64)
    nulls = [np.asarray(n, dtype=np.float64) for n in nulls]
    if len(vals) == 0:
        return {"n": 0}
    g = group_null_resampling_test(vals, nulls, n_mc=n_mc, seed=seed)
    means = np.array([float(np.mean(n)) for n in nulls])
    cent = vals - means
    lo, hi = bootstrap_ci(cent, stat_fn=np.mean, n_boot=10000, seed=seed + 7)
    g["null_centred"] = {
        "mean": float(np.mean(cent)),
        "ci95": [float(lo), float(hi)],
        "median": float(np.median(cent)),
        "n_positive": int(np.sum(cent > 0)),
        "p_sign_flip": float(sign_flip_test(cent, "greater")["p_value"]),
        "values": cent.tolist(),
    }
    draws = product_null_draws(nulls, n_mc, seed + 11)
    g["p_median_product_null"] = float((1 + np.sum(np.median(draws, axis=1) >= np.median(vals))) / (1 + n_mc))
    g["indiv_p"] = [float((1 + np.sum(n >= v)) / (1 + len(n))) for v, n in zip(vals, nulls)]
    g["n_indiv_sig_p005"] = int(sum(p <= 0.05 for p in g["indiv_p"]))
    g["values"] = vals.tolist()
    return g


def obs_block(vals, seed: int = 71) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    lo, hi = bootstrap_ci(v, stat_fn=np.mean, n_boot=10000, seed=seed)
    return {
        "n": int(len(v)),
        "mean": float(np.mean(v)),
        "ci95": [float(lo), float(hi)],
        "median": float(np.median(v)),
        "n_positive": int(np.sum(v > 0)),
        "p_sign_flip_greater": float(sign_flip_test(v, "greater")["p_value"]),
        "p_sign_flip_two_sided": float(sign_flip_test(v, "two-sided")["p_value"]),
        "values": v.tolist(),
    }


def pca_total_surrogates(Y_b, H_b, folds, q, n_perm: int, seed: int, batch: int = 50) -> np.ndarray:
    """Trial-shuffled total-R^2 surrogates with the cv_decompose metric (fold-internal PCA to q).

    Uses the same permutation stream as `gpu_pca_refitted_surrogates` for the same seed, so the
    total and N_T / N_{T,tau} surrogate draws are synchronised.
    """
    L, K, F, M = Y_b.shape
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(L) for _ in range(n_perm)], axis=0)
    out = np.zeros(n_perm, dtype=np.float64)
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, _, _, k_eff = cross_spectra_from_tapers(Y_b, H_b, cd)
            W, U, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=q)
            Ya, Yb_ = Y_b[folds[a_i]], Y_b[folds[b_i]]
            if U is not None:
                Ya, Yb_ = Ya @ U, Yb_ @ U
            ka, kb, kcd = len(folds[a_i]) * K, len(folds[b_i]) * K, len(cd) * K
            for st in range(0, n_perm, batch):
                pb = perms[st:st + batch]
                Ha = H_b[pb[:, folds[a_i]]]
                Hb_ = H_b[pb[:, folds[b_i]]]
                Hcd = H_b[pb[:, cd]]
                SA = np.einsum("lkfi,blkf->bfi", Ya, np.conj(Ha), optimize=True) / ka
                SB = np.einsum("lkfi,blkf->bfi", Yb_, np.conj(Hb_), optimize=True) / kb
                sh2 = np.sum(np.mean(np.abs(Hcd.reshape(len(pb), kcd, F)) ** 2, axis=1), axis=1)
                quad = np.real(np.einsum("bfi,fij,bfj->b", np.conj(SA), W, SB, optimize=True))
                out[st:st + len(pb)] += quad / np.maximum(sh2, 1e-30)
    return out / 6.0


def q_rule(k_eff_cd: int, q_max: int) -> int:
    """Unified PCA rule: q = min(q_max, max(2, floor((K_eff - 6) / 3)))."""
    return int(min(q_max, max(2, (k_eff_cd - 6) // 3)))


def subspace_lookup_bilateral() -> dict:
    npz = np.load(ROOT / "results" / "forward_subspaces" / "montage_subspaces_50hcp.npz")
    meta = json.loads((ROOT / "results" / "forward_subspaces" / "subspace_summary.json").read_text(encoding="utf-8"))
    return {
        row["montage_key"]: np.asarray(npz[f"{row['tag']}_bilateral__basis_r_star"], dtype=np.float64)
        for row in meta["subspaces"]
        if row["hemisphere"] == "bilateral"
    }


# ---------------------------------------------------------------------------
# Module population
# ---------------------------------------------------------------------------

def run_population(S: dict) -> dict:
    sys.path.insert(0, str(ROOT / "verification"))
    import verify_theory as vp

    vp.rng = np.random.default_rng(20261113)
    scales = [0.0, 0.005, 0.010, 0.020, 0.040]
    rows = []
    for sc in scales:
        mm = vp.Model(relay=True, relay_scale=sc)
        T, W, om = vp.prep(*mm.population(vp.FREQ)[:3])
        strict = vp.decompose(T, W, om, "strict")
        loose = vp.decompose(T, W, om, "loose")
        real = vp.decompose_subspace(T, W, om, np.eye(vp.M))
        rows.append({
            "relay_scale": sc,
            "R2_total": strict["total"],
            "incomp_N1_rank1_strict": strict["cert"],
            "incomp_N1_rank1_loose": loose["cert"],
            "incomp_NT_real_transfer": real["cert"],
            "compat_NT_real_transfer": real["dc"],
        })
        log(f"  [population] scale={sc}: total={strict['total']:.4f}, N1={strict['cert']:.4f}, NT={real['cert']:.4f}")
    m6 = vp.Model(relay=False, second_direct=0.04)
    T6, W6, om6 = vp.prep(*m6.population(vp.FREQ)[:3])
    d6 = vp.decompose(T6, W6, om6, "strict")
    r6 = vp.decompose_subspace(T6, W6, om6, np.eye(vp.M))
    two = {
        "R2_total": d6["total"],
        "share_N1_rank1_strict_pct": 100.0 * d6["cert"] / d6["total"],
        "share_NT_real_transfer_pct": 100.0 * r6["cert"] / r6["total"],
        "note": "population spectra, no estimation (verify_theory.py T10a / T11a model)",
    }
    return {
        "dose_response_population": rows,
        "two_direct_sources_population": two,
    }


# ---------------------------------------------------------------------------
# Module overlap
# ---------------------------------------------------------------------------

def _read_mni_contacts(tsv: Path) -> dict:
    out = {}
    try:
        df = pd.read_csv(tsv, sep="\t")
    except Exception:
        return out
    for _, r in df.iterrows():
        try:
            xyz = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=np.float64)
        except Exception:
            continue
        if not np.all(np.isfinite(xyz)):
            continue
        if np.nanmax(np.abs(xyz)) < 1.5:
            xyz = xyz * 1000.0
        out[str(r["name"]).strip()] = xyz
    return out


def run_overlap(S: dict) -> dict:
    ccep_ds = CCEP_ROOT.parent.parent
    z_ds = ZAULI_ROOT.parent.parent
    res = {"participants": {}, "contact_matches": [], "notes": []}
    for tag, ds in (("ccepcoreg", ccep_ds), ("coreg_spikes", z_ds)):
        tabs = sorted(set(list(ds.glob("participants.tsv")) + list(ds.glob("*/participants.tsv"))))
        res["participants"][tag] = []
        for t in tabs:
            try:
                df = pd.read_csv(t, sep="\t")
                res["participants"][tag].append({"file": str(t), "columns": list(df.columns), "rows": df.astype(str).to_dict("records")})
            except Exception as e:
                res["participants"][tag].append({"file": str(t), "error": str(e)})
    ccep_contacts = {}
    for sd in sorted(CCEP_ROOT.glob("sub-*")):
        tsvs = sorted((sd / "ieeg").glob("*space-MNI*_electrodes.tsv"))
        if tsvs:
            ccep_contacts[sd.name] = _read_mni_contacts(tsvs[0])
    z_contacts = {}
    for sd in sorted(ZAULI_ROOT.glob("sub-*")):
        tsvs = sorted((sd / "ieeg").glob("*electrodes.tsv"))
        if not tsvs:
            tsvs = sorted((z_ds / sd.name).glob("**/*electrodes.tsv"))
        if tsvs:
            z_contacts[sd.name] = {"file": str(tsvs[0]), "contacts": _read_mni_contacts(tsvs[0])}
    res["n_ccep_subjects_with_mni"] = len(ccep_contacts)
    res["zauli_contacts"] = {k: {"file": v["file"], "names": list(v["contacts"].keys())[:20], "n": len(v["contacts"])} for k, v in z_contacts.items()}
    for zs, zv in z_contacts.items():
        for zname, zxyz in zv["contacts"].items():
            best = []
            for cs, cdict in ccep_contacts.items():
                if not cdict:
                    continue
                names = list(cdict.keys())
                arr = np.stack([cdict[n] for n in names], axis=0)
                dist = np.linalg.norm(arr - zxyz[None, :], axis=1)
                j = int(np.argmin(dist))
                same = float(np.linalg.norm(cdict[zname] - zxyz)) if zname in cdict else None
                best.append((float(dist[j]), cs, names[j], same))
            best.sort(key=lambda t: t[0])
            for dmin, cs, cname, same in best[:3]:
                res["contact_matches"].append({
                    "zauli_subject": zs, "zauli_contact": zname, "zauli_mni": zxyz.tolist(),
                    "ccep_subject": cs, "nearest_ccep_contact": cname, "distance_mm": dmin,
                    "same_name_distance_mm": same, "flag_possible_same_patient": bool(dmin < 2.0 or (same is not None and same < 2.0)),
                })
    res["n_flagged"] = int(sum(m["flag_possible_same_patient"] for m in res["contact_matches"]))
    res["notes"].append("A flagged match (<2 mm) is a candidate for the same implantation; confirm with dataset curators before claiming independence.")
    return res


# ---------------------------------------------------------------------------
# Module mc
# ---------------------------------------------------------------------------

def _hcp_avgref_leadfields(canon: list[str]) -> list[np.ndarray]:
    import mne

    subj_dirs = sorted(p for p in HCP_FWD_ROOT.iterdir() if p.is_dir() and (p / "hippunfold-hippocampal-fixed-leadfield.npy").exists())
    fwd0 = mne.read_forward_solution(str(subj_dirs[0] / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    fwd_chs = fwd0["info"]["ch_names"]
    m_idx = np.array([fwd_chs.index(c) for c in canon], dtype=np.int64)
    U_r = avg_ref_basis(len(canon))
    A_list = []
    for sd in subj_dirs:
        lf = np.asarray(np.load(sd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r")[m_idx, :], dtype=np.float64)
        meta = np.load(sd / "hippunfold-hippocampal-source-metadata.npz")
        areas = np.asarray(meta["area_weights_m2"], dtype=np.float64)
        A_ref = (U_r.T @ lf) * np.sqrt(np.maximum(areas, 0.0))[None, :]
        A_ref /= np.linalg.norm(A_ref, "fro") + 1e-30
        A_list.append(A_ref)
    return A_list


def run_mc(S: dict) -> dict:
    canon_19 = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "A1", "A2"]
    A_list = _hcp_avgref_leadfields(canon_19)
    U49, _, _ = np.linalg.svd(np.hstack(A_list[1:]), full_matrices=False)
    B4 = U49[:, :4]
    d = B4.shape[0]
    fs, L_mc, N_mc = 200.0, 48, 400
    a_true = B4 @ np.array([0.7, -0.5, 0.4, 0.2])
    a_true /= np.linalg.norm(a_true)
    M_cov = np.random.default_rng(77).standard_normal((10, d))
    t_ax = np.arange(N_mc) / fs

    def gen(rg, L):
        # Exact draw order of calibration_and_cohorts.run_r1_synthetic_and_forward (1d).
        y = np.zeros((L, N_mc, d))
        h = np.zeros((L, N_mc))
        for l_i in range(L):
            s = np.cos(2 * np.pi * 7.0 * t_ax + rg.uniform(0, 2 * np.pi)) + 0.8 * rg.standard_normal(N_mc)
            xi = rg.standard_normal((N_mc, 10)) @ M_cov + 0.3 * rg.standard_normal((N_mc, d))
            y[l_i] = 0.45 * np.outer(s, a_true) + xi
            h[l_i] = s + 0.2 * rg.standard_normal(N_mc)
        return y, h

    # Population truth from a large independent sample (accumulated cross-spectra).
    rg_pop = np.random.default_rng(424242)
    Syy_s = Syh_s = Shh_s = None
    n_acc = 0
    chunk = 200
    fb = None
    for st in range(0, S["mc_L_pop"], chunk):
        y, h = gen(rg_pop, min(chunk, S["mc_L_pop"] - st))
        Yt, Ht, fq = multitaper_fft(y, h, fs, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Syy, Syh, Shh, k = cross_spectra_from_tapers(Yt[:, :, bm, :], Ht[:, :, bm])
        if Syy_s is None:
            Syy_s, Syh_s, Shh_s = Syy * k, Syh * k, Shh * k
        else:
            Syy_s += Syy * k
            Syh_s += Syh * k
            Shh_s += Shh * k
        n_acc += k
        fb = fq[bm]
    Syy_p, Syh_p, Shh_p = Syy_s / n_acc, Syh_s / n_acc, Shh_s / n_acc
    W_p = np.linalg.inv(Syy_p)
    sh2_p = float(np.sum(Shh_p))
    P_p = project_NAT(Syh_p, W_p, basis=None)
    pop_total = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Syh_p.conj(), W_p, Syh_p)))) / sh2_p
    pop_dc = float(np.sum(np.real(np.einsum("fi,fij,fj->f", P_p.conj(), W_p, P_p)))) / sh2_p
    pop_nt = float(np.sum(np.real(np.einsum("fi,fij,fj->f", (Syh_p - P_p).conj(), W_p, Syh_p - P_p)))) / sh2_p
    log(f"  [mc] population plug-in (K={n_acc}): total={pop_total*100:.3f}%, NT={pop_nt*100:.4f}%")
    # Under this H0 (y = a s + xi, h = s + e) the transfer is real, so the true incompatible share is 0
    # by construction; the large-K plug-in NT above is pure finite-sample bias (~d/(2K)).
    # The population total is corrected for the multiple-coherence bias E[plug] ~ R2 + (1 - R2) d/K.
    pop_total_plugin, pop_nt_plugin = pop_total, pop_nt
    pop_total = (pop_total_plugin - d / n_acc) / (1.0 - d / n_acc)
    pop_nt = 0.0

    rec = {k: [] for k in (
        "total_cv_debiased", "total_cv_undebiased", "NT_split_debiased", "NT_split_undebiased",
        "total_plugin", "NT_plugin_MIM", "NT_naive_cv_total_minus_plugin_compat_undebiased",
        "NT_naive_cv_total_minus_plugin_compat_debiased")}
    for r_i in range(S["mc_reps"]):
        rg = np.random.default_rng(5000 + r_i)
        y, h = gen(rg, L_mc)
        Yt, Ht, fq = multitaper_fft(y, h, fs, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Yb, Hb, fbb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        cv = cv_decompose(Yb, Hb, fbb, band=(float(fbb[0]), float(fbb[-1])), basis=B4, include_loose_cones=False)
        k_cd = (L_mc // 2) * Yb.shape[1]
        wf = (k_cd - d) / k_cd
        Syy_a, Syh_a, Shh_a, k_all = cross_spectra_from_tapers(Yb, Hb)
        W_pl = np.linalg.inv(Syy_a + 1e-9 * np.eye(d)[None])
        P_pl = project_NAT(Syh_a, W_pl, basis=None)
        sh2 = float(np.sum(Shh_a))
        tot_pl = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Syh_a.conj(), W_pl, Syh_a)))) / sh2
        dc_pl = float(np.sum(np.real(np.einsum("fi,fij,fj->f", P_pl.conj(), W_pl, P_pl)))) / sh2
        Q_pl = Syh_a - P_pl
        mim_pl = float(np.sum(np.real(np.einsum("fi,fij,fj->f", Q_pl.conj(), W_pl, Q_pl)))) / sh2
        wf_all = (k_all - d) / k_all
        rec["total_cv_debiased"].append(cv["total"])
        rec["total_cv_undebiased"].append(cv["total"] / wf)
        rec["NT_split_debiased"].append(cv["cert"]["NT"])
        rec["NT_split_undebiased"].append(cv["cert"]["NT"] / wf)
        rec["total_plugin"].append(tot_pl)
        rec["NT_plugin_MIM"].append(mim_pl)
        rec["NT_naive_cv_total_minus_plugin_compat_undebiased"].append(cv["total"] / wf - dc_pl)
        rec["NT_naive_cv_total_minus_plugin_compat_debiased"].append(cv["total"] - wf_all * dc_pl)
        if r_i % 20 == 0:
            log(f"  [mc] rep {r_i}: total_deb={cv['total']*100:.2f}%, NT={cv['cert']['NT']*100:+.3f}%")

    def _st(arr, truth):
        a = np.asarray(arr, dtype=np.float64) * 100.0
        m, sd = float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        se = sd / np.sqrt(len(a))
        return {"mean_pct": m, "sd_pct": sd, "ci95_pct": [m - 1.96 * se, m + 1.96 * se],
                "truth_pct": truth * 100.0, "bias_pp": m - truth * 100.0,
                "bias_ci95_pp": [m - 1.96 * se - truth * 100.0, m + 1.96 * se - truth * 100.0]}

    out = {
        "design": {"L": L_mc, "K_tapers": 4, "K_eff_CD": (L_mc // 2) * 4, "d": d, "n_rep": S["mc_reps"],
                   "seeds": "5000 + rep (identical generator to the calibration Monte Carlo)", "population_K": n_acc},
        "population_truth_pct": {"R2_total_bias_corrected": pop_total * 100.0, "incomp_NT_by_construction": 0.0,
                                 "R2_total_plugin_largeK": pop_total_plugin * 100.0, "incomp_NT_plugin_largeK": pop_nt_plugin * 100.0,
                                 "compat_NT_plugin_largeK": pop_dc * 100.0},
        "estimators": {},
        "r1_reported_undebiased_wishart_inflation_note": (
            "The calibration module reported R2_total_debiased * (K/(K-d) - 1), i.e. the gap between the un-debiased and debiased "
            "CV totals. It is not the null bias of an incompatible-variance estimator."),
    }
    truth_for = {
        "total_cv_debiased": pop_total, "total_cv_undebiased": pop_total, "total_plugin": pop_total,
        "NT_split_debiased": pop_nt, "NT_split_undebiased": pop_nt, "NT_plugin_MIM": pop_nt,
        "NT_naive_cv_total_minus_plugin_compat_undebiased": pop_nt,
        "NT_naive_cv_total_minus_plugin_compat_debiased": pop_nt,
    }
    for k, v in rec.items():
        out["estimators"][k] = _st(v, truth_for[k])
    gap = np.asarray(rec["total_cv_undebiased"]) - np.asarray(rec["total_cv_debiased"])
    out["undebiased_minus_debiased_total_gap"] = _st(gap, 0.0)
    return out


# ---------------------------------------------------------------------------
# Module ied
# ---------------------------------------------------------------------------

def _cohort_summary(rows: list[dict], draws: list[dict], n_mc: int, seed: int, keys=("total", "NT", "NT_tau")) -> dict:
    out = {}
    for i, k in enumerate(keys):
        vals = [r["obs"][k] for r in rows]
        nulls = [d[k] for d in draws]
        out[k] = group_block(vals, nulls, n_mc, seed + i)
    raw_viol = [r for r in rows if r["obs"]["NT_tau"] > r["obs"]["NT"]]
    cen_viol = [r for r in rows if r["null"]["NT_tau"]["obs_minus_null_mean"] > r["null"]["NT"]["obs_minus_null_mean"]]
    out["monotonicity_NT_tau_gt_NT"] = {
        "raw_n": len(raw_viol), "raw_ids": [r["id"] for r in raw_viol],
        "null_centred_n": len(cen_viol), "null_centred_ids": [r["id"] for r in cen_viol],
    }
    return out


def run_ied(S: dict) -> dict:
    from recoverability.io_datasets import load_boran_nix_session, load_koessler_networks, load_coreg_spikes_run
    from calibration_and_cohorts import batched_refitted_surrogates_gpu
    from gpu_engines import gpu_pca_refitted_surrogates

    n_perm, n_mc, cap = S["n_perm"], S["n_mc"], S["max_subjects"]
    r4 = json.loads((ROOT / "results" / "calibration" / "r4_ied_and_units.json").read_text(encoding="utf-8"))
    out = {}

    # ---- Boran units (same pipeline and seeds as calibration module 4; now with surrogate means) ----
    h5_files = sorted((data_paths.D76994 / "data_nix").glob("Data_Subject_*_Session_*.h5"))
    by_subj: dict[str, dict] = {}
    skipped_files = []
    for hf in h5_files:
        d = load_boran_nix_session(hf)
        if d is None:
            skipped_files.append(hf.name)
            continue
        sub = d["subject_boran"]
        ur = d["unit_rates"]
        h_u = np.mean((ur - np.mean(ur, axis=(1, 2), keepdims=True)) / (np.std(ur, axis=(1, 2), keepdims=True) + 1e-12), axis=0)
        yf, huf = harmonize_epoch_pair(d["y_epochs"], h_u, d["fs_scalp"], d["fs_scalp"], 200.0, 1.5, 40.0)
        rec = by_subj.setdefault(sub, {"y_list": [], "hu_list": [], "n_units": 0, "n_sessions": 0})
        if not rec["y_list"] or rec["y_list"][0].shape[2] == yf.shape[2]:
            rec["y_list"].append(yf / (rms(yf) + 1e-12))
            rec["hu_list"].append(huf / (rms(huf) + 1e-12))
            rec["n_units"] += int(ur.shape[0])
            rec["n_sessions"] += 1
    u_rows, u_draws = [], []
    for idx_u, (sub, rec) in enumerate(sorted(by_subj.items())):
        if cap is not None and idx_u >= cap:
            break
        by_f, bhu_f = [[], [], [], []], [[], [], [], []]
        for ys, hus in zip(rec["y_list"], rec["hu_list"]):
            bsz = ys.shape[0] // 4
            if bsz < 2:
                continue
            for kf in range(4):
                by_f[kf].append(ys[kf * bsz:(kf + 1) * bsz])
                bhu_f[kf].append(hus[kf * bsz:(kf + 1) * bsz])
        ses_blocks, cur = [], 0
        for kf in range(4):
            for arr_s in by_f[kf]:
                ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
                cur += arr_s.shape[0]
        y_c = np.concatenate([np.concatenate(b, axis=0) for b in by_f], axis=0)
        hu_c = np.concatenate([np.concatenate(b, axis=0) for b in bhu_f], axis=0)
        yr, _ = apply_avg_ref(y_c)
        Yt, Ht, fq = multitaper_fft(yr, hu_c, 200.0, 2.5, 4)
        bm = (fq >= 2.0) & (fq <= 40.0)
        inf = batched_refitted_surrogates_gpu(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], make_folds(yr.shape[0], 4),
                                              session_blocks=ses_blocks, n_perm=n_perm, seed=300 + idx_u)
        dr = {k: inf["surrogate_draws"][k] for k in ("total", "NT", "NT_tau")}
        obs = {"total": inf["total"], "NT": inf["cert"]["NT"], "NT_tau": inf["cert"]["NT_tau"]}
        u_rows.append({"id": sub, "subject": sub, "n_trials": int(yr.shape[0]), "n_units": rec["n_units"],
                       "obs": obs, "null": {k: null_summary(obs[k], dr[k]) for k in dr}})
        u_draws.append(dr)
        log(f"  [ied/Boran] {sub}: tot={obs['total']*100:.3f}% (null {np.mean(dr['total'])*100:.3f}), NT_tau={obs['NT_tau']*100:.3f}% (null {np.mean(dr['NT_tau'])*100:.3f})")
    out["boran_units"] = {"subjects": u_rows, "group": _cohort_summary(u_rows, u_draws, n_mc, 81),
                          "skipped_files": skipped_files,
                          "subjects_in_data_but_not_analysed_note": "Subjects with no hippocampal units return None from load_boran_nix_session."}

    # ---- Koessler (unified q rule for the pre-template values: A11) ----
    prev_k = {r["network_id"]: r for r in r4["koessler_mesial_spikes"]["networks"]}
    nets = load_koessler_networks()
    k_rows, k_draws = [], []
    for idx_k, net in enumerate(nets):
        if cap is not None and idx_k >= cap:
            break
        eeg_ep, hipp_ep, fs = net["eeg_epochs"], net["hipp_epochs"], net["fs"]
        h_ev = np.mean(hipp_ep, axis=0)
        best_j = int(np.argmax(np.sum((h_ev - h_ev.mean(axis=0, keepdims=True)) ** 2, axis=0)))
        yf, hf = harmonize_epoch_pair(eeg_ep, hipp_ep[:, :, best_j], fs, fs, 200.0, 1.5, 40.0)
        yr, _ = apply_avg_ref(yf)
        L_k, d_k = yr.shape[0], yr.shape[2]
        k_eff = (L_k // 2) * 2
        q_k = None if k_eff >= 3 * d_k + 6 else q_rule(k_eff, 14)
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 40.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L_k, 4)
        seed = 600 + idx_k
        if q_k is None:
            inf = batched_refitted_surrogates_gpu(Yb, Hb, fb, folds, max_pca_rank=None, n_perm=n_perm, seed=seed)
            obs = {"total": inf["total"], "NT": inf["cert"]["NT"], "NT_tau": inf["cert"]["NT_tau"]}
            dr = {k: inf["surrogate_draws"][k] for k in ("total", "NT", "NT_tau")}
        else:
            cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q_k, include_loose_cones=False)
            obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
            sg_ = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q_k, n_perm=n_perm, seed=seed)
            dr = {"total": pca_total_surrogates(Yb, Hb, folds, q_k, n_perm, seed),
                  "NT": sg_["surrogate_draws"]["NT"], "NT_tau": sg_["surrogate_draws"]["NT_tau"]}
        pk = prev_k.get(net["network_id"], {})
        k_rows.append({
            "id": net["network_id"], "network_id": net["network_id"], "patient_id": net["patient_id"],
            "hipp_bipolar_contact": net["hipp_seeg_names"][best_j], "n_trials": L_k, "d": d_k, "K_eff_CD": k_eff,
            "q_unified": q_k, "obs": obs, "null": {k: null_summary(obs[k], dr[k]) for k in dr},
            "r4_values": {"d_retained": pk.get("d_retained"), "R2_total": pk.get("R2_total"), "incomp_NT": pk.get("incomp_NT"), "incomp_NT_tau": pk.get("incomp_NT_tau")},
        })
        k_draws.append(dr)
        log(f"  [ied/Koessler] {net['network_id']} q={q_k}: tot={obs['total']*100:.2f}%, NT={obs['NT']*100:.2f}%, NT_tau={obs['NT_tau']*100:.2f}% (null {np.mean(dr['NT_tau'])*100:.2f})")
    by_pat: dict[str, list[int]] = {}
    for i, r in enumerate(k_rows):
        by_pat.setdefault(r["patient_id"], []).append(i)
    kp_rows, kp_draws = [], []
    for pid, ix in sorted(by_pat.items()):
        # Networks of one patient have disjoint spike sets; independent permutations are valid here.
        obs = {k: float(np.mean([k_rows[i]["obs"][k] for i in ix])) for k in ("total", "NT", "NT_tau")}
        dr = {k: np.mean(np.stack([k_draws[i][k] for i in ix], axis=0), axis=0) for k in ("total", "NT", "NT_tau")}
        kp_rows.append({"id": pid, "patient_id": pid, "n_networks": len(ix), "obs": obs, "null": {k: null_summary(obs[k], dr[k]) for k in dr}})
        kp_draws.append(dr)
    out["koessler"] = {"q_rule": "q = None if K_eff >= 3d + 6 else min(14, max(2, floor((K_eff - 6)/3)))",
                       "networks": k_rows, "patients": kp_rows, "group_patients": _cohort_summary(kp_rows, kp_draws, n_mc, 83)}

    # ---- Zauli (B = n_perm via GPU PCA engine; same preprocessing and seeds as calibration module 4) ----
    prev_z = {r["subject"]: r for r in r4["zauli_256ch_focal_ieds"]["patients"]}
    z_rows, z_draws = [], []
    for idx_z, rf in enumerate(sorted(ZAULI_ROOT.glob("sub-*/eeg/*_epochs.npy"))):
        if cap is not None and len(z_rows) >= cap:
            break
        dz = load_coreg_spikes_run(rf)
        if dz is None:
            continue
        sub = dz["subject"]
        eeg, h, fs = dz["eeg"], dz["h"], dz["fs"]
        pk_t = int(np.argmax(np.mean(np.abs(h), axis=0)))
        hw = int(round(0.250 * fs))
        s0 = max(0, min(h.shape[1] - 2 * hw, pk_t - hw))
        yf, hf = harmonize_epoch_pair(eeg[:, s0:s0 + 2 * hw, :], h[:, s0:s0 + 2 * hw], fs, fs, 200.0, 1.5, 35.0)
        yr, _ = apply_avg_ref(yf)
        L_z = yr.shape[0]
        k_eff = (L_z // 2) * 2
        q_z = q_rule(k_eff, 14)
        Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, 1.5, 2)
        bm = (fq >= 2.0) & (fq <= 35.0)
        Yb, Hb, fb = Yt[:, :, bm, :], Ht[:, :, bm], fq[bm]
        folds = make_folds(L_z, 4)
        cv = cv_decompose(Yb, Hb, fb, band=(float(fb[0]), float(fb[-1])), max_pca_rank=q_z, include_loose_cones=False)
        obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
        sg_ = gpu_pca_refitted_surrogates(Yb, Hb, fb, folds, q_pca=q_z, n_perm=n_perm, seed=800 + idx_z)
        dr = {"total": pca_total_surrogates(Yb, Hb, folds, q_z, n_perm, 800 + idx_z),
              "NT": sg_["surrogate_draws"]["NT"], "NT_tau": sg_["surrogate_draws"]["NT_tau"]}
        pz = prev_z.get(sub, {})
        z_rows.append({
            "id": sub, "subject": sub, "seeg_contact": pz.get("seeg_contact"), "is_hippocampal": pz.get("is_hippocampal"),
            "anatomical_region": pz.get("anatomical_region"), "n_ied_epochs": L_z, "K_eff_CD": k_eff, "q_pca_CD": q_z,
            "obs": obs, "null": {k: null_summary(obs[k], dr[k]) for k in dr},
            "r4_values": {"R2_total": pz.get("R2_total"), "incomp_NT_tau": pz.get("incomp_NT_tau"), "p_NT_tau_B200": (pz.get("pvals_refitted") or {}).get("NT_tau")},
        })
        z_draws.append(dr)
        log(f"  [ied/Zauli] {sub}: tot={obs['total']*100:.2f}%, NT_tau={obs['NT_tau']*100:.2f}% (null {np.mean(dr['NT_tau'])*100:.2f}, p={z_rows[-1]['null']['NT_tau']['p']:.4f})")
    hi = [i for i, r in enumerate(z_rows) if r["is_hippocampal"]]
    ci = [i for i, r in enumerate(z_rows) if not r["is_hippocampal"]]
    out["zauli"] = {
        "patients": z_rows,
        "group_all": _cohort_summary(z_rows, z_draws, n_mc, 85),
        "group_hipp": _cohort_summary([z_rows[i] for i in hi], [z_draws[i] for i in hi], n_mc, 185),
        "group_cortical": _cohort_summary([z_rows[i] for i in ci], [z_draws[i] for i in ci], n_mc, 285),
    }
    return out


# ---------------------------------------------------------------------------
# Module ccep
# ---------------------------------------------------------------------------

def _stim_shaft(desc: str) -> tuple[str, str | None]:
    m = re.search(r"Stimulation of\s+(\S+)", desc)
    stim = m.group(1) if m else ""
    p = parse_bipolar_contact(stim)
    return stim, (p[0] if p else None)


def _ccep_collect_runs(sd: Path):
    coords_mni = {}
    mf = list((sd / "ieeg").glob("*space-MNI*_electrodes.tsv"))
    if mf:
        edf = pd.read_csv(mf[0], sep="\t")
        for _, r in edf.iterrows():
            xyz = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=np.float64)
            if np.nanmax(np.abs(xyz)) < 1.5:
                xyz *= 1000.0
            if np.all(np.isfinite(xyz)):
                coords_mni[str(r["name"]).strip()] = tuple(xyz)
    common_eeg, valid_runs = None, []
    for ef in sorted((sd / "eeg").glob("*_epochs.npy")):
        pf = ef.name.replace("_epochs.npy", "")
        inf_i = sd / "ieeg" / f"{pf}_epochs.npy"
        if not inf_i.exists():
            continue
        ech = pd.read_csv(sd / "eeg" / f"{pf}_channels.tsv", sep="\t")
        ich = pd.read_csv(sd / "ieeg" / f"{pf}_channels.tsv", sep="\t")
        ge = ech.loc[ech["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
        gi = ich.loc[ich["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
        if len(ge) < 60 or len(gi) < 2:
            continue
        ea = np.load(ef, mmap_mode="r")
        ia = np.load(inf_i, mmap_mode="r")
        if ea.shape[0] < 12 or ia.shape[0] < 12:
            continue
        meta_j = json.loads((sd / "eeg" / f"{pf}_epochs.json").read_text(encoding="utf-8"))
        common_eeg = ge if common_eeg is None else [c for c in common_eeg if c in ge]
        valid_runs.append({"ef": ef, "inf_i": inf_i, "ech": ech, "ich": ich, "meta": meta_j, "prefix": pf})
    return coords_mni, common_eeg, valid_runs


def _ccep_windows(fs: float, n0: int, n_t: int) -> dict:
    return {
        "pre": (max(0, n0 - int(0.295 * fs)), n0 - int(0.020 * fs)),
        "post": (n0 + int(0.025 * fs), n0 + int(0.300 * fs)),
        "post400": (n0 + int(0.025 * fs), min(n_t, n0 + int(0.425 * fs))),
    }


def _ccep_stack(lst: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(lst, axis=0)
    return arr.reshape(arr.shape[0] * arr.shape[1], *arr.shape[2:])


def _ccep_eval(yl, hl, q, n_perm, seed, fold_mode="interleaved", band=(3.5, 40.0), surrogates=True, fourier_wf_demean=False):
    from gpu_engines import gpu_multitaper_fft, gpu_pca_refitted_surrogates

    L = len(yl) * 4
    yr, _ = apply_avg_ref(_ccep_stack(yl))
    Yt, Ht, fq = gpu_multitaper_fft(yr, _ccep_stack(hl), 200.0, 1.5, 2)
    if fourier_wf_demean:
        for f_ix in make_folds(L, 4, mode=fold_mode):
            bs = np.sqrt(float(len(f_ix)) / max(float(len(f_ix) - 1), 1.0))
            Yt[f_ix] = bs * (Yt[f_ix] - np.mean(Yt[f_ix], axis=0, keepdims=True))
            Ht[f_ix] = bs * (Ht[f_ix] - np.mean(Ht[f_ix], axis=0, keepdims=True))
    cv = cv_decompose(Yt, Ht, fq, band=band, fold_mode=fold_mode, max_pca_rank=q, include_loose_cones=False)
    obs = {"total": cv["total"], "NT": cv["cert"]["NT"], "NT_tau": cv["cert"]["NT_tau"]}
    if not surrogates:
        return {"obs": obs}, None
    bm = (fq >= band[0]) & (fq <= band[1])
    folds = make_folds(L, 4, mode=fold_mode)
    sg_ = gpu_pca_refitted_surrogates(Yt[:, :, bm, :], Ht[:, :, bm], fq[bm], folds, q_pca=q, n_perm=n_perm, seed=seed)
    dr = {"total": pca_total_surrogates(Yt[:, :, bm, :], Ht[:, :, bm], folds, q, n_perm, seed),
          "NT": sg_["surrogate_draws"]["NT"], "NT_tau": sg_["surrogate_draws"]["NT_tau"]}
    return {"obs": obs, "engine_obs": {"total": sg_["total"], "NT": sg_["cert"]["NT"], "NT_tau": sg_["cert"]["NT_tau"]},
            "null": {k: null_summary(obs[k], dr[k]) for k in dr}}, dr


def _site_demean(yl, hl, sites):
    """Within-fold, within-stimulation-site demeaning across runs (leakage-free: fold k data only)."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(sites):
        groups.setdefault(s, []).append(i)
    keep = [i for g in groups.values() if len(g) >= 2 for i in g]
    if len(keep) < 3:
        return None, None, 0
    y_out, h_out = [], []
    for g in groups.values():
        if len(g) < 2:
            continue
        ya = np.stack([yl[i] for i in g], axis=0)
        ha = np.stack([hl[i] for i in g], axis=0)
        bs = np.sqrt(len(g) / (len(g) - 1.0))
        ya = bs * (ya - ya.mean(axis=0, keepdims=True))
        ha = bs * (ha - ha.mean(axis=0, keepdims=True))
        y_out.extend(list(ya))
        h_out.extend(list(ha))
    return y_out, h_out, len(keep)


def run_ccep(S: dict) -> dict:
    from gpu_engines import is_hipp_mni_box

    n_perm, n_mc, cap = S["n_perm"], S["n_mc"], S["max_subjects"]
    v2c = json.loads((ROOT / "results" / "gpu_controls" / "ccep_and_ied_controls.json").read_text(encoding="utf-8"))
    prev_all = {r["subject"]: r for r in v2c["ccep_unified_pca"]["all_seeg_N35"]["subjects"]}
    prev_hipp = {r["subject"]: r for r in v2c["ccep_unified_pca"]["coord_hipp_seeg_N25"]["subjects"]}
    sub_dirs = sorted(CCEP_ROOT.glob("sub-*"))
    variants = ("orig", "loro")
    rows = {v: [] for v in variants}
    draws = {v: {"pre": [], "post": []} for v in variants}
    hipp_rows, hipp_draws = [], {"pre": [], "post": []}
    excluded = []
    n_done = 0
    for idx_s, sd in enumerate(sub_dirs):
        if cap is not None and n_done >= cap + 1:
            break
        coords_mni, common_eeg, valid_runs = _ccep_collect_runs(sd)
        if not common_eeg or len(common_eeg) < 60 or len(valid_runs) < 3:
            excluded.append({"subject": sd.name, "n_valid_runs": len(valid_runs)})
            continue
        n_done += 1
        # Pass 1: per-run evoked RMS per depth channel (selection statistics), stimulation site.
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
            stim, shaft = _stim_shaft(str(run["meta"].get("Description", "")))
            run.update({"fs": fs, "n0": n0, "gi_mask": gi_mask, "gi_names": gi_names, "finite": finite, "fin": fin,
                        "rms": rms_c, "stim_pair": stim, "stim_shaft": shaft, "n_t": int(i_raw.shape[2])})
            del i_raw
        usable = [r for r in valid_runs if np.any(r["fin"])]
        # Channel choice per run: orig = argmax own evoked RMS (gpu_engines module C); loro = argmax mean evoked RMS over OTHER runs.
        for r_i, run in enumerate(usable):
            run["choice"] = {"orig": int(np.argmax(np.where(run["fin"], run["rms"], -1.0)))}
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
            run["choice"]["loro"] = max(scores, key=scores.get) if scores else None
        # Pass 2: sub-averages and windows.
        data = {v: {"pre": ([], []), "post": ([], []), "post400": ([], []), "sites": [], "channels": []} for v in variants}
        for run in usable:
            fs, n0 = run["fs"], run["n0"]
            e_idx = [run["ech"]["name"].astype(str).tolist().index(c) for c in common_eeg]
            e_raw = np.asarray(np.load(run["ef"], mmap_mode="r")[:, e_idx, :], dtype=np.float64)
            i_raw = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, run["gi_mask"], :], dtype=np.float64)
            y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(e_raw, 4, axis=0)], axis=0)
            win = _ccep_windows(fs, n0, y4.shape[1])
            h4_by_v = {}
            for v in variants:
                ci_ = run["choice"][v]
                if ci_ is None:
                    continue
                h4_by_v[v] = np.stack([np.mean(a[:, ci_, :], axis=0) for a in np.array_split(i_raw, 4, axis=0)], axis=0)
            y_w = {}
            for wn, (a, b) in win.items():
                yf, _ = harmonize_epoch_pair(y4[:, a:b, :], h4_by_v["orig"][:, a:b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
                y_w[wn] = yf / (rms(yf) + 1e-15)
            for v, h4 in h4_by_v.items():
                for wn, (a, b) in win.items():
                    _, hf = harmonize_epoch_pair(y4[:, a:b, :1], h4[:, a:b], fs, fs, fs_target=200.0, fmin=2.5, fmax=40.0)
                    data[v][wn][0].append(y_w[wn])
                    data[v][wn][1].append(hf / (rms(hf) + 1e-15))
                data[v]["sites"].append(run["stim_pair"])
                data[v]["channels"].append(run["gi_names"][run["choice"][v]])
            del e_raw, i_raw
        for v in variants:
            dv = data[v]
            R = len(dv["post"][0])
            if R < 3:
                continue
            k_eff = ((R * 4) // 2) * 2
            q = q_rule(k_eff, 12)
            seed = (5500 if v == "orig" else 15500) + idx_s
            r_pre, d_pre = _ccep_eval(dv["pre"][0], dv["pre"][1], q, n_perm, seed)
            r_post, d_post = _ccep_eval(dv["post"][0], dv["post"][1], q, n_perm, seed)
            r_400, _ = _ccep_eval(dv["post400"][0], dv["post400"][1], q, n_perm, seed, surrogates=False)
            r_wf, _ = _ccep_eval(dv["post"][0], dv["post"][1], q, n_perm, seed, surrogates=False, fourier_wf_demean=True)
            ys, hs, n_site_runs = _site_demean(dv["post"][0], dv["post"][1], dv["sites"])
            r_site = None
            if ys is not None:
                k_s = ((n_site_runs * 4) // 2) * 2
                r_site, _ = _ccep_eval(ys, hs, q_rule(k_s, 12), n_perm, seed, surrogates=False)
                r_site["n_runs"] = n_site_runs
            row = {
                "id": sd.name, "subject": sd.name, "n_runs": R, "n_subaverages": R * 4, "n_eeg_good": len(common_eeg),
                "q_pca_CD": q, "K_eff_CD": k_eff, "channels": dv["channels"], "n_distinct_channels": len(set(dv["channels"])),
                "sites": dv["sites"], "pre": r_pre, "post": r_post, "post400_obs": r_400["obs"],
                "post_within_fold_crossrun_demeaned_obs": r_wf["obs"], "post_within_fold_site_demeaned": r_site,
                "obs": r_post["obs"], "null": r_post["null"],
            }
            if v == "orig" and sd.name in prev_all:
                pa = prev_all[sd.name]
                row["v2c_values"] = {"pre_NT_tau": pa.get("pre_275ms_NT_tau"), "post_NT_tau": pa.get("post_275ms_NT_tau"),
                                     "post_R2_total": pa.get("post_275ms_R2_total"), "n_runs": pa.get("n_runs")}
            rows[v].append(row)
            draws[v]["pre"].append(d_pre)
            draws[v]["post"].append(d_post)
            log(f"  [ccep/{v}] {sd.name} R={R} q={q}: pre NT_tau={r_pre['obs']['NT_tau']*100:.2f}% (null {r_pre['null']['NT_tau']['null_mean']*100:.2f}) | "
                f"post NT_tau={r_post['obs']['NT_tau']*100:.2f}% (null {r_post['null']['NT_tau']['null_mean']*100:.2f}), tot={r_post['obs']['total']*100:.2f}%")

        # Hippocampal recording subset with corrected same-shaft exclusion.
        hipp_names = [nm for nm, xyz in coords_mni.items() if is_hipp_mni_box(xyz)]
        if hipp_names:
            target_h, runs_new, runs_old = None, [], []
            for run in valid_runs:
                gi_names = run["ich"].loc[run["ich"]["status"].astype(str).str.lower() == "good", "name"].astype(str).tolist()
                avail = [c for c in gi_names if c in hipp_names]
                desc = str(run["meta"].get("Description", ""))
                if not avail:
                    continue
                if target_h is None:
                    target_h = avail[0]
                if target_h not in avail:
                    continue
                stim, shaft = _stim_shaft(desc)
                t_parse = parse_bipolar_contact(target_h)
                t_shaft = t_parse[0] if t_parse else None
                if target_h[:2] not in desc:
                    runs_old.append(run["prefix"])
                if shaft is None or t_shaft is None or shaft != t_shaft:
                    runs_new.append(run)
            if target_h is not None and len(runs_new) >= 3:
                y_pr, h_pr, y_po, h_po = [], [], [], []
                for run in runs_new:
                    fs = float(run["ech"]["sampling_frequency"].iloc[0])
                    n0 = int(round(-float(run["meta"].get("BaselinePeriod", [-0.3, 0.0])[0]) * fs))
                    e_idx = [run["ech"]["name"].astype(str).tolist().index(c) for c in common_eeg]
                    i_idx = run["ich"]["name"].astype(str).tolist().index(target_h)
                    er = np.asarray(np.load(run["ef"], mmap_mode="r")[:, e_idx, :], dtype=np.float64)
                    ir = np.asarray(np.load(run["inf_i"], mmap_mode="r")[:, i_idx, :], dtype=np.float64)
                    if not (np.all(np.isfinite(er)) and np.all(np.isfinite(ir))):
                        continue
                    y4 = np.stack([np.mean(a, axis=0).T for a in np.array_split(er, 4, axis=0)], axis=0)
                    h4 = np.stack([np.mean(a, axis=0) for a in np.array_split(ir, 4, axis=0)], axis=0)
                    win = _ccep_windows(fs, n0, y4.shape[1])
                    for wn, (yl_, hl_) in (("pre", (y_pr, h_pr)), ("post", (y_po, h_po))):
                        a, b = win[wn]
                        yf, hf = harmonize_epoch_pair(y4[:, a:b, :], h4[:, a:b], fs, fs, 200.0, 2.5, 40.0)
                        yl_.append(yf / (rms(yf) + 1e-15))
                        hl_.append(hf / (rms(hf) + 1e-15))
                if len(y_po) >= 3:
                    Rh = len(y_po)
                    kh = ((Rh * 4) // 2) * 2
                    qh = q_rule(kh, 12)
                    rp, dp = _ccep_eval(y_pr, h_pr, qh, n_perm, 6500 + idx_s)
                    rc, dc = _ccep_eval(y_po, h_po, qh, n_perm, 6500 + idx_s)
                    hipp_rows.append({
                        "id": sd.name, "subject": sd.name, "hipp_contact": target_h,
                        "mni_mm": [round(float(v), 1) for v in coords_mni[target_h]],
                        "n_runs": Rh, "q_pca_CD": qh, "K_eff_CD": kh,
                        "runs_kept_new_rule": [r["prefix"] for r in runs_new],
                        "n_runs_kept_old_rule": len(runs_old),
                        "stim_pairs_kept": [r["stim_pair"] for r in runs_new if "stim_pair" in r],
                        "pre": rp, "post": rc, "obs": rc["obs"], "null": rc["null"],
                        "v2c_values": {k: prev_hipp.get(sd.name, {}).get(k) for k in ("n_runs", "pre_275ms_NT_tau", "post_275ms_NT_tau", "post_275ms_R2_total")},
                    })
                    hipp_draws["pre"].append(dp)
                    hipp_draws["post"].append(dc)
                    log(f"  [ccep/hipp] {sd.name} {target_h} R={Rh}: post NT_tau={rc['obs']['NT_tau']*100:.2f}% (null {rc['null']['NT_tau']['null_mean']*100:.2f})")

    def _cohort(rows_v, draws_v, seed0):
        if not rows_v:
            return {"n": 0}
        res = {"n_subjects": len(rows_v), "total_runs": int(sum(r["n_runs"] for r in rows_v))}
        for w in ("pre", "post"):
            for i, k in enumerate(("total", "NT", "NT_tau")):
                vals = [r[w]["obs"][k] for r in rows_v]
                res[f"{w}_{k}"] = group_block(vals, [d[k] for d in draws_v[w]], n_mc, seed0 + 10 * (w == "post") + i)
        d_raw = np.array([r["post"]["obs"]["NT_tau"] - r["pre"]["obs"]["NT_tau"] for r in rows_v])
        d_cen = np.array([r["post"]["null"]["NT_tau"]["obs_minus_null_mean"] - r["pre"]["null"]["NT_tau"]["obs_minus_null_mean"] for r in rows_v])
        res["post_minus_pre_NT_tau_raw"] = obs_block(d_raw, seed0 + 30)
        res["post_minus_pre_NT_tau_null_centred"] = obs_block(d_cen, seed0 + 31)
        if "post400_obs" in rows_v[0]:
            res["post400_NT_tau_obs"] = obs_block([r["post400_obs"]["NT_tau"] for r in rows_v], seed0 + 32)
            res["post_crossrun_demeaned_total_obs"] = obs_block([r["post_within_fold_crossrun_demeaned_obs"]["total"] for r in rows_v], seed0 + 33)
            res["post_crossrun_demeaned_NT_tau_obs"] = obs_block([r["post_within_fold_crossrun_demeaned_obs"]["NT_tau"] for r in rows_v], seed0 + 34)
            site = [r for r in rows_v if r["post_within_fold_site_demeaned"] is not None]
            res["post_site_demeaned_total_obs"] = obs_block([r["post_within_fold_site_demeaned"]["obs"]["total"] for r in site], seed0 + 35)
            res["post_site_demeaned_NT_tau_obs"] = obs_block([r["post_within_fold_site_demeaned"]["obs"]["NT_tau"] for r in site], seed0 + 36)
            res["post_site_demeaned_subjects"] = [r["subject"] for r in site]
            res["mean_n_distinct_channels"] = float(np.mean([r["n_distinct_channels"] for r in rows_v]))
        return res

    return {
        "pca_rule": "q = min(12, max(2, floor((K_eff - 6) / 3)))",
        "excluded_subjects": excluded,
        "channel_selection": {
            "orig": "per run, argmax own evoked RMS in 25-250 ms (as in gpu_engines module C; overlaps the 25-300 ms analysis window)",
            "loro": "per run, argmax over channels of the MEAN evoked RMS in the OTHER runs (finite/unsaturated there); run's own data not used for ranking",
        },
        "site_demeaning": "within each fold, subtract the mean over runs that share the stimulated contact pair (sites with >= 2 runs only); Bessel-scaled",
        "all_seeg": {v: {"subjects": rows[v], "group": _cohort(rows[v], draws[v], 7000 if v == "orig" else 17000)} for v in variants},
        "hipp_subset_corrected_shaft_exclusion": {"subjects": hipp_rows, "group": _cohort(hipp_rows, hipp_draws, 27000)},
    }


# ---------------------------------------------------------------------------
# Module wm
# ---------------------------------------------------------------------------

STRICT_BOX = ((16.0, 35.0), (-42.0, -7.0), (-28.0, -5.0))
LENIENT_BOX = ((14.0, 40.0), (-45.0, -3.0), (-30.0, 8.0))


def _in_box(xyz, box) -> bool:
    x, y, z = xyz
    if not np.all(np.isfinite([x, y, z])):
        return False
    return box[0][0] <= abs(x) <= box[0][1] and box[1][0] <= y <= box[1][1] and box[2][0] <= z <= box[2][1]


def _pair_anatomy(pinfo: dict, coords: dict) -> dict:
    shaft = str(pinfo.get("shaft", ""))
    core = shaft.lstrip("m_")
    named_hemi = core[-1] if core and core[-1] in "LR" else None
    mid = [float(v) for v in pinfo["mid_mni"]]
    hemi_x = "L" if mid[0] < 0 else "R"
    return {
        "bipolar_name": pinfo["bipolar_name"],
        "shaft": shaft,
        "anat1": pinfo.get("anat1"), "anat2": pinfo.get("anat2"),
        "pure_roi": bool(pinfo.get("pure_roi")),
        "mni_ch1": [float(v) for v in coords.get(pinfo["ch1"], (np.nan,) * 3)],
        "mni_ch2": [float(v) for v in coords.get(pinfo["ch2"], (np.nan,) * 3)],
        "mid_mni": mid,
        "named_hemisphere": named_hemi,
        "x_hemisphere": hemi_x,
        "hemisphere_consistent": named_hemi is None or named_hemi == hemi_x,
        "named_amygdala": core in ("AL", "AR", "A"),
        "named_entorhinal": core.startswith("EC"),
        "mid_in_strict_box": _in_box(mid, STRICT_BOX),
        "mid_in_lenient_box": _in_box(mid, LENIENT_BOX),
    }


def _anatomy_sets(an: dict) -> dict:
    s1 = an["hemisphere_consistent"] and not an["named_amygdala"] and not an["named_entorhinal"]
    return {"S0_all": True, "S1_name_consistent": s1, "S2_S1_and_lenient_box": s1 and an["mid_in_lenient_box"], "S3_strict_box": an["mid_in_strict_box"]}


def wm_patient(sub, s_list, p_idx, subspace_by_key, cfg, S, prev):
    from calibration_and_cohorts import batched_refitted_surrogates_gpu
    from gpu_engines import eval_delta_a_eta_surrogates_gpu
    from recoverability.io_datasets import load_ds004752_session

    n_perm, n_perm_ph = S["n_perm"], S["n_perm_phase"]
    with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
        loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
    pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == "Hipp"} for ld in loaded]
    shared_bp = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets))) if pair_sets else []
    if not shared_bp:
        return None, None
    common_canon = list(loaded[0]["eeg_canonical"])
    for ld in loaded[1:]:
        common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
    B_r = subspace_by_key["__".join(common_canon)]
    eta2_rule = 0.065 if B_r.shape[1] >= 3 else 0.30
    bp_sel = sorted(shared_bp, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))[:4]
    el = pd.read_csv(s_list[0]["ieeg_electrodes_tsv"], sep="\t")
    coords = {str(r["name"]).strip(): (float(r["x"]), float(r["y"]), float(r["z"])) for _, r in el.iterrows()}
    anatomy = [_pair_anatomy(pair_sets[0][bp], coords) for bp in bp_sel]

    fs_t = float(cfg["fs_target_hz"])
    f_lo, f_hi = cfg["filter_band_hz"]
    n_p = len(bp_sel)
    fb_y = [[] for _ in range(4)]
    fb_h = [[[] for _ in range(4)] for _ in range(n_p)]
    ses_rows = []
    for ld, ps in zip(loaded, pair_sets):
        if ld["y_epochs"].shape[0] == 0:
            ses_rows.append({"session": ld["session"], "n_epochs": 0, "used": False})
            continue
        c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
        y_raw = ld["y_epochs"][:, :, c_idx]
        yf, hfs = None, []
        for j, bp in enumerate(bp_sel):
            pi = ps[bp]
            h_raw = ld["ieeg_epochs"][:, :, pi["idx1"]] - ld["ieeg_epochs"][:, :, pi["idx2"]]
            y_in = y_raw if j == 0 else y_raw[:, :, :2]
            yf_j, hf_j = harmonize_epoch_pair(y_in, h_raw, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
            if j == 0:
                yf = yf_j
            hfs.append(hf_j)
        masks = [detect_clean_epochs(yf, hf_j) for hf_j in hfs]
        common = np.logical_and.reduce(masks)
        row = {"session": ld["session"], "n_epochs": int(yf.shape[0]), "per_pair_clean": [int(m.sum()) for m in masks],
               "common_clean": int(common.sum()), "used": False}
        if common.sum() < 12:
            ses_rows.append(row)
            continue
        yc = yf[common]
        yc = yc / (rms(yc) + 1e-12)
        hcs = [h[common] / (rms(h[common]) + 1e-12) for h in hfs]
        n_s = yc.shape[0]
        guard = 1 if n_s >= 20 else 0
        b_sz = (n_s - 3 * guard) // 4
        if b_sz < 2:
            ses_rows.append(row)
            continue
        row["used"], row["n_retained"] = True, 4 * b_sz
        ses_rows.append(row)
        for kf in range(4):
            st = kf * (b_sz + guard)
            fb_y[kf].append(yc[st:st + b_sz])
            for j in range(n_p):
                fb_h[j][kf].append(hcs[j][st:st + b_sz])
    if not fb_y[0]:
        return None, None
    ses_blocks, cur = [], 0
    for kf in range(4):
        for arr_s in fb_y[kf]:
            ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
            cur += arr_s.shape[0]
    y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
    h_cats = [np.concatenate([np.concatenate(b, axis=0) for b in fb_h[j]], axis=0) for j in range(n_p)]
    L = y_cat.shape[0]
    folds = make_folds(L, 4)
    seed_p = 20261118 + p_idx * 10  # one seed per patient -> one permutation index shared by all pairs
    yr, _ = apply_avg_ref(y_cat)

    # Scalp tapers computed once; depth tapers per pair.
    Yt, _, fq = multitaper_fft(yr, h_cats[0], fs_t, nw=2.5, k_tapers=4)
    bm = (fq >= 2.0) & (fq <= 45.0)
    Yb_full, fb_full = Yt[:, :, bm, :], fq[bm]
    del Yt
    yp_th, _ = extract_band_envelopes(y_cat, h_cats[0], fs_t, carrier_band=(4.0, 8.0))
    ypr_th, _ = apply_avg_ref(yp_th)
    Yt_env, _, fq_env = multitaper_fft(ypr_th, h_cats[0], fs_t, nw=2.0, k_tapers=3)
    bm_env = (fq_env >= 0.5) & (fq_env <= 10.0)
    Yb_env, fb_env = Yt_env[:, :, bm_env, :], fq_env[bm_env]
    del Yt_env
    ph_Y = {}
    for ph, (t0, t1) in list(WIN_CORRECTED.items()) + [("frozen_" + k, tuple(v)) for k, v in cfg["task_windows_s"].items() if k != "full_trial"]:
        i0, i1 = int(round(t0 * fs_t)), int(round(t1 * fs_t))
        Yp, _, fqp = multitaper_fft(yr[:, i0:i1, :], h_cats[0][:, i0:i1], fs_t, nw=2.0, k_tapers=3)
        ph_Y[ph] = (Yp, fqp, i0, i1)

    pair_obs: dict[str, list[float]] = {}
    pair_draws: dict[str, list[np.ndarray]] = {}

    def _put(key, obs, dr=None):
        pair_obs.setdefault(key, []).append(float(obs))
        if dr is not None:
            pair_draws.setdefault(key, []).append(np.asarray(dr, dtype=np.float64))

    for j in range(n_p):
        _, Ht, _ = multitaper_fft(yr[:, :, :1], h_cats[j], fs_t, nw=2.5, k_tapers=4)
        Hb = Ht[:, :, bm]
        inf = batched_refitted_surrogates_gpu(Yb_full, Hb, fb_full, folds, session_blocks=ses_blocks, basis=B_r,
                                              max_pca_rank=None, tau_max_s=0.050, n_perm=n_perm, seed=seed_p)
        sd_ = inf["surrogate_draws"]
        _put("total", inf["total"], sd_["total"])
        for k in ("NT", "NT_tau", "NT_loose", "NA"):
            _put(k, inf["cert"][k], sd_[k])
        _put("NA_robust_rule", inf["cert"]["NA_robust"], sd_["NA_robust"])
        _put("tau_median_ms", 1000.0 * inf["tau_median_s"])
        for eta2 in ETA2_GRID:
            rb = eval_delta_a_eta_surrogates_gpu(Yb_full, Hb, folds, B_r, eta2=eta2, session_blocks=ses_blocks,
                                                 n_perm=n_perm, seed=seed_p, mode="boundary_lf", fast_fp32_lmax=False)
            _put(eta_key(eta2), rb["obs_delta"], rb["surr_draws"])
        _, hp_th = extract_band_envelopes(y_cat[:, :, :1], h_cats[j], fs_t, carrier_band=(4.0, 8.0))
        _, Ht_env, _ = multitaper_fft(ypr_th[:, :, :1], hp_th, fs_t, nw=2.0, k_tapers=3)
        inf_env = batched_refitted_surrogates_gpu(Yb_env, Ht_env[:, :, bm_env], fb_env, folds, session_blocks=ses_blocks,
                                                  basis=None, max_pca_rank=None, tau_max_s=0.250, n_perm=n_perm, seed=seed_p)
        _put("env_total", inf_env["total"], inf_env["surrogate_draws"]["total"])
        _put("env_NT_tau", inf_env["cert"]["NT_tau"], inf_env["surrogate_draws"]["NT_tau"])
        for ph, (Yp, fqp, i0, i1) in ph_Y.items():
            _, Hp, _ = multitaper_fft(yr[:, i0:i1, :1], h_cats[j][:, i0:i1], fs_t, nw=2.0, k_tapers=3)
            bmp = (fqp >= 2.0) & (fqp <= 45.0)
            if ph.startswith("frozen_"):
                cvp = cv_decompose(Yp, Hp, fqp, band=(2.0, 45.0), basis=B_r, max_pca_rank=None, include_loose_cones=False)
                for k in ("NT", "NT_tau", "NA"):
                    _put(f"{ph}__{k}", cvp["cert"][k])
                _put(f"{ph}__total", cvp["total"])
                _put(f"{ph}__dc_NA", cvp["dc"]["NA"])
                continue
            infp = batched_refitted_surrogates_gpu(Yp[:, :, bmp, :], Hp[:, :, bmp], fqp[bmp], folds, session_blocks=ses_blocks,
                                                   basis=B_r, max_pca_rank=None, tau_max_s=0.050, n_perm=n_perm_ph, seed=seed_p)
            sdp = infp["surrogate_draws"]
            _put(f"{ph}__total", infp["total"], sdp["total"])
            for k in ("NT", "NT_tau", "NA"):
                _put(f"{ph}__{k}", infp["cert"][k], sdp[k])
            _put(f"{ph}__NA_robust_rule", infp["cert"]["NA_robust"], sdp["NA_robust"])
            _put(f"{ph}__dc_NA", infp["dc"]["NA"])
        log(f"    {sub} pair {bp_sel[j]}: tot={pair_obs['total'][-1]*100:.2f}%, NT_tau={pair_obs['NT_tau'][-1]*100:.2f}%, "
            f"dA(0.065)={pair_obs[eta_key(0.065)][-1]*100:+.3f}%")

    split = "Discovery" if int(sub.split("-")[1]) <= 5 else "Evaluation"
    rec = {
        "subject": sub, "split": split, "n_sessions": len(s_list), "n_eeg_channels": len(common_canon),
        "d_avg_ref": len(common_canon) - 1, "full_montage": len(common_canon) >= 18, "r_star": int(B_r.shape[1]),
        "eta2_rule": eta2_rule, "pairs": bp_sel, "anatomy": anatomy, "sessions": ses_rows,
        "n_trials_retained_common": int(L), "K_eff_CD": (L // 2) * 4, "seed": seed_p,
        "pair_obs": pair_obs,
        "prev_r2": {k: prev.get(k) for k in ("R2_total", "incomp_NT_tau", "delta_A_eta", "n_trials_retained", "hipp_pairs_analyzed")} if prev else None,
    }
    return rec, {k: np.stack(v, axis=0) for k, v in pair_draws.items()}


def _patient_value(rec, draws, key, mask=None):
    v = np.asarray(rec["pair_obs"][key], dtype=np.float64)
    m = np.ones(len(v), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(m):
        return None, None
    d = draws.get(key)
    return float(np.mean(v[m])), (None if d is None else np.mean(d[m], axis=0))


def _cohorts(recs):
    return {
        "discovery": [r for r in recs if r["split"] == "Discovery"],
        "evaluation": [r for r in recs if r["split"] == "Evaluation"],
        "evaluation_full": [r for r in recs if r["split"] == "Evaluation" and r["full_montage"]],
        "pooled_full": [r for r in recs if r["full_montage"]],
        "pooled_sparse": [r for r in recs if not r["full_montage"]],
        "pooled_all": list(recs),
    }


def _group_metric(pats, draws_by_sub, key, n_mc, seed, masks=None):
    vals, nulls, subs = [], [], []
    for r in pats:
        m = None if masks is None else masks.get(r["subject"])
        v, d = _patient_value(r, draws_by_sub[r["subject"]], key, m)
        if v is None or d is None:
            continue
        vals.append(v)
        nulls.append(d)
        subs.append(r["subject"])
    g = group_block(vals, nulls, n_mc, seed)
    g["subjects"] = subs
    return g


def summarize_wm(recs, draws_by_sub, S) -> dict:
    n_mc = S["n_mc"]
    coh = _cohorts(recs)
    out = {"patients": [{k: v for k, v in r.items() if k != "pair_obs"} | {"patient_obs": {kk: float(np.mean(vv)) for kk, vv in r["pair_obs"].items()}} for r in recs]}
    keys_main = ["total", "NT", "NT_tau", "NT_loose", "NA", "NA_robust_rule", "env_total", "env_NT_tau"] + [eta_key(e) for e in ETA2_GRID]
    out["cohorts"] = {}
    for ci, (cname, pats) in enumerate(coh.items()):
        out["cohorts"][cname] = {
            "n_patients": len(pats),
            "sum_trials_retained_common": int(sum(p["n_trials_retained_common"] for p in pats)),
            **{k: _group_metric(pats, draws_by_sub, k, n_mc, 1000 + 100 * ci + i) for i, k in enumerate(keys_main)},
        }
    cf, cc = out["cohorts"]["evaluation_full"], out["cohorts"]["evaluation"]

    def _p(blk, key):
        v = blk.get(key) if isinstance(blk, dict) else None
        return float(v) if v is not None else 1.0

    out["holm"] = {}
    for e in ETA2_GRID[:4]:
        k = eta_key(e)
        out["holm"][k] = {
            "product_null": holm_bonferroni({"H1_total": _p(cc["total"], "p_group_null_resampling"), "H2_NT_tau": _p(cc["NT_tau"], "p_group_null_resampling"), "H3": _p(cf[k], "p_group_null_resampling")}),
            "sign_flip": holm_bonferroni({"H1_total": _p(cc["total"], "p_sign_flip_reference"), "H2_NT_tau": _p(cc["NT_tau"], "p_sign_flip_reference"), "H3": _p(cf[k], "p_sign_flip_reference")}),
        }

    # A4: H3 robustness (leave-one-patient-out, leave-one-pair-out, specific exclusions)
    rob = {}
    for e in ETA2_GRID[:4]:
        k = eta_key(e)
        rob[k] = {}
        for cname in ("evaluation_full", "pooled_full"):
            pats = coh[cname]
            lopo = []
            for i, drop in enumerate(pats):
                sub_p = [p for p in pats if p["subject"] != drop["subject"]]
                g = _group_metric(sub_p, draws_by_sub, k, n_mc, 5000 + i)
                lopo.append({"dropped": drop["subject"], "mean": g.get("mean"), "p": g.get("p_group_null_resampling"), "p_median": g.get("p_median_product_null")})
            lopair = []
            for i, p in enumerate(pats):
                npair = len(p["pair_obs"][k])
                if npair < 2:
                    continue
                for jj in range(npair):
                    masks = {p["subject"]: [t != jj for t in range(npair)]}
                    g = _group_metric(pats, draws_by_sub, k, n_mc, 6000 + 10 * i + jj, masks=masks)
                    lopair.append({"patient": p["subject"], "dropped_pair": p["pairs"][jj], "mean": g.get("mean"), "p": g.get("p_group_null_resampling")})
            excl2 = [p for p in pats if p["subject"] not in ("sub-01", "sub-15")]
            rob[k][cname] = {
                "leave_one_patient_out": lopo,
                "max_p_lopo": max([x["p"] for x in lopo if x["p"] is not None], default=None),
                "leave_one_pair_out": lopair,
                "max_p_lopair": max([x["p"] for x in lopair if x["p"] is not None], default=None),
                "without_sub01_and_sub15": _group_metric(excl2, draws_by_sub, k, n_mc, 7000),
            }
    out["h3_robustness"] = rob

    # A9: contact anatomy sensitivity sets
    sets = {}
    set_names = ("S0_all", "S1_name_consistent", "S2_S1_and_lenient_box", "S3_strict_box")
    for sname in set_names:
        masks = {r["subject"]: [_anatomy_sets(a)[sname] for a in r["anatomy"]] for r in recs}
        excluded_pairs = [f"{r['subject']}:{r['pairs'][j]}" for r in recs for j, ok in enumerate(masks[r["subject"]]) if not ok]
        blk = {"excluded_pairs": excluded_pairs}
        for cname in ("evaluation", "evaluation_full", "pooled_all", "pooled_full"):
            blk[cname] = {k: _group_metric(coh[cname], draws_by_sub, k, n_mc, 8000 + i, masks=masks) for i, k in enumerate(("total", "NT_tau", eta_key(0.065)))}
        sets[sname] = blk
    out["anatomy_sensitivity"] = sets

    # A1: corrected task windows
    ph_out = {"windows_s": WIN_CORRECTED, "frozen_windows_s": "configs/confirm_frozen.json task_windows_s"}
    for cname in ("pooled_all", "pooled_full"):
        pats = coh[cname]
        if not pats:
            ph_out[cname] = {"n": 0}
            continue
        blk = {}
        for ph in WIN_CORRECTED:
            blk[ph] = {k: _group_metric(pats, draws_by_sub, f"{ph}__{k}", n_mc, 9000 + i) for i, k in enumerate(("total", "NT", "NT_tau", "NA", "NA_robust_rule"))}
        contr = {}
        for a, b in (("maintenance_matched_2s", "encoding"), ("maintenance_full", "encoding")):
            for k in ("total", "NT", "NT_tau", "NA", "NA_robust_rule", "dc_NA"):
                diff = [float(np.mean(r["pair_obs"][f"{a}__{k}"]) - np.mean(r["pair_obs"][f"{b}__{k}"])) for r in pats]
                contr[f"{a}_minus_{b}__{k}"] = obs_block(diff)
            dcen = []
            for r in pats:
                dd = draws_by_sub[r["subject"]]
                ca = np.mean(r["pair_obs"][f"{a}__NT_tau"]) - np.mean(dd[f"{a}__NT_tau"])
                cb = np.mean(r["pair_obs"][f"{b}__NT_tau"]) - np.mean(dd[f"{b}__NT_tau"])
                dcen.append(float(ca - cb))
            contr[f"{a}_minus_{b}__NT_tau_null_centred"] = obs_block(dcen)
            for k in ("total", "NT", "NT_tau", "NA", "dc_NA"):
                fa, fb_ = f"frozen_{a}__{k}", f"frozen_{b}__{k}"
                if fa in pats[0]["pair_obs"] and fb_ in pats[0]["pair_obs"]:
                    diff = [float(np.mean(r["pair_obs"][fa]) - np.mean(r["pair_obs"][fb_])) for r in pats]
                    contr[f"FROZEN_{a}_minus_{b}__{k}"] = obs_block(diff)
        blk["contrasts_sign_flip"] = contr
        ph_out[cname] = blk
    out["task_phases"] = ph_out

    # A12: monotonicity (pair and patient level), raw vs null-centred
    mono = {"pairs_raw": [], "pairs_centred": [], "patients_raw": [], "patients_centred": []}
    for r in recs:
        dd = draws_by_sub[r["subject"]]
        nt, tau = np.asarray(r["pair_obs"]["NT"]), np.asarray(r["pair_obs"]["NT_tau"])
        nt_c = nt - dd["NT"].mean(axis=1)
        tau_c = tau - dd["NT_tau"].mean(axis=1)
        for j in range(len(nt)):
            if tau[j] > nt[j]:
                mono["pairs_raw"].append(f"{r['subject']}:{r['pairs'][j]}")
            if tau_c[j] > nt_c[j]:
                mono["pairs_centred"].append(f"{r['subject']}:{r['pairs'][j]}")
        if tau.mean() > nt.mean():
            mono["patients_raw"].append(r["subject"])
        if tau_c.mean() > nt_c.mean():
            mono["patients_centred"].append(r["subject"])
    out["monotonicity_NT_tau_gt_NT"] = mono
    return out


def run_wm(S: dict, out_dir: Path) -> dict:
    from recoverability.io_datasets import list_ds004752_sessions

    cfg = json.loads((ROOT / "configs" / "confirm_frozen.json").read_text(encoding="utf-8"))
    r2_prev = json.loads((ROOT / "results" / "calibration" / "r2_wm_reconciled.json").read_text(encoding="utf-8"))
    prev_by_sub = {p["subject"]: p for p in r2_prev["patients"]}
    subspace_by_key = subspace_lookup_bilateral()
    by_sub: dict[str, list[dict]] = {}
    for s in list_ds004752_sessions():
        by_sub.setdefault(s["subject"], []).append(s)
    cache = out_dir / "wm_patients"
    recs, draws_by_sub, skipped = [], {}, []
    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        if S.get("wm_subjects") is not None and sub not in S["wm_subjects"]:
            continue
        pj, pn = cache / f"{sub}.json", cache / f"{sub}.npz"
        if pj.exists() and pn.exists():
            rec = json.loads(pj.read_text(encoding="utf-8"))
            z = np.load(pn)
            draws_by_sub[sub] = {k: np.asarray(z[k]) for k in z.files}
            recs.append(rec)
            log(f"  [wm] cached {sub}")
            continue
        t0 = time.time()
        rec, dr = wm_patient(sub, s_list, p_idx, subspace_by_key, cfg, S, prev_by_sub.get(sub))
        if rec is None:
            skipped.append(sub)
            continue
        write_new_json(pj, rec)
        write_new_npz(pn, dr)
        recs.append(rec)
        draws_by_sub[sub] = dr
        log(f"  [wm] {sub} done in {time.time()-t0:.0f}s (L={rec['n_trials_retained_common']}, pairs={len(rec['pairs'])})")
    out = summarize_wm(recs, draws_by_sub, S)
    out["skipped_subjects"] = skipped
    out["notes"] = [
        "All pairs of a patient use the same retained trials (intersection of per-pair clean masks) and the same seed, "
        "so surrogate draw b uses one within-session permutation for every pair (synchronised).",
        "Delta_{A,eta} keys dA_eta* use least-favourable boundary surrogates (eval_delta_a_eta_surrogates_gpu, mode='boundary_lf').",
        "NA_robust_rule uses the code's eta^2 rule (0.065 if r* >= 3 else 0.30) with interior N_A surrogates (as in calibration module 2).",
    ]
    return out


# ---------------------------------------------------------------------------
# Module unseen
# ---------------------------------------------------------------------------

_BEM_CACHE: dict = {}


def _find_bem_solution(subj: str, report: dict) -> tuple[Path | None, bool]:
    want = None
    for k, v in (report.get("input_sha256") or {}).items():
        if str(k).endswith(f"{subj}-ico4-bem-sol.fif"):
            want = v
    cands = sorted(HCP_DERIV_ROOT.glob(f"*/{subj}/bem/{subj}-ico4-bem-sol.fif"))
    if want is not None:
        for c in cands:
            if file_sha256(c) == want:
                return c, True
    return (cands[0] if cands else None), False


def _bem_solution(hdir: Path, skull_scale: float):
    import mne
    from mne.io.constants import FIFF

    key = (hdir.name, float(skull_scale))
    if key in _BEM_CACHE:
        return _BEM_CACHE[key]
    report = json.loads((hdir / "report.json").read_text(encoding="utf-8"))
    path, sha_ok = _find_bem_solution(hdir.name, report)
    if path is None:
        raise FileNotFoundError(f"No BEM solution found for {hdir.name}")
    sol0 = mne.read_bem_solution(str(path), verbose="ERROR")
    sig0 = [float(s["sigma"]) for s in sol0["surfs"]]
    if skull_scale == 1.0:
        res = (sol0, {"path": str(path), "sha256_match": sha_ok, "sigma": sig0})
    else:
        surfs = copy.deepcopy(sol0["surfs"])
        for s in surfs:
            if int(s["id"]) == int(FIFF.FIFFV_BEM_SURF_ID_SKULL):
                s["sigma"] = float(s["sigma"]) * skull_scale
        sol = mne.make_bem_solution(surfs, verbose="ERROR")
        res = (sol, {"path": str(path), "sha256_match": sha_ok, "sigma": [float(s["sigma"]) for s in surfs]})
    _BEM_CACHE[key] = res
    return res


def _fixed_leadfield(hdir: Path, ch_names: list[str], jitter_mm: float = 0.0, jitter_seed: int = 0, skull_scale: float = 1.0):
    import mne

    fwd = mne.read_forward_solution(str(hdir / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    # The forward file's measurement info is reduced (no 'comps'), so build a fresh EEG info and copy
    # each electrode's stored location vector and coordinate frame verbatim.
    src_chs = {ch["ch_name"]: ch for ch in fwd["info"]["chs"]}
    info = mne.create_info(list(ch_names), sfreq=1000.0, ch_types="eeg", verbose="ERROR")
    for ch in info["chs"]:
        ch["loc"][:] = np.asarray(src_chs[ch["ch_name"]]["loc"], dtype=np.float64)
        ch["coord_frame"] = src_chs[ch["ch_name"]]["coord_frame"]
    disp = np.zeros((len(ch_names), 3))
    if jitter_mm > 0:
        rg = np.random.default_rng(jitter_seed)
        disp = rg.normal(0.0, jitter_mm / 1000.0 / np.sqrt(2.0), size=(len(ch_names), 3))
        for i, ch in enumerate(info["chs"]):
            ch["loc"][:3] = ch["loc"][:3] + disp[i]
    sol, bem_meta = _bem_solution(hdir, skull_scale)
    fwd_p = mne.make_forward_solution(info, trans=fwd["mri_head_t"], src=fwd["src"], bem=sol, meg=False, eeg=True,
                                      mindist=0.0, n_jobs=4, verbose="ERROR")
    try:
        fwd_f = mne.convert_forward_solution(fwd_p, surf_ori=True, force_fixed=True, use_cps=False, copy=True, verbose="ERROR")
        G_all = np.asarray(fwd_f["sol"]["data"], dtype=np.float64)
        names = fwd_f["info"]["ch_names"]
        how = "convert_forward_solution(force_fixed)"
    except Exception as exc:  # manual projection of the free-orientation gain onto the source normals
        nn = np.concatenate([s["nn"][s["vertno"]] for s in fwd_p["src"]], axis=0)
        G_free = np.asarray(fwd_p["sol"]["data"], dtype=np.float64)
        G_all = np.einsum("cvk,vk->cv", G_free.reshape(G_free.shape[0], -1, 3), nn)
        names = fwd_p["info"]["ch_names"]
        how = f"manual normal projection ({type(exc).__name__})"
    order = [names.index(c) for c in ch_names]
    G = G_all[order]
    if G.shape[1] != fwd["nsource"]:
        raise RuntimeError(f"Source count changed {fwd['nsource']} -> {G.shape[1]}")
    return G, {"bem": bem_meta, "fixed_orientation": how, "requested_rms_displacement_mm": float(jitter_mm),
               "applied_3d_rms_mm": float(np.sqrt(np.mean(np.sum(disp ** 2, axis=1))) * 1000.0)}


def run_unseen(S: dict) -> dict:
    from recoverability.io_datasets import list_ds004752_sessions, load_ds004752_session
    from recoverability.surrogates import run_surrogate_inference
    import mne
    import scipy.signal as sg

    hcp_dirs = sorted(p for p in HCP_FWD_ROOT.iterdir() if p.is_dir() and (p / "hippunfold-hippocampal-fixed-leadfield.npy").exists())
    fwd0 = mne.read_forward_solution(str(hcp_dirs[0] / "hippunfold-hippocampal-fwd.fif"), verbose="ERROR")
    fwd_chs = fwd0["info"]["ch_names"]
    hcp_lfs = []
    for hd in hcp_dirs:
        lf = np.asarray(np.load(hd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r"), dtype=np.float64)
        meta = np.load(hd / "hippunfold-hippocampal-source-metadata.npz")
        hcp_lfs.append((hd.name, lf, np.asarray(meta["area_weights_m2"], dtype=np.float64), np.asarray(meta["hemisphere_code"]), hd))
    by_sub: dict[str, list[dict]] = {}
    for s in list_ds004752_sessions():
        by_sub.setdefault(s["subject"], []).append(s)
    stage_a = json.loads((ROOT / "results" / "hybrid_bem_control" / "hybrid_bem_summary.json").read_text(encoding="utf-8"))
    prev_a1 = {r["subject"]: r for r in stage_a["A1_leave_anatomy_out_human_bem_null"]["subjects"]}

    subj_rows = []
    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        if S["max_subjects"] is not None and len(subj_rows) >= max(1, S["max_subjects"] - 1):
            break
        # ---- identical data construction to hybrid_bem_control.run_semi_empirical_bem_null ----
        d0 = load_ds004752_session(s_list[0], only_artifact_free=True)
        if len(d0["eeg_canonical"]) < 18:
            continue
        hipp_pairs = [p for p in d0["bipolar_pairs"] if p["roi"] == "Hipp"]
        if not hipp_pairs:
            continue
        canon = d0["eeg_canonical"]
        p0_name = hipp_pairs[0]["bipolar_name"]
        y_blks, h_blks = [], []
        for s_info in s_list[:3]:
            ds = load_ds004752_session(s_info, only_artifact_free=True)
            p_match = [p for p in ds["bipolar_pairs"] if p["bipolar_name"] == p0_name]
            if not p_match or not all(c in ds["eeg_canonical"] for c in canon):
                continue
            c_ix = [ds["eeg_canonical"].index(c) for c in canon]
            pm = p_match[0]
            yf, hf = harmonize_epoch_pair(ds["y_epochs"][:, :, c_ix], ds["ieeg_epochs"][:, :, pm["idx1"]] - ds["ieeg_epochs"][:, :, pm["idx2"]],
                                          ds["fs_eeg"], ds["fs_ieeg"], fs_target=200.0, fmin=1.0, fmax=45.0)
            cl = detect_clean_epochs(yf, hf)
            if cl.sum() >= 10:
                yc, hc = yf[cl], hf[cl]
                y_blks.append(yc / (np.sqrt(np.mean(yc ** 2)) + 1e-12))
                h_blks.append(hc / (np.sqrt(np.mean(hc ** 2)) + 1e-12))
        if not y_blks:
            continue
        y_real = np.concatenate(y_blks, axis=0)
        h_real = np.concatenate(h_blks, axis=0)
        L = y_real.shape[0]
        if L < 24:
            continue
        h_perm = np.roll(h_real, shift=L // 2, axis=0)
        ch_idx = np.array([fwd_chs.index(c) for c in canon], dtype=np.int64)
        U_r = avg_ref_basis(len(canon))
        j_held = p_idx % len(hcp_lfs)
        held_name, lf_held, areas_held, hemi_held, hdir = hcp_lfs[j_held]
        left_mask = hemi_held < 0
        a_sub = areas_held[left_mask]
        mid_split = len(a_sub) // 2
        covs_49 = []
        for j_hcp, (_, lf_j, ar_j, _, _) in enumerate(hcp_lfs):
            if j_hcp == j_held:
                continue
            lfw = (U_r.T @ lf_j[ch_idx]) * np.sqrt(np.maximum(ar_j, 0.0))[None, :]
            cs = lfw @ lfw.T
            covs_49.append(cs / max(float(np.trace(cs)), 1e-30))
        _, evecs_49 = np.linalg.eigh(np.mean(covs_49, axis=0))
        B_49 = evecs_49[:, ::-1][:, :4].copy()
        e_loc = np.roll(h_real, shift=max(1, L // 3), axis=0)
        sos_lo = sg.butter(3, [2.0 / 100.0, 10.0 / 100.0], btype="bandpass", output="sos")
        s1 = sg.sosfiltfilt(sos_lo, h_perm, axis=1)
        s1 /= np.sqrt(np.mean(s1 ** 2)) + 1e-12
        s_cond = 0.70 * s1 + 0.50 * h_perm
        s_cond /= np.sqrt(np.mean(s_cond ** 2)) + 1e-12
        h_obs = 0.38 * s_cond + 0.925 * e_loc

        def _topos(lf_rows):
            lf_sub = lf_rows[:, left_mask]
            t1 = (lf_sub[:, :mid_split] * a_sub[:mid_split][None, :]).sum(axis=1)
            t2 = (lf_sub[:, mid_split:] * a_sub[mid_split:][None, :]).sum(axis=1)
            return t1 / (np.linalg.norm(t1) + 1e-30), t2 / (np.linalg.norm(t2) + 1e-30)

        def _evaluate(lf_rows):
            t1, t2 = _topos(lf_rows)
            y_h = y_real + 1.15 * (0.75 * s1[:, :, None] * t1[None, None, :] + 0.45 * h_perm[:, :, None] * t2[None, None, :])
            yr, _ = apply_avg_ref(y_h, basis=U_r)
            Yt, Ht, fq = multitaper_fft(yr, h_obs, 200.0, nw=2.5, k_tapers=4)
            inf = run_surrogate_inference(Yt, Ht, fq, band=(2.0, 45.0), basis=B_49, fold_mode="contiguous", max_pca_rank=None,
                                          tau_max_s=0.050, n_perm=S["n_perm_unseen"], seed=20261118 + p_idx, device="auto")
            tot = max(inf["total"], 1e-6)
            g1, g2 = U_r.T @ t1, U_r.T @ t2
            P_perp = np.eye(B_49.shape[0]) - B_49 @ B_49.T
            return {
                "R2_total": inf["total"], "cert_NT": inf["cert"]["NT"], "cert_NT_tau": inf["cert"]["NT_tau"],
                "cert_NT_loose_debiased": inf["cert_debiased"]["NT_loose"], "cert_NA": inf["cert"]["NA"],
                "cert_NA_robust": inf["cert"]["NA_robust"], "cert_NAT": inf["cert"]["NAT"],
                "share_NT_tau": inf["cert"]["NT_tau"] / tot, "share_NA": inf["cert"]["NA"] / tot, "share_NA_robust": inf["cert"]["NA_robust"] / tot,
                "eta2_topo1_vs_B49": float(np.sum((P_perp @ g1) ** 2) / max(np.sum((B_49 @ (B_49.T @ g1)) ** 2), 1e-30)),
                "eta2_topo2_vs_B49": float(np.sum((P_perp @ g2) ** 2) / max(np.sum((B_49 @ (B_49.T @ g2)) ** 2), 1e-30)),
                "p_NA": inf["pvals"].get("NA"), "p_NA_robust_interior": inf["pvals"].get("NA_robust"),
            }

        lf_stored = lf_held[ch_idx]
        variants = {"template_stored_leadfield": (lf_stored, {"source": "hippunfold-hippocampal-fixed-leadfield.npy"})}
        G0, meta0 = _fixed_leadfield(hdir, canon)
        rel_err = float(np.linalg.norm(U_r.T @ (G0 - lf_stored)) / max(np.linalg.norm(U_r.T @ lf_stored), 1e-30))
        meta0["rel_error_vs_stored_avgref"] = rel_err
        variants["template_recomputed"] = (G0, meta0)
        for sig in (5.0, 10.0):
            for k in range(S["n_jitter"]):
                G, m = _fixed_leadfield(hdir, canon, jitter_mm=sig, jitter_seed=100000 + 1000 * p_idx + 10 * int(sig) + k)
                variants[f"jitter_{int(sig)}mm_draw{k}"] = (G, m)
        for sc in (0.5, 2.0):
            G, m = _fixed_leadfield(hdir, canon, skull_scale=sc)
            variants[f"skull_sigma_x{sc:g}"] = (G, m)
        row = {"subject": sub, "held_out_hcp_anatomy": held_name, "n_eeg_channels": len(canon), "n_trials": int(L),
               "hybrid_bem_values": {k: prev_a1.get(sub, {}).get(k) for k in ("R2_total", "cert_NA_robust_leave1out", "cert_NA_unreg_leave1out", "n_trials")},
               "variants": {}}
        for vname, (G, meta) in variants.items():
            res = _evaluate(G)
            res["leadfield_rel_change_vs_recomputed_template_avgref"] = float(np.linalg.norm(U_r.T @ (G - G0)) / max(np.linalg.norm(U_r.T @ G0), 1e-30))
            res["meta"] = meta
            row["variants"][vname] = res
            log(f"  [unseen] {sub} {vname}: tot={res['R2_total']*100:.2f}%, NA={res['cert_NA']*100:+.3f}%, dA={res['cert_NA_robust']*100:+.4f}%, "
                f"dLF={res['leadfield_rel_change_vs_recomputed_template_avgref']:.3f}")
        subj_rows.append(row)

    groups = {}
    if subj_rows:
        for vname in subj_rows[0]["variants"]:
            vals = lambda k: np.array([r["variants"][vname][k] for r in subj_rows], dtype=np.float64)
            groups[vname] = {
                "R2_total": obs_block(vals("R2_total")),
                "cert_NA_robust": obs_block(vals("cert_NA_robust")),
                "cert_NA": obs_block(vals("cert_NA")),
                "cert_NT_tau": obs_block(vals("cert_NT_tau")),
                "median_share_NA_robust": float(np.median(vals("share_NA_robust"))),
                "median_share_NA": float(np.median(vals("share_NA"))),
                "median_share_NT_tau": float(np.median(vals("share_NT_tau"))),
                "n_NA_robust_positive": int(np.sum(vals("cert_NA_robust") > 0)),
                "median_eta2_topo1": float(np.median(vals("eta2_topo1_vs_B49"))),
                "median_eta2_topo2": float(np.median(vals("eta2_topo2_vs_B49"))),
            }
    return {
        "design": {
            "data": "identical to the hybrid BEM control (same subjects, trials, held-out anatomy p_idx % 50, B_49, injection gains)",
            "perturbations": "injecting forward model only; jitter = isotropic 3-D displacement with per-axis SD sigma/sqrt(2), "
                             "then MNE projects electrodes onto the scalp (approx. sigma RMS tangential); skull conductivity scaled x0.5 / x2",
            "not_covered": "skull defects/burr holes, anisotropic or CSF compartments, non-smooth source configurations",
        },
        "subjects": subj_rows,
        "groups": groups,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MODULE_ORDER = ("population", "overlap", "mc", "ied", "ccep", "wm", "unseen")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", default="all", help="comma-separated subset of " + ",".join(MODULE_ORDER) + " or 'all'")
    ap.add_argument("--smoke", action="store_true", help="tiny permutation counts and subject caps; writes to results/primary_smoke")
    args = ap.parse_args()
    mode = "smoke" if args.smoke else "full"
    S = SETTINGS[mode]
    mods = MODULE_ORDER if args.modules == "all" else tuple(m.strip() for m in args.modules.split(",") if m.strip())
    bad = [m for m in mods if m not in MODULE_ORDER]
    if bad:
        raise SystemExit(f"Unknown module(s): {bad}")
    out_dir = ROOT / "results" / ("primary_smoke" if args.smoke else "primary")
    assert_output_path_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runners = {
        "population": lambda: run_population(S),
        "overlap": lambda: run_overlap(S),
        "mc": lambda: run_mc(S),
        "ied": lambda: run_ied(S),
        "ccep": lambda: run_ccep(S),
        "wm": lambda: run_wm(S, out_dir),
        "unseen": lambda: run_unseen(S),
    }
    failed: list[str] = []
    for m in MODULE_ORDER:
        if m not in mods:
            continue
        path = out_dir / f"primary_{m}.json"
        if path.exists():
            log(f"[skip] {path.name} exists (never overwritten)")
            continue
        log(f"[start] module {m} ({mode})")
        t0 = time.time()
        prov = provenance(mode, S)
        try:
            res = runners[m]()
        except Exception:
            import traceback

            log(f"[FAILED] module {m} after {time.time()-t0:.0f}s; continuing with the next module")
            traceback.print_exc()
            failed.append(m)
            continue
        prov["runtime_s"] = round(time.time() - t0, 1)
        write_new_json(path, {"provenance": prov, "result": res})
        log(f"[done] module {m} in {prov['runtime_s']:.0f}s -> {path}")
    log(f"[all finished] failed modules: {failed if failed else 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
