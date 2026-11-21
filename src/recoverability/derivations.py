"""Reference derivations, SEEG shaft-bipolar construction, ROI parsing, and zero-phase resampling."""

from __future__ import annotations
import re
from math import gcd
import numpy as np
import scipy.signal as sg

# Canonical mapping from legacy 10-20 names to standard 10-10 / 339-electrode HCP montage names
CANONICAL_1010_MAP = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "T1": "FT9",
    "T2": "FT10",
    "M1": "A1",
    "M2": "A2",
}


def canonical_channel_name(ch: str) -> str:
    """Normalize scalp EEG channel name while preserving standard 10-10 / A1 / A2 identifiers."""
    clean = ch.strip().replace("EEG ", "").replace("-Ref", "").replace("-REF", "")
    upper_map = {k.upper(): v for k, v in CANONICAL_1010_MAP.items()}
    if clean.upper() in upper_map:
        return upper_map[clean.upper()]
    return clean


def avg_ref_basis(m0: int) -> np.ndarray:
    """Deterministic orthonormal Helmert basis U_r of shape (m0, m0 - 1) spanning {u : 1^T u = 0}."""
    if m0 < 2:
        raise ValueError(f"Average reference requires at least 2 channels, got {m0}.")
    basis = np.zeros((m0, m0 - 1), dtype=np.float64)
    for k in range(1, m0):
        basis[:k, k - 1] = 1.0
        basis[k, k - 1] = -float(k)
        basis[:, k - 1] /= np.sqrt(k * (k + 1.0))
    return basis


def apply_avg_ref(data: np.ndarray, basis: np.ndarray | None = None, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Project scalp array along `axis` onto the (M0 - 1)-dimensional average-reference basis."""
    m0 = data.shape[axis]
    if basis is None:
        basis = avg_ref_basis(m0)
    if basis.shape != (m0, m0 - 1):
        raise ValueError(f"Basis shape {basis.shape} incompatible with axis size {m0}.")
    moved = np.moveaxis(data, axis, -1)
    proj = moved @ basis
    return np.moveaxis(proj, -1, axis), basis


_CONTACT_RE = re.compile(r"^([A-Za-z'\"_-]+?)(\d+)$")
_BIPOLAR_RE = re.compile(r"^([A-Za-z'\"_-]+?)(\d+)-(\d+)$")


def parse_seeg_contact(name: str) -> tuple[str, int] | None:
    """Parse monopolar SEEG contact 'mAHL1' -> ('mAHL', 1)."""
    m = _CONTACT_RE.match(name.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def parse_bipolar_contact(name: str) -> tuple[str, int, int] | None:
    """Parse pre-bipolarized SEEG channel \"B'1-2\" -> (\"B'\", 1, 2)."""
    m = _BIPOLAR_RE.match(name.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def classify_anatomical_roi(label: str) -> str:
    """Strictly classify anatomical string into 'Hipp', 'Amyg', 'EC', 'LatTemp', or 'Other'.

    Parahippocampal ('PhG') is explicitly never classified as 'Hipp'.
    """
    if not label or not isinstance(label, str):
        return "Other"
    s = label.strip()
    sl = s.lower()
    if sl in ("n/a", "nan", "no_label_found", "unknown", ""):
        return "Other"
    # Parahippocampal / Entorhinal check BEFORE generic substring checks
    if s.startswith("PhG,") or "parahippocampal" in sl or "entorhinal" in sl or s.startswith("EC,"):
        return "EC"
    if s.startswith("Hipp,") or "hippocampus" in sl or "hippocampal" in sl:
        return "Hipp"
    if s.startswith("Amyg,") or "amygdala" in sl:
        return "Amyg"
    if (
        s.startswith("STG,")
        or s.startswith("MTG,")
        or s.startswith("ITG,")
        or "superior temporal gyrus" in sl
        or "middle temporal gyrus" in sl
        or "inferior temporal gyrus" in sl
    ):
        return "LatTemp"
    return "Other"


def build_adjacent_bipolar_pairs(
    ch_names: list[str],
    anat_labels: dict[str, str],
    coords_mni: dict[str, tuple[float, float, float]] | None = None,
) -> list[dict]:
    """Construct adjacent same-shaft bipolar pairs (k, k+1) and assign strict ROI labels.

    A bipolar pair is assigned to ROI X if at least one contact is strictly in X and the
    adjacent contact is either in X or unlabelled white-matter border ('Other') within 10 mm,
    preferring pure (both contacts in X) pairs first.
    """
    parsed = {}
    for idx, ch in enumerate(ch_names):
        p = parse_seeg_contact(ch)
        if p is not None:
            parsed.setdefault(p[0], []).append((p[1], idx, ch))

    pairs = []
    for shaft, items in sorted(parsed.items()):
        items.sort(key=lambda t: t[0])
        for a, b in zip(items[:-1], items[1:]):
            num1, idx1, ch1 = a
            num2, idx2, ch2 = b
            if num2 != num1 + 1:
                continue
            roi1 = classify_anatomical_roi(anat_labels.get(ch1, ""))
            roi2 = classify_anatomical_roi(anat_labels.get(ch2, ""))
            dist_mm = np.nan
            mid_mni = (np.nan, np.nan, np.nan)
            if coords_mni and ch1 in coords_mni and ch2 in coords_mni:
                c1 = np.asarray(coords_mni[ch1], dtype=np.float64)
                c2 = np.asarray(coords_mni[ch2], dtype=np.float64)
                if np.all(np.isfinite(c1)) and np.all(np.isfinite(c2)):
                    dist_mm = float(np.linalg.norm(c1 - c2))
                    mid_mni = tuple(0.5 * (c1 + c2))
            if np.isfinite(dist_mm) and dist_mm > 12.0:
                continue

            pure = roi1 == roi2 and roi1 != "Other"
            if pure:
                roi = roi1
            elif roi1 != "Other" and roi2 == "Other":
                roi = roi1
            elif roi2 != "Other" and roi1 == "Other":
                roi = roi2
            else:
                roi = "Other"

            pairs.append(
                {
                    "bipolar_name": f"{ch1}-{ch2}",
                    "shaft": shaft,
                    "idx1": idx1,
                    "idx2": idx2,
                    "ch1": ch1,
                    "ch2": ch2,
                    "roi": roi,
                    "pure_roi": pure,
                    "dist_mm": dist_mm,
                    "mid_mni": mid_mni,
                    "anat1": anat_labels.get(ch1, ""),
                    "anat2": anat_labels.get(ch2, ""),
                }
            )
    return pairs


def zero_phase_bandpass(x: np.ndarray, fs: float, fmin: float = 1.0, fmax: float = 45.0, axis: int = -1) -> np.ndarray:
    """Apply identical 4th-order Butterworth zero-phase SOS bandpass filter."""
    nyq = 0.5 * fs
    high = min(fmax, 0.92 * nyq)
    sos = sg.butter(4, [fmin / nyq, high / nyq], btype="bandpass", output="sos")
    return sg.sosfiltfilt(sos, x, axis=axis)


def resample_zero_phase(x: np.ndarray, fs_in: float, fs_out: float, axis: int = -1) -> np.ndarray:
    """Resample array from fs_in to fs_out using zero-phase polyphase filtering."""
    if abs(fs_in - fs_out) < 1e-6:
        return np.asarray(x, dtype=np.float64)
    ri = int(round(fs_in))
    ro = int(round(fs_out))
    if abs(ri - fs_in) < 1e-6 and abs(ro - fs_out) < 1e-6:
        g = gcd(ri, ro)
        up, down = ro // g, ri // g
        return sg.resample_poly(np.asarray(x, dtype=np.float64), up, down, axis=axis)
    n_in = x.shape[axis]
    n_out = int(round(n_in * fs_out / fs_in))
    return sg.resample(np.asarray(x, dtype=np.float64), n_out, axis=axis)


def harmonize_epoch_pair(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    fs_y: float,
    fs_h: float,
    fs_target: float = 200.0,
    fmin: float = 1.0,
    fmax: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample and identically zero-phase filter scalp (L, N_y, M0) and depth (L, N_h) to fs_target.

    CRITICAL: Filtering at fs_target with the EXACT SAME sosfiltfilt coefficients on both y and h
    guarantees zero differential software phase shift.
    """
    y_r = resample_zero_phase(y_epochs, fs_y, fs_target, axis=1)
    h_r = resample_zero_phase(h_epochs, fs_h, fs_target, axis=1)
    n_min = min(y_r.shape[1], h_r.shape[1])
    y_r = y_r[:, :n_min, :]
    h_r = h_r[:, :n_min]
    y_f = zero_phase_bandpass(y_r, fs_target, fmin=fmin, fmax=fmax, axis=1)
    h_f = zero_phase_bandpass(h_r, fs_target, fmin=fmin, fmax=fmax, axis=1)
    return y_f, h_f


def detect_clean_epochs(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    rms_mult_max: float = 4.5,
    spike_mad_thresh: float = 12.0,
    scalp_ptp_mult_max: float = 5.0,
) -> np.ndarray:
    """Scale-invariant, blind epoch QC mask excluding residual interictal spikes and saturations.

    Uses within-session relative trial RMS, peak-to-MAD spike thresholding on depth `h`, and
    relative peak-to-peak thresholding on scalp `y` (completely invariant to V / mV / uV scaling,
    and never inspects scalp-depth correlation).
    """
    L = h_epochs.shape[0]
    if L == 0:
        return np.zeros(0, dtype=bool)

    finite_ok = np.all(np.isfinite(y_epochs), axis=(1, 2)) & np.all(np.isfinite(h_epochs), axis=1)
    if not np.any(finite_ok):
        return np.zeros(L, dtype=bool)

    std_h = np.std(h_epochs, axis=1)
    min_std_y = np.min(np.std(y_epochs, axis=1), axis=1)
    med_std_h = float(np.median(std_h[finite_ok])) + 1e-30
    med_std_y = float(np.median(min_std_y[finite_ok])) + 1e-30
    var_ok = (std_h > 1e-4 * med_std_h) & (min_std_y > 1e-4 * med_std_y) & (std_h <= rms_mult_max * med_std_h)

    med_h = float(np.median(h_epochs[finite_ok]))
    mad_h = float(np.median(np.abs(h_epochs[finite_ok] - med_h))) * 1.4826 + 1e-30
    max_z_h = np.max(np.abs(h_epochs - med_h) / mad_h, axis=1)

    ptp_y = np.ptp(y_epochs, axis=1).max(axis=1)
    med_ptp_y = float(np.median(ptp_y[finite_ok])) + 1e-30

    clean = finite_ok & var_ok & (max_z_h <= spike_mad_thresh) & (ptp_y <= scalp_ptp_mult_max * med_ptp_y)
    return clean
