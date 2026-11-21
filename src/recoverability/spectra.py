"""Multitaper cross-spectral estimation and band-limited power-envelope extraction."""

from __future__ import annotations
import numpy as np
import scipy.signal as sg


def multitaper_fft(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    fs: float,
    nw: float = 2.5,
    k_tapers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal DPSS-tapered one-sided FFTs for epoched scalp and depth signals.

    Parameters
    ----------
    y_epochs : (L, N_t, M) float64
    h_epochs : (L, N_t) float64
    fs : sampling frequency in Hz
    nw : time-half-bandwidth product
    k_tapers : number of tapers (defaults to max(1, int(2 * nw) - 1))

    Returns
    -------
    Y_tap : (L, K, F, M) complex128
    H_tap : (L, K, F) complex128
    freqs : (F,) float64
    """
    y_epochs = np.asarray(y_epochs, dtype=np.float64)
    h_epochs = np.asarray(h_epochs, dtype=np.float64)
    if y_epochs.ndim != 3 or h_epochs.ndim != 2:
        raise ValueError(f"Expected y (L, N_t, M) and h (L, N_t), got {y_epochs.shape} and {h_epochs.shape}.")
    L, N_t, _ = y_epochs.shape
    if h_epochs.shape != (L, N_t):
        raise ValueError("Mismatched trial count or epoch length between y and h.")

    if k_tapers is None:
        k_tapers = max(1, int(round(2.0 * nw)) - 1)
    if k_tapers == 1 and nw <= 1.0:
        win = np.hanning(N_t).astype(np.float64)
        tapers = (win / np.linalg.norm(win))[None, :]
    else:
        tapers = sg.windows.dpss(N_t, nw, Kmax=k_tapers, sym=False).astype(np.float64)
        if tapers.ndim == 1:
            tapers = tapers[None, :]

    # Detrend mean per epoch before tapering
    y_0 = y_epochs - y_epochs.mean(axis=1, keepdims=True)
    h_0 = h_epochs - h_epochs.mean(axis=1, keepdims=True)

    # (L, K, N_t, M) and (L, K, N_t)
    Y_tap = np.fft.rfft(y_0[:, None, :, :] * tapers[None, :, :, None], axis=2)
    H_tap = np.fft.rfft(h_0[:, None, :] * tapers[None, :, :], axis=2)
    freqs = np.fft.rfftfreq(N_t, d=1.0 / fs)
    return Y_tap.astype(np.complex128), H_tap.astype(np.complex128), freqs


def cross_spectra_from_tapers(
    Y_tap: np.ndarray,
    H_tap: np.ndarray,
    trial_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute sample auto/cross-spectra (Syy, Syh, Shh) and effective degrees of freedom K_eff."""
    if trial_idx is not None:
        Y_sub = Y_tap[trial_idx]
        H_sub = H_tap[trial_idx]
    else:
        Y_sub = Y_tap
        H_sub = H_tap
    L_sub, K, F, M = Y_sub.shape
    k_eff = int(L_sub * K)
    if k_eff == 0:
        raise ValueError("Empty trial subset in cross_spectra_from_tapers.")

    Y_flat = Y_sub.reshape(k_eff, F, M)
    H_flat = H_sub.reshape(k_eff, F)

    Syy = np.einsum("nfi,nfj->fij", Y_flat, np.conj(Y_flat), optimize=True) / k_eff
    Syh = np.einsum("nfi,nf->fi", Y_flat, np.conj(H_flat), optimize=True) / k_eff
    Shh = np.mean(np.abs(H_flat) ** 2, axis=0)
    return Syy, Syh, Shh, k_eff


def extract_band_envelopes(
    y_epochs: np.ndarray,
    h_epochs: np.ndarray,
    fs: float,
    carrier_band: tuple[float, float] = (4.0, 8.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Extract instantaneous band-limited power time series (Section 4.7 fallback).

    Under pure volume conduction y_m(t) = a_m s(t) + xi_m(t), instantaneous band power
    |Hilbert(y_m)|^2 = a_m^2 |Hilbert(s)|^2 + cross/background terms, preserving real
    zero-lag transfer across modulation frequencies.
    """
    nyq = 0.5 * fs
    sos = sg.butter(4, [carrier_band[0] / nyq, carrier_band[1] / nyq], btype="bandpass", output="sos")
    y_bp = sg.sosfiltfilt(sos, y_epochs, axis=1)
    h_bp = sg.sosfiltfilt(sos, h_epochs, axis=1)
    y_pow = np.abs(sg.hilbert(y_bp, axis=1)) ** 2
    h_pow = np.abs(sg.hilbert(h_bp, axis=1)) ** 2
    return y_pow, h_pow
