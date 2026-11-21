"""Unit tests for the `recoverability` package."""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pytest

from recoverability import assert_output_path_safe, paths
from recoverability.derivations import (
    avg_ref_basis,
    apply_avg_ref,
    canonical_channel_name,
    classify_anatomical_roi,
    build_adjacent_bipolar_pairs,
    harmonize_epoch_pair,
    detect_clean_epochs,
)
from recoverability.spectra import multitaper_fft, cross_spectra_from_tapers, extract_band_envelopes
from recoverability.nulls import (
    inner_product,
    project_NAT,
    project_NT_schur_cert,
    project_NA,
    project_NAT_loose,
    fit_smooth_delay_params,
    project_NT_smooth_delay,
    project_N1,
)
from recoverability.crossval import cv_decompose
from recoverability.stats import sign_flip_test, bootstrap_ci, holm_bonferroni


def test_avg_ref_orthonormal_and_zero_sum():
    U = avg_ref_basis(19)
    assert U.shape == (19, 18)
    np.testing.assert_allclose(U.T @ U, np.eye(18), atol=1e-14)
    np.testing.assert_allclose(U.sum(axis=0), np.zeros(18), atol=1e-14)

    # Common reference signal r(t) added equally to all channels must vanish identically
    rng = np.random.default_rng(42)
    y = rng.normal(size=(10, 100, 19))
    r = rng.normal(size=(10, 100, 1)) * 50.0
    y1, _ = apply_avg_ref(y)
    y2, _ = apply_avg_ref(y + r)
    np.testing.assert_allclose(y1, y2, atol=1e-12)


def test_roi_classification_and_bipolar_rules():
    assert classify_anatomical_roi("Hipp, Left Hippocampus rHipp") == "Hipp"
    assert classify_anatomical_roi("PhG, Parahippocampal Gyrus") == "EC"
    assert classify_anatomical_roi("Amyg, Left Amygdala") == "Amyg"
    assert classify_anatomical_roi("MTG, Left Middle Temporal Gyrus") == "LatTemp"
    assert classify_anatomical_roi("no_label_found") == "Other"
    assert canonical_channel_name("T3") == "T7"
    assert canonical_channel_name("A1") == "A1"

    chs = ["mAHL1", "mAHL2", "mAHL3", "mAHL5", "mPHL1", "mPHL2"]
    anat = {
        "mAHL1": "Hipp, Left Hippocampus",
        "mAHL2": "Hipp, Left Hippocampus",
        "mAHL3": "no_label_found",
        "mAHL5": "STG, Superior Temporal Gyrus",
        "mPHL1": "PhG, Parahippocampal Gyrus",
        "mPHL2": "PhG, Parahippocampal Gyrus",
    }
    pairs = build_adjacent_bipolar_pairs(chs, anat)
    names = {p["bipolar_name"]: p for p in pairs}
    assert "mAHL1-mAHL2" in names and names["mAHL1-mAHL2"]["roi"] == "Hipp" and names["mAHL1-mAHL2"]["pure_roi"]
    assert "mAHL3-mAHL5" not in names  # non-adjacent skipped!
    assert "mPHL1-mPHL2" in names and names["mPHL1-mPHL2"]["roi"] == "EC"  # never mislabelled Hipp!


def test_null_lattice_nesting_and_gauge_invariance():
    rng = np.random.default_rng(7)
    F, M, r = 30, 12, 3
    U = rng.normal(size=(F, M)) + 1j * rng.normal(size=(F, M))
    A = rng.normal(size=(F, M, M)) + 1j * rng.normal(size=(F, M, M))
    Syy = np.einsum("fij,fkj->fik", A, np.conj(A)) + np.eye(M)[None]
    W = np.linalg.inv(Syy)
    B = rng.normal(size=(M, r))
    om = rng.uniform(0.2, 1.0, size=F)

    c_n1 = project_N1(U, W, om)["cert"]
    c_nt = project_NT_schur_cert(U, Syy, om)
    f_ntl, _, _ = project_NAT_loose(U, W, basis=None)
    c_ntl = inner_product(U - f_ntl, U - f_ntl, W, om)
    f_nat = project_NAT(U, W, basis=B)
    c_nat = inner_product(U - f_nat, U - f_nat, W, om)
    f_natl, _, _ = project_NAT_loose(U, W, basis=B)
    c_natl = inner_product(U - f_natl, U - f_natl, W, om)
    f_na = project_NA(U, W, basis=B)
    c_na = inner_product(U - f_na, U - f_na, W, om)

    # Check Theorem 1/3 lattice monotonicity
    assert c_ntl <= c_nt + 1e-12
    assert c_nt <= c_n1 + 1e-9
    assert c_natl <= c_nat + 1e-12
    assert c_na <= c_natl + 1e-12
    assert c_nt <= c_nat + 1e-12
    assert c_ntl <= c_natl + 1e-12

    # Check Theorem 3(4) exact invertible spatial remixing invariance y -> M_mix y
    M_mix = rng.normal(size=(M, M)) + 2.0 * np.eye(M)
    Minv = np.linalg.inv(M_mix)
    U_mix = U @ M_mix.T
    W_mix = np.einsum("ia,fab,jb->fij", Minv.T, W, Minv.T)
    B_mix = M_mix @ B
    f_na_m = project_NA(U_mix, W_mix, basis=B_mix)
    c_na_m = inner_product(U_mix - f_na_m, U_mix - f_na_m, W_mix, om)
    f_natl_m, _, _ = project_NAT_loose(U_mix, W_mix, basis=B_mix)
    c_natl_m = inner_product(U_mix - f_natl_m, U_mix - f_natl_m, W_mix, om)
    np.testing.assert_allclose(c_na, c_na_m, rtol=1e-11)
    np.testing.assert_allclose(c_natl, c_natl_m, rtol=1e-11)


def test_harmonize_zero_phase_and_envelopes():
    rng = np.random.default_rng(99)
    fs_y, fs_h = 2000.0, 2000.0
    n_tr, n_s = 32, int(4 * fs_y)
    # Broadband AR(1) random source across trials (realistic stochastic LFP, zero lag)
    import scipy.signal as sg
    s = sg.lfilter([1.0], [1.0, -0.95], rng.normal(size=(n_tr, n_s)), axis=1)
    a = rng.normal(size=8) * 0.4
    y = s[:, :, None] * a[None, None, :] + rng.normal(size=(n_tr, n_s, 8))
    h = s + rng.normal(size=(n_tr, n_s))

    yf, hf = harmonize_epoch_pair(y, h, fs_y=fs_y, fs_h=fs_h, fs_target=200.0)
    assert yf.shape == (n_tr, 800, 8) and hf.shape == (n_tr, 800)
    yr, _ = apply_avg_ref(yf)
    Yt, Ht, fq = multitaper_fft(yr, hf, 200.0, nw=2.0, k_tapers=3)
    res = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0))
    assert res["total"] > 0.2
    assert abs(res["cert"]["NT"]) < 0.02

    yp, hp = extract_band_envelopes(yr, hf, 200.0, carrier_band=(4.0, 10.0))
    assert yp.shape == yr.shape and hp.shape == hf.shape

    clean = detect_clean_epochs(yf, hf)
    assert clean.sum() >= 28


def test_stats_and_safety_guard():
    res = sign_flip_test(np.array([0.05, 0.04, 0.06, 0.03, 0.05, 0.04, 0.07, 0.02]), alternative="greater")
    assert res["exact"] is True
    assert res["p_value"] == pytest.approx(1.0 / 256.0)
    lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]))
    assert 1.0 <= lo <= hi <= 4.0
    adj = holm_bonferroni({"H1": 0.005, "H2": 0.02, "H3": 0.04})
    assert adj["H1"] == pytest.approx(0.015) and adj["H2"] == pytest.approx(0.04) and adj["H3"] == pytest.approx(0.04)

    with pytest.raises(PermissionError):
        assert_output_path_safe(paths.DS004752 / "bad.txt")
    with pytest.raises(PermissionError):
        assert_output_path_safe(paths.FORWARD_ROOT / "bad.txt")
    with pytest.raises(PermissionError):
        assert_output_path_safe(Path(paths.PROJECT_ROOT.anchor) / "outside_repository" / "bad.txt")
    assert assert_output_path_safe(paths.PROJECT_ROOT / "results" / "ok.json").name == "ok.json"
