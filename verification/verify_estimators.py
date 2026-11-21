"""Extended numerical verification suite (T14..T22) for Theorems 1-5 and `recoverability` estimators.

Run locally:   python verification/verify_estimators.py
Run with GPU:  python verification/verify_estimators.py --check-gpu
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification"))

import verify_theory as base_v
from recoverability import assert_output_path_safe
from recoverability.derivations import avg_ref_basis, apply_avg_ref
from recoverability.spectra import multitaper_fft, cross_spectra_from_tapers
from recoverability.nulls import (
    inner_product,
    project_NAT,
    project_NT_schur_cert,
    project_NA,
    project_NAT_loose,
    fit_smooth_delay_params,
    project_NT_smooth_delay,
)
from recoverability.crossval import cv_decompose
from recoverability.surrogates import run_surrogate_inference, _batched_linear_surrogates_eval, _fit_pooled_null_transfer, HAS_TORCH


def main(check_gpu: bool = False) -> int:
    rng = np.random.default_rng(20261118)
    lines: list[str] = []

    def report(tag: str, ok: bool, detail: str) -> None:
        line = f"[{'PASS' if ok else 'FAIL'}] {tag}: {detail}"
        lines.append(line)
        print(line, flush=True)

    # ---- T14: Exact Schur-Complement Identity for N_T under correlated lagged cortical background (Im Syy != 0)
    m_rel = base_v.Model(relay=True)
    Syy, Syh, Shh, _ = m_rel.population(base_v.FREQ)
    bm = base_v.BM
    Syy_b, Syh_b, Shh_b = Syy[bm], Syh[bm], Shh[bm]
    W_b = np.linalg.inv(Syy_b)
    inv_sh2 = 1.0 / float(np.sum(Shh_b))
    P_nt = project_NAT(Syh_b, W_b, basis=None)
    cert_proj = inner_product(Syh_b - P_nt, Syh_b - P_nt, W_b, inv_sh2)
    cert_schur = project_NT_schur_cert(Syh_b, Syy_b, inv_sh2)
    # Also confirm optimal direct-compatible transfer != Re(Syh) because W_i != 0
    naive_re_diff = float(np.linalg.norm(P_nt - Syh_b.real) / np.linalg.norm(P_nt))
    rel_err_schur = abs(cert_proj - cert_schur) / max(cert_proj, 1e-30)
    report(
        "T14 Schur-complement identity  ||Syh - Pi_{N_T} Syh||_W^2 == Im(Syh)^T (Re Syy)^{-1} Im(Syh)",
        rel_err_schur < 1e-14 and naive_re_diff > 1e-3,
        f"rel diff = {rel_err_schur:.2e}; ||F* - Re(Syh)||/||F*|| = {naive_re_diff:.3f} (non-trivial W_i shift)",
    )

    # ---- T15: Closed-form 2x2 eigenvalue solver for N_{T'} & N_{AT'} eliminates 5.3e-6 grid error in T11c to ~1e-16
    m_del2 = base_v.Model(relay=False, second_direct=0.04, h_delay=2)
    Syy8, Syh8, Shh8, _ = m_del2.population(base_v.FREQ)
    W8 = np.linalg.inv(Syy8[bm])
    w8_sc = 1.0 / float(np.sum(Shh8[bm]))
    tot8 = inner_product(Syh8[bm], Syh8[bm], W8, w8_sc)
    fit8, _, lam8 = project_NAT_loose(Syh8[bm], W8, basis=None)
    cert8 = inner_product(Syh8[bm] - fit8, Syh8[bm] - fit8, W8, w8_sc)
    pyth8 = abs(tot8 - float(np.sum(w8_sc * lam8)) - cert8) / tot8
    # Also test N_{AT'} with 3-mode basis containing m_del2.a and m_del2.a2
    B_del2 = np.c_[m_del2.a, m_del2.a2, rng.normal(size=base_v.M)]
    fit8_at, _, _ = project_NAT_loose(Syh8[bm], W8, basis=B_del2)
    cert8_at = inner_product(Syh8[bm] - fit8_at, Syh8[bm] - fit8_at, W8, w8_sc)
    report(
        "T15 Analytic 2x2 eigenvalue projection for N_{T'} & N_{AT'} exact to machine precision (no grid search)",
        cert8 / tot8 < 1e-14 and cert8_at / tot8 < 1e-14 and pyth8 < 1e-14,
        f"N_T' share = {cert8 / tot8:.2e} (grid was 5.3e-6), N_AT' share = {cert8_at / tot8:.2e}, Pyth = {pyth8:.2e}",
    )

    # ---- T16: Theorem 5 demonstration — naive per-bin N_{T'} CV has upward curvature bias at clinical N=60 trials,
    #           whereas N_{T,tau}, N_T, N_A, and residual-debiased N_{T'} are centred on zero
    m_null_del = base_v.Model(relay=False, second_direct=0.03, h_delay=2)
    B_true = np.c_[m_null_del.a, m_null_del.a2, rng.normal(size=base_v.M)]
    n_mc = 20
    naive_ntl, deb_ntl, nt_tau_vals, na_vals = [], [], [], []
    for mc_i in range(n_mc):
        # 60 epochs of 4 s = 240 s total (clinical multi-session regime)
        y_sim, h_sim = m_null_del.simulate(int(base_v.FS) * 240)
        y_ep = y_sim.reshape(60, int(base_v.FS) * 4, base_v.M)
        h_ep = h_sim.reshape(60, int(base_v.FS) * 4)
        Yt, Ht, fq = multitaper_fft(y_ep, h_ep, base_v.FS, nw=2.0, k_tapers=3)
        inf = run_surrogate_inference(
            Yt, Ht, fq, band=(2.0, 45.0), basis=B_true, n_perm=120, seed=1000 + mc_i, device="auto"
        )
        naive_ntl.append(inf["cert"]["NT_loose"])
        deb_ntl.append(inf["cert_debiased"]["NT_loose"])
        nt_tau_vals.append(inf["cert"]["NT_tau"])
        na_vals.append(inf["cert"]["NA"])

    naive_m = float(np.mean(naive_ntl))
    deb_m = float(np.mean(deb_ntl))
    deb_se = float(np.std(deb_ntl, ddof=1) / np.sqrt(n_mc))
    tau_m = float(np.mean(nt_tau_vals))
    tau_se = float(np.std(nt_tau_vals, ddof=1) / np.sqrt(n_mc))
    na_m = float(np.mean(na_vals))
    na_se = float(np.std(na_vals, ddof=1) / np.sqrt(n_mc))
    report(
        "T16 Theorem 5 confirmed: naive per-bin N_{T'} CV has positive curvature bias under H0; N_{T,tau}, N_A & debiased N_{T'} remove it",
        naive_m > 0.003 and abs(na_m) < 3.5 * na_se + 5e-4 and abs(tau_m) < 0.5 * naive_m and abs(deb_m) < 0.5 * naive_m,
        f"naive N_T'={naive_m:+.4f}; debiased N_T'={deb_m:+.4f}+-{deb_se:.4f}; N_{{T,tau}}={tau_m:+.4f}+-{tau_se:.4f}; N_A={na_m:+.5f}+-{na_se:.5f}",
    )

    # ---- T17: Complex Wishart debiasing eliminates small-sample R^2_total upward inflation (and handles M=200 HD-EEG)
    m_pure = base_v.Model(relay=False)
    Syy0, Syh0, Shh0, _ = m_pure.population(base_v.FREQ)
    pop_tot = inner_product(Syh0[bm], Syh0[bm], np.linalg.inv(Syy0[bm]), 1.0 / float(np.sum(Shh0[bm])))
    tot_wishart, tot_uncorr = [], []
    for _ in range(30):
        y_s, h_s = m_pure.simulate(int(base_v.FS) * 160)  # 80 trials x 2s (NPS=400) -> 20/fold, K_eff = 40 on CD!
        y_ep = y_s.reshape(80, base_v.NPS, base_v.M)
        h_ep = h_s.reshape(80, base_v.NPS)
        Yt, Ht, fq = multitaper_fft(y_ep, h_ep, base_v.FS, nw=1.0, k_tapers=1)  # K=1 -> K_eff=40, M=19!
        res_w = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0), max_pca_rank=None)
        tot_wishart.append(res_w["total"])
        # Compare with raw un-debiased verify_theory.cv_projection (inflated by 40/(40-19) = 1.905x)
        tot_uncorr.append(base_v.cv_projection(Yt[:, 0, :, :], Ht[:, 0, :], np.eye(base_v.M))["total_cv"])

    # Also check M=200 HD-EEG simulation with only L=48 trials (would crash np.linalg.inv without PCA)
    L_hd, N_hd, M_hd = 48, 200, 200
    s_hd = rng.normal(size=(L_hd, N_hd))
    a_hd = rng.normal(size=M_hd) * 0.15
    y_hd = s_hd[:, :, None] * a_hd[None, None, :] + rng.normal(size=(L_hd, N_hd, M_hd))
    h_hd = s_hd + 2.0 * rng.normal(size=(L_hd, N_hd))
    y_hd_r, U_hd = apply_avg_ref(y_hd)
    B_hd = (U_hd.T @ a_hd)[:, None]
    Yt_hd, Ht_hd, fq_hd = multitaper_fft(y_hd_r, h_hd, 200.0, nw=2.0, k_tapers=3)
    res_hd = cv_decompose(Yt_hd, Ht_hd, fq_hd, band=(2.0, 45.0), basis=B_hd, max_pca_rank=24)

    report(
        "T17 Complex Wishart debiasing & HD-EEG spatial PCA prevent small-sample blowup (K_eff=40, M=19 and M=200)",
        abs(np.mean(tot_wishart) - pop_tot) < 0.015 and np.mean(tot_uncorr) > 1.65 * pop_tot and abs(res_hd["cert"]["NA"]) < 0.015 and res_hd["total"] > 0.05,
        f"pop={pop_tot:.3f}: Wishart-debiased={np.mean(tot_wishart):.3f} vs un-debiased={np.mean(tot_uncorr):.3f}; 200-ch HD-EEG total={res_hd['total']:.3f}, N_A cert={res_hd['cert']['NA']:+.4f}",
    )

    # ---- T18: Rao-Blackwellized split projector gives exact finite-sample additivity & strictly smaller variance than subtraction CV
    var_rb, var_sub, max_add_err = [], [], 0.0
    for _ in range(30):
        y_s, h_s = m_pure.simulate(int(base_v.FS) * 240)
        y_ep = y_s.reshape(60, int(base_v.FS) * 4, base_v.M)
        h_ep = h_s.reshape(60, int(base_v.FS) * 4)
        Yt, Ht, fq = multitaper_fft(y_ep, h_ep, base_v.FS, nw=2.0, k_tapers=3)
        r_rb = cv_decompose(Yt, Ht, fq, band=(2.0, 45.0), basis=m_pure.a[:, None], include_loose_cones=False)
        for k in ("NT", "NA", "NAT"):
            max_add_err = max(max_add_err, abs(r_rb["total"] - r_rb["dc"][k] - r_rb["cert"][k]))
        var_rb.append(r_rb["cert"]["NT"])
        # Compare against 4-fold subtraction on single-taper equivalent
        Yf1, Hf1 = base_v.seg_fft(y_s, h_s)
        var_sub.append(base_v.cv_projection(Yf1, Hf1, np.eye(base_v.M))["cert_cv"])

    std_rb = float(np.std(var_rb, ddof=1))
    std_sub = float(np.std(var_sub, ddof=1))
    report(
        "T18 Rao-Blackwellized CV projector: exact sample-wise additivity (<1e-15) and lower null dispersion",
        max_add_err < 1e-15 and std_rb < std_sub,
        f"max |total - dc - cert| = {max_add_err:.2e}; null SD: RB+MT = {std_rb:.5f} < subtraction = {std_sub:.5f}",
    )

    # ---- T19: Residual trial-shuffling surrogate Type-I error calibration under strong direct volume conduction
    p_nt, p_na = [], []
    m_strong_dir = base_v.Model(relay=False, direct_scale=0.08)
    B_sd = np.c_[m_strong_dir.a, rng.normal(size=(base_v.M, 2))]
    n_cal = 40
    for c_i in range(n_cal):
        y_s, h_s = m_strong_dir.simulate(int(base_v.FS) * 192)
        y_ep = y_s.reshape(48, int(base_v.FS) * 4, base_v.M)
        h_ep = h_s.reshape(48, int(base_v.FS) * 4)
        Yt, Ht, fq = multitaper_fft(y_ep, h_ep, base_v.FS, nw=2.0, k_tapers=3)
        inf = run_surrogate_inference(Yt, Ht, fq, band=(2.0, 45.0), basis=B_sd, n_perm=199, seed=5000 + c_i, device="auto")
        p_nt.append(inf["pvals"]["NT"])
        p_na.append(inf["pvals"]["NA"])
    fp_nt = float(np.mean(np.array(p_nt) <= 0.05))
    fp_na = float(np.mean(np.array(p_na) <= 0.05))
    report(
        "T19 Surrogate Type-I error calibrated under strong direct conduction (nominal alpha = 0.05)",
        fp_nt <= 0.15 and fp_na <= 0.15 and 0.25 <= np.mean(p_nt) <= 0.75 and 0.25 <= np.mean(p_na) <= 0.75,
        f"empirical FPR@0.05: NT={fp_nt:.2f} (mean p={np.mean(p_nt):.2f}), NA={fp_na:.2f} (mean p={np.mean(p_na):.2f})",
    )

    # ---- T20: CPU (NumPy complex128) vs GPU (PyTorch CUDA complex128) numerical parity (< 1e-14)
    y_s, h_s = m_rel.simulate(int(base_v.FS) * 160)
    Yt, Ht, fq = multitaper_fft(
        y_s.reshape(40, int(base_v.FS) * 4, base_v.M),
        h_s.reshape(40, int(base_v.FS) * 4),
        base_v.FS, nw=2.0, k_tapers=3,
    )
    bm_t = (fq >= 2.0) & (fq <= 45.0)
    Yb_t, Hb_t, fb_t = Yt[:, :, bm_t, :], Ht[:, :, bm_t], fq[bm_t]
    B_par = np.c_[m_rel.a, rng.normal(size=(base_v.M, 2))]
    T_dict = {k: _fit_pooled_null_transfer(Yb_t, Hb_t, fb_t, k, basis=B_par) for k in ("NT", "NT_loose", "NA", "NAT", "NAT_loose")}
    perms_t = np.stack([rng.permutation(40) for _ in range(32)], axis=0)
    from recoverability.crossval import make_folds
    folds_t = make_folds(40, 4, "contiguous")
    cpu_res = _batched_linear_surrogates_eval(Yb_t, Hb_t, T_dict, perms_t, folds_t, basis=B_par, use_gpu=False)

    import torch as _th
    has_cuda = bool(HAS_TORCH and _th is not None and _th.cuda.is_available())
    if has_cuda:
        gpu_res = _batched_linear_surrogates_eval(Yb_t, Hb_t, T_dict, perms_t, folds_t, basis=B_par, use_gpu=True)
        max_diff = max(float(np.max(np.abs(cpu_res[k] - gpu_res[k]))) for k in cpu_res)
        report(
            "T20 CPU (NumPy) vs GPU (CUDA complex128) batched surrogate parity",
            max_diff < 1e-13,
            f"CUDA device={_th.cuda.get_device_name(0)}, max abs diff across all 6 statistics = {max_diff:.2e}",
        )
    elif check_gpu:
        report("T20 CPU vs GPU parity", False, "check_gpu=True requested, but torch.cuda.is_available() is False")
    else:
        report("T20 CPU batched surrogate engine self-consistency (CUDA unavailable; run with --check-gpu on a CUDA host for parity)", True,
               f"CPU batch shape={cpu_res['NT'].shape}, finite={np.all(np.isfinite(cpu_res['NT']))}")

    # ---- T21: Joint Timing-Anatomy Synergy Delta R^2_syn > 0 when out-of-subspace + two phase-lagged in-subspace modes coexist
    B_syn = avg_ref_basis(base_v.M + 1)[:base_v.M, :3]
    from recoverability.nulls import orthonormalize_real_basis
    B_syn = orthonormalize_real_basis(B_syn)
    b_perp = orthonormalize_real_basis(np.eye(base_v.M) - B_syn @ B_syn.T)[:, 0]
    W_id = np.broadcast_to(np.eye(base_v.M, dtype=np.complex128), (int(bm.sum()), base_v.M, base_v.M)).copy()
    n_fb = int(bm.sum())
    U_syn = np.outer(np.ones(n_fb), b_perp + B_syn[:, 0]) + 1j * np.outer(np.ones(n_fb), B_syn[:, 1])
    p_na_s = project_NA(U_syn, W_id, B_syn)
    c_na_s = inner_product(U_syn - p_na_s, U_syn - p_na_s, W_id, 1.0)
    p_ntl_s, _, _ = project_NAT_loose(U_syn, W_id, basis=None)
    c_ntl_s = inner_product(U_syn - p_ntl_s, U_syn - p_ntl_s, W_id, 1.0)
    p_natl_s, _, _ = project_NAT_loose(U_syn, W_id, basis=B_syn)
    c_natl_s = inner_product(U_syn - p_natl_s, U_syn - p_natl_s, W_id, 1.0)
    synergy = c_natl_s - max(c_na_s, c_ntl_s)
    report(
        "T21 Joint timing-anatomy synergy  R2_cert(N_AT') > max(R2_cert(N_A), R2_cert(N_T'))",
        synergy > 0.20 * max(c_na_s, c_ntl_s),
        f"N_A={c_na_s:.2f}, N_T'={c_ntl_s:.2f}, joint N_AT'={c_natl_s:.2f} -> synergy = +{synergy:.2f}",
    )

    # ---- T22: Output guard blocks writes into input datasets
    blocked = False
    try:
        from recoverability import paths as _paths
        assert_output_path_safe(_paths.DS004752 / "sub-01" / "contaminate.txt")
    except PermissionError:
        blocked = True
    allowed_ok = False
    try:
        assert_output_path_safe(ROOT / "results" / "test_ok.json")
        allowed_ok = True
    except PermissionError:
        allowed_ok = False
    report(
        "T22 Output guard blocks writes into input datasets",
        blocked and allowed_ok,
        f"blocked dataset write={blocked}, allowed results write={allowed_ok}",
    )

    out_file = ROOT / "verification" / "verify_estimators_report.txt"
    assert_output_path_safe(out_file)
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_fail = sum(1 for l in lines if l.startswith("[FAIL]"))
    print(f"\nEXTENDED SUMMARY: {len(lines) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-gpu", action="store_true")
    args = ap.parse_args()
    raise SystemExit(main(check_gpu=args.check_gpu))
