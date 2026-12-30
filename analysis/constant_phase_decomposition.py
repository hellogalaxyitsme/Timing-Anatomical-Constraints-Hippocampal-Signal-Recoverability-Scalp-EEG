"""Zero-delay constant-phase (N_{T,0}) decomposition on the verbal working-memory cohort.

Separates strictly real (N_T), zero-delay free constant phase offset (N_{T,0}), and
affine-delay (N_{T,tau}) incompatibility with B=400 refitted within-session surrogates
and paired patient-level percentile bootstrap contrasts (200,000 draws).
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import primary_analyses as V
from recoverability.crossval import compute_debiased_metric, make_folds
from recoverability.derivations import apply_avg_ref, detect_clean_epochs, harmonize_epoch_pair
from recoverability.io_datasets import list_ds004752_sessions, load_ds004752_session
from recoverability.nulls import project_NAT, project_NT_smooth_delay
from recoverability.spectra import cross_spectra_from_tapers, multitaper_fft
from recoverability.stats import bootstrap_ci, sign_flip_test


def cv_nt_and_nt0(Y_b: np.ndarray, H_b: np.ndarray, f_band: np.ndarray, folds: list[np.ndarray]) -> dict:
    """Compute exact 4-fold total, N_T (tau=0, phi_0=0), and N_{T,0} (tau=0, free phi_0 in [0, pi))."""
    fold_Syh = [cross_spectra_from_tapers(Y_b, H_b, ix)[1] for ix in folds]
    tot_l, nt_l, nt0_l, phi0_list = [], [], [], []
    for a_i in range(4):
        for b_i in range(a_i + 1, 4):
            c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
            cd_idx = np.concatenate([folds[c_i], folds[d_i]])
            Syy_cd, Syh_cd, Shh_cd, k_eff = cross_spectra_from_tapers(Y_b, H_b, cd_idx)
            inv_sh2 = 1.0 / max(float(np.sum(Shh_cd)), 1e-30)
            W_cd, _, _, _ = compute_debiased_metric(Syy_cd, k_eff, basis=None, max_pca_rank=None)
            SA, SB = fold_Syh[a_i], fold_Syh[b_i]

            tot_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(SA), W_cd, SB)))))

            PA = project_NAT(SA, W_cd, basis=None)
            PB = project_NAT(SB, W_cd, basis=None)
            nt_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(SA - PA), W_cd, SB - PB)))))

            ReW = np.ascontiguousarray(W_cd.real)
            WU0 = np.einsum("fij,fj->fi", W_cd, Syh_cd, optimize=True)
            zr0, zi0 = np.ascontiguousarray(WU0.real), np.ascontiguousarray(WU0.imag)
            gzr0 = np.linalg.solve(ReW, zr0[:, :, None])[:, :, 0]
            gzi0 = np.linalg.solve(ReW, zi0[:, :, None])[:, :, 0]
            df_f = np.einsum("fi,fi->f", zr0, gzr0) - np.einsum("fi,fi->f", zi0, gzi0)
            two_a12 = 2.0 * np.einsum("fi,fi->f", zr0, gzi0)
            phi0_opt = 0.5 * float(np.arctan2(np.sum(inv_sh2 * two_a12), np.sum(inv_sh2 * df_f)))
            # Normalize to [0, pi)
            phi0_opt = phi0_opt % np.pi
            phi0_list.append(phi0_opt)

            PA0 = project_NT_smooth_delay(SA, W_cd, f_band, 0.0, phi0_opt, basis=None)
            PB0 = project_NT_smooth_delay(SB, W_cd, f_band, 0.0, phi0_opt, basis=None)
            nt0_l.append(float(np.sum(inv_sh2 * np.real(np.einsum("fi,fij,fj->f", np.conj(SA - PA0), W_cd, SB - PB0)))))

    return {
        "total": float(np.mean(tot_l)),
        "NT": float(np.mean(nt_l)),
        "NT0": float(np.mean(nt0_l)),
        "phi0_rad": phi0_list,
    }


def gpu_nt0_surrogates(
    Y_b: np.ndarray,
    H_b: np.ndarray,
    f_band: np.ndarray,
    folds: list[np.ndarray],
    session_blocks: list[np.ndarray] | None,
    n_perm: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Exact within-session refitted residual surrogates for N_{T,0} (tau=0, free phi_0)."""
    L, K, F, M = Y_b.shape
    rng = np.random.default_rng(seed)
    perms = np.zeros((n_perm, L), dtype=np.int64)
    if session_blocks:
        for b in range(n_perm):
            pi = np.arange(L, dtype=np.int64)
            for blk in session_blocks:
                pi[blk] = rng.permutation(blk)
            perms[b] = pi
    else:
        for b in range(n_perm):
            perms[b] = rng.permutation(L)

    Syy, Syh, Shh, k_all = cross_spectra_from_tapers(Y_b, H_b)
    shh_safe = np.maximum(Shh, 1e-30)[:, None]
    inv_sh2_all = 1.0 / max(float(np.sum(Shh)), 1e-30)
    W_all, _, _, _ = compute_debiased_metric(Syy, k_all, basis=None, max_pca_rank=None)

    # Optimal pooled phi_0 at tau = 0
    ReW_all = np.ascontiguousarray(W_all.real)
    WU_all = np.einsum("fij,fj->fi", W_all, Syh, optimize=True)
    zr, zi = np.ascontiguousarray(WU_all.real), np.ascontiguousarray(WU_all.imag)
    gzr = np.linalg.solve(ReW_all, zr[:, :, None])[:, :, 0]
    gzi = np.linalg.solve(ReW_all, zi[:, :, None])[:, :, 0]
    phi0_pool = 0.5 * float(
        np.arctan2(
            np.sum(inv_sh2_all * 2.0 * np.einsum("fi,fi->f", zr, gzi)),
            np.sum(inv_sh2_all * (np.einsum("fi,fi->f", zr, gzr) - np.einsum("fi,fi->f", zi, gzi))),
        )
    )
    fit_w = project_NT_smooth_delay(Syh, W_all, f_band, 0.0, phi0_pool, basis=None)
    shr = np.clip(
        1.0 - (M / k_all) / np.maximum(np.sum(np.abs(fit_w) ** 2, axis=1) / np.maximum(Shh, 1e-30), 1e-12),
        0.0,
        1.0,
    )
    F_hat = (fit_w / shh_safe) * shr[:, None]
    H_pred_np = H_b[:, :, :, None] * F_hat[None, None, :, :]
    Xi_np = Y_b - H_pred_np

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    H_pred = torch.as_tensor(H_pred_np, dtype=torch.complex128, device=dev)
    Xi = torch.as_tensor(Xi_np, dtype=torch.complex128, device=dev)
    Ht = torch.as_tensor(H_b, dtype=torch.complex128, device=dev)
    perms_t = torch.as_tensor(perms, dtype=torch.long, device=dev)
    eye_m = torch.eye(M, dtype=torch.complex128, device=dev)[None, None, :, :]

    cert_all = np.zeros(n_perm, dtype=np.float64)
    batch_sz = 32 if use_cuda else 16
    for st in range(0, n_perm, batch_sz):
        ed = min(n_perm, st + batch_sz)
        pb = perms_t[st:ed]
        B_cur = ed - st
        acc = torch.zeros(B_cur, dtype=torch.float64, device=dev)
        for a_i in range(4):
            for b_i in range(a_i + 1, 4):
                c_i, d_i = [i for i in range(4) if i not in (a_i, b_i)]
                cd_ix = torch.as_tensor(np.concatenate([folds[c_i], folds[d_i]]), dtype=torch.long, device=dev)
                a_ix = torch.as_tensor(folds[a_i], dtype=torch.long, device=dev)
                b_ix = torch.as_tensor(folds[b_i], dtype=torch.long, device=dev)
                k_cd = int(len(cd_ix) * K)
                sh2 = float(torch.sum(torch.mean(torch.abs(Ht[cd_ix].reshape(k_cd, F)) ** 2, dim=0)).item())
                inv_sh2 = 1.0 / max(sh2, 1e-30)

                Y_cd = (H_pred[cd_ix][None] + Xi[pb[:, cd_ix]]).reshape(B_cur, k_cd, F, M)
                Syy_cd = torch.einsum("bnfi,bnfj->bfij", Y_cd, torch.conj(Y_cd)) / k_cd
                tr_s = torch.real(torch.diagonal(Syy_cd, dim1=-2, dim2=-1).sum(-1)) / M
                Syy_reg = Syy_cd + (1e-9 * torch.clamp(tr_s, min=1e-30))[:, :, None, None] * eye_m
                wf = max(float(k_cd - M) / float(k_cd), 0.1) if k_cd > M + 1 else 0.25
                W_cd = wf * torch.linalg.inv(Syy_reg)
                ReW = W_cd.real

                def _syh(f_ix):
                    kf = int(len(f_ix) * K)
                    Yf = H_pred[f_ix][None] + Xi[pb[:, f_ix]]
                    return torch.einsum("blkfi,lkf->bfi", Yf, torch.conj(Ht[f_ix])) / kf

                SA, SB, SCD = _syh(a_ix), _syh(b_ix), _syh(cd_ix)
                WU0 = torch.einsum("bfij,bfj->bfi", W_cd, SCD)
                zr0, zi0 = WU0.real, WU0.imag
                gzr0 = torch.linalg.solve(ReW, zr0.unsqueeze(-1)).squeeze(-1)
                gzi0 = torch.linalg.solve(ReW, zi0.unsqueeze(-1)).squeeze(-1)
                df_f = (zr0 * gzr0).sum(dim=-1) - (zi0 * gzi0).sum(dim=-1)
                two_a12 = 2.0 * (zr0 * gzi0).sum(dim=-1)
                phi0_opt = 0.5 * torch.atan2(two_a12.sum(dim=1), df_f.sum(dim=1))

                rot = torch.exp((-1j * phi0_opt).to(torch.complex128))[:, None, None]
                SA_r, SB_r = SA * rot, SB * rot
                PA_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SA_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                PB_r = torch.linalg.solve(ReW, torch.real(torch.einsum("bfij,bfj->bfi", W_cd, SB_r)).unsqueeze(-1)).squeeze(-1).to(torch.complex128)
                QA = SA - PA_r / rot
                QB = SB - PB_r / rot
                cf = inv_sh2 * torch.real(torch.einsum("bfi,bfij,bfj->bf", torch.conj(QA), W_cd, QB)).sum(dim=1)
                acc += cf
        cert_all[st:ed] = (acc / 6.0).cpu().numpy()
    if use_cuda:
        torch.cuda.empty_cache()
    return cert_all


def summarize_group(pats: list[dict], draws_map: dict[str, np.ndarray], mask_s3: bool = False, seed: int = 100) -> dict:
    tots, nts, nt0s, drs = [], [], [], []
    for p in pats:
        if mask_s3:
            ix = [i for i, ok in enumerate(p["s3_mask"]) if ok]
            if not ix:
                continue
            tots.append(float(np.mean([p["pair_obs"]["total"][i] for i in ix])))
            nts.append(float(np.mean([p["pair_obs"]["NT"][i] for i in ix])))
            nt0s.append(float(np.mean([p["pair_obs"]["NT0"][i] for i in ix])))
            drs.append(np.mean(draws_map[p["subject"]][ix], axis=0))
        else:
            tots.append(float(np.mean(p["pair_obs"]["total"])))
            nts.append(float(np.mean(p["pair_obs"]["NT"])))
            nt0s.append(float(np.mean(p["pair_obs"]["NT0"])))
            drs.append(np.mean(draws_map[p["subject"]], axis=0))
    tots = np.array(tots)
    nts = np.array(nts)
    nt0s = np.array(nt0s)
    n = len(nt0s)
    lo_m, hi_m = bootstrap_ci(nt0s, np.mean, n_boot=10000, seed=seed)
    # Ratio of means bootstrap CI
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, n, size=(10000, n))
    boot_r = np.sum(nt0s[idx], axis=1) / np.sum(tots[idx], axis=1)
    r_lo, r_hi = float(np.quantile(boot_r, 0.025)), float(np.quantile(boot_r, 0.975))
    mu_null = np.array([float(np.mean(d)) for d in drs])
    var_null = np.array([float(np.var(d, ddof=1)) for d in drs])
    z_null = float((np.mean(nt0s) - np.mean(mu_null)) / (np.sqrt(np.sum(var_null)) / n))
    sf = sign_flip_test(nt0s, "greater")
    sd = float(np.std(nt0s, ddof=1))
    return {
        "n_patients": n,
        "total_mean_pct": round(100.0 * float(np.mean(tots)), 3),
        "NT_mean_pct": round(100.0 * float(np.mean(nts)), 3),
        "NT_ratio_of_means_pct": round(100.0 * float(np.sum(nts) / np.sum(tots)), 2),
        "NT0_mean_pct": round(100.0 * float(np.mean(nt0s)), 3),
        "NT0_ci95_pct": [round(100.0 * lo_m, 3), round(100.0 * hi_m, 3)],
        "NT0_ratio_of_means_pct": round(100.0 * float(np.sum(nt0s) / np.sum(tots)), 2),
        "NT0_ratio_ci95_pct": [round(100.0 * r_lo, 2), round(100.0 * r_hi, 2)],
        "NT0_n_positive": int(np.sum(nt0s > 0)),
        "NT0_cohen_dz": round(float(np.mean(nt0s) / sd), 3),
        "NT0_z_null": round(z_null, 2),
        "NT0_p_sign_flip": float(sf["p_value"]),
    }


def main():
    t_start = time.time()
    fs_t, f_lo, f_hi = 200.0, 1.0, 45.0
    sessions = list_ds004752_sessions()
    by_sub: dict[str, list[dict]] = {}
    for s in sessions:
        by_sub.setdefault(s["subject"], []).append(s)

    v4_ref = json.loads((ROOT / "results" / "derived" / "wm_sensitivity_sweeps.json").read_text())["result"]
    eval_subs = {p["subject"] for p in v4_ref["patients"] if p.get("split") == "Confirmatory"}
    disc_subs = {p["subject"] for p in v4_ref["patients"] if p.get("split") == "Discovery"}

    patients_out = []
    draws_by_sub = {}
    all_phi0 = []

    for p_idx, (sub, s_list) in enumerate(sorted(by_sub.items())):
        if sub not in eval_subs and sub not in disc_subs:
            continue
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=min(6, len(s_list))) as ex:
            loaded = list(ex.map(lambda s: load_ds004752_session(s, only_artifact_free=True), s_list))
        pair_sets = [{p["bipolar_name"]: p for p in ld["bipolar_pairs"] if p["roi"] == "Hipp"} for ld in loaded]
        shared_bp = sorted(set.intersection(*(set(ps.keys()) for ps in pair_sets))) if pair_sets else []
        if not shared_bp:
            continue
        common_canon = list(loaded[0]["eeg_canonical"])
        for ld in loaded[1:]:
            common_canon = [c for c in common_canon if c in ld["eeg_canonical"]]
        bp_sel = sorted(shared_bp, key=lambda nm: (not bool(pair_sets[0][nm]["pure_roi"]), nm))[:4]
        el = pd.read_csv(s_list[0]["ieeg_electrodes_tsv"], sep="\t")
        coords = {str(r["name"]).strip(): (float(r["x"]), float(r["y"]), float(r["z"])) for _, r in el.iterrows()}
        anatomy = [V._pair_anatomy(pair_sets[0][bp], coords) for bp in bp_sel]
        s3_mask = [bool(V._anatomy_sets(a)["S3_strict_box"]) for a in anatomy]

        n_p = len(bp_sel)
        fb_y = [[] for _ in range(4)]
        fb_h = [[[] for _ in range(4)] for _ in range(n_p)]
        for ld, ps in zip(loaded, pair_sets):
            if ld["y_epochs"].shape[0] == 0:
                continue
            c_idx = [ld["eeg_canonical"].index(c) for c in common_canon]
            y_raw = ld["y_epochs"][:, :, c_idx]
            yf = None
            h_list = []
            for j, bp in enumerate(bp_sel):
                pi = ps[bp]
                raw_bip = ld["ieeg_epochs"][:, :, pi["idx1"]] - ld["ieeg_epochs"][:, :, pi["idx2"]]
                y_in = y_raw if j == 0 else y_raw[:, :, :2]
                yf_j, hb_j = harmonize_epoch_pair(y_in, raw_bip, ld["fs_eeg"], ld["fs_ieeg"], fs_target=fs_t, fmin=f_lo, fmax=f_hi)
                if j == 0:
                    yf = yf_j
                h_list.append(hb_j)
            common = np.logical_and.reduce([detect_clean_epochs(yf, hb_j) for hb_j in h_list])
            if common.sum() < 12:
                continue
            yc = yf[common] / (V.rms(yf[common]) + 1e-12)
            hb_c = [h[common] / (V.rms(h[common]) + 1e-12) for h in h_list]
            n_s = yc.shape[0]
            guard = 1 if n_s >= 20 else 0
            b_sz = (n_s - 3 * guard) // 4
            if b_sz < 2:
                continue
            for kf in range(4):
                st = kf * (b_sz + guard)
                fb_y[kf].append(yc[st:st + b_sz])
                for j in range(n_p):
                    fb_h[j][kf].append(hb_c[j][st:st + b_sz])

        ses_blocks, cur = [], 0
        for kf in range(4):
            for arr_s in fb_y[kf]:
                ses_blocks.append(np.arange(cur, cur + arr_s.shape[0], dtype=np.int64))
                cur += arr_s.shape[0]
        y_cat = np.concatenate([np.concatenate(b, axis=0) for b in fb_y], axis=0)
        h_cats = [np.concatenate([np.concatenate(b, axis=0) for b in fb_h[j]], axis=0) for j in range(n_p)]
        L = y_cat.shape[0]
        folds = make_folds(L, 4)
        seed_p = 20261118 + p_idx * 10
        yr, _ = apply_avg_ref(y_cat)
        Yt, _, fq = multitaper_fft(yr, h_cats[0], fs_t, nw=2.5, k_tapers=4)
        bm = (fq >= 2.0) & (fq <= 45.0)
        Yb, fb = Yt[:, :, bm, :], fq[bm]

        pair_obs = {"total": [], "NT": [], "NT0": [], "phi0_deg": []}
        pair_draws = []
        for j in range(n_p):
            _, Ht, _ = multitaper_fft(yr[:, :, :1], h_cats[j], fs_t, nw=2.5, k_tapers=4)
            Hb = Ht[:, :, bm]
            obs = cv_nt_and_nt0(Yb, Hb, fb, folds)
            pair_obs["total"].append(obs["total"])
            pair_obs["NT"].append(obs["NT"])
            pair_obs["NT0"].append(obs["NT0"])
            pair_obs["phi0_deg"].append([round(float(np.rad2deg(ph)), 2) for ph in obs["phi0_rad"]])
            all_phi0.extend(obs["phi0_rad"])
            dr = gpu_nt0_surrogates(Yb, Hb, fb, folds, ses_blocks, n_perm=400, seed=seed_p)
            pair_draws.append(dr)

        draws_by_sub[sub] = np.stack(pair_draws, axis=0)
        patients_out.append({
            "subject": sub,
            "split": "evaluation" if sub in eval_subs else "discovery",
            "L": L,
            "pairs": bp_sel,
            "s3_mask": s3_mask,
            "pair_obs": pair_obs,
            "total_mean": float(np.mean(pair_obs["total"])),
            "NT_mean": float(np.mean(pair_obs["NT"])),
            "NT0_mean": float(np.mean(pair_obs["NT0"])),
        })
        print(
            f"  [NT0] {sub} ({time.time()-t0:.1f}s): tot={100*np.mean(pair_obs['total']):.2f}%, "
            f"NT={100*np.mean(pair_obs['NT']):.2f}%, NT0={100*np.mean(pair_obs['NT0']):.2f}%",
            flush=True,
        )

    eval_pats = [p for p in patients_out if p["split"] == "evaluation"]
    summary = {
        "pooled_all_label": summarize_group(patients_out, draws_by_sub, mask_s3=False, seed=101),
        "evaluation_label": summarize_group(eval_pats, draws_by_sub, mask_s3=False, seed=102),
        "pooled_S3_coord": summarize_group(patients_out, draws_by_sub, mask_s3=True, seed=103),
        "evaluation_S3_coord": summarize_group(eval_pats, draws_by_sub, mask_s3=True, seed=104),
        "phi0_abs_deg_from_0_or_180_median": round(float(np.median(np.minimum(np.rad2deg(all_phi0), 180.0 - np.rad2deg(all_phi0)))), 2),
        "phi0_abs_deg_iqr": [
            round(float(np.quantile(np.minimum(np.rad2deg(all_phi0), 180.0 - np.rad2deg(all_phi0)), 0.25)), 2),
            round(float(np.quantile(np.minimum(np.rad2deg(all_phi0), 180.0 - np.rad2deg(all_phi0)), 0.75)), 2),
        ],
    }

    out_dir = ROOT / "results" / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"elapsed_s": round(time.time() - t_start, 1), "summary": summary, "patients": patients_out}
    out_path = out_dir / "wm_constant_phase_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== CONSTANT-PHASE SUMMARY ({out['elapsed_s']}s) ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
