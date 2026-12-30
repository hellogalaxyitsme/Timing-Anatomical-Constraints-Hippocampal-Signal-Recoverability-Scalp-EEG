# Timing and Anatomical Constraints on Scalp-Recoverable Hippocampal Signals

Code for a precision-weighted cross-spectral decomposition of the intracranial (hippocampal) signal variance that is
linearly recoverable from scalp EEG. Recoverable variance is split into components that are compatible or
incompatible with explicit signal-generation constraints:

| Constraint set | Model |
|---|---|
| `N_T` | instantaneous (zero-lag) conduction; strict-timing incompatibility equals a target-spectrum-weighted Multivariate Interaction Measure |
| `N_{T,0}` | zero-delay constant phase offset (free `phi_0` in `[0, pi)`) |
| `N_{T,tau}` | affine recording-chain phase (delay up to 50 ms plus constant phase) |
| `N_{T'}` | arbitrary per-frequency scalar phase |
| `N_A` | hippocampal forward subspace `span(B_r)` from 50 HCP-YA/HippUnfold BEM leadfields |
| `N_{A,eta}` | tolerant anatomical cone, tested with the signed statistic `Delta_{A,eta}` and boundary surrogates |

Estimation uses four-fold cross-fitting with a debiased precision metric, so the split is additive on every sample,
and inference uses residual-permutation surrogates with all nuisance parameters refitted, combined across patients by a
product-null Monte Carlo test.

## Repository structure

```
src/recoverability/      core package
    spectra.py           multitaper cross-spectra and band envelopes
    derivations.py       average reference, bipolar derivations, resampling, epoch cleaning
    nulls.py             projectors onto the constraint sets (Schur, subspace, closed-form 2x2 phase cone)
    crossval.py          four-fold cross-fitted estimators with Wishart-debiased precision weighting
    surrogates.py        residual-permutation surrogates (NumPy; batched PyTorch/CUDA when available)
    forward_subspace.py  montage-matched hippocampal forward subspaces
    io_datasets.py       read-only loaders for the public datasets
    stats.py             sign-flip tests, bootstrap intervals, Holm adjustment
    paths.py             configurable dataset locations
analysis/                analysis pipeline (run in the order below)
configs/                 analysis configuration and the frozen pre-evaluation configuration (+ SHA-256 lock)
tests/                   unit tests
verification/            numerical verification of the decomposition, estimators, and surrogate engines
```

## Installation

Python 3.10 or later.

```bash
pip install -e ".[analysis,gpu,dev]"     # or: pip install -r requirements.txt && pip install -e .
pytest                                   # unit tests (seconds, no data needed)
python verification/verify_theory.py     # population-level checks on a simulated generative model
python verification/verify_estimators.py # estimator and surrogate-engine checks (add --check-gpu on a CUDA host)
```

The core package needs only NumPy, SciPy, and pandas. The analysis scripts additionally use MNE-Python and h5py, and
the batched surrogate engines use PyTorch with CUDA. The reported analyses were run with Python 3.10.12, NumPy 2.2.6,
SciPy 1.15.3, pandas 2.3.3, MNE 1.10.2, h5py 3.16.0, and PyTorch 2.10.0 (CUDA 12.8) on a single NVIDIA RTX A5000.
GPU and double-precision CPU evaluations of the surrogate engine agree to about 1e-16.

## Data

All electrophysiological data are public and are not redistributed here.

| Dataset | Content | Source |
|---|---|---|
| OpenNeuro ds004752 (v1.0.2) | simultaneous scalp EEG and hippocampal SEEG, verbal working memory | https://doi.org/10.18112/openneuro.ds004752.v1.0.2 |
| G-Node d76994 | sorted hippocampal single and multi-unit activity, same task | https://doi.org/10.12751/g-node.d76994 |
| OSF ccepcoreg | 185-channel HD-EEG and SEEG during single-pulse stimulation | https://osf.io/wsgzp/ |
| OSF coreg-spikes | 256-channel HD-EEG and SEEG interictal discharges | https://osf.io/89ndr/ |
| Mendeley mesial networks (V2) | scalp EEG and mesial SEEG interictal discharges | https://doi.org/10.17632/8wz3wvm9y5.2 |
| HCP-YA + HippUnfold | structural MRI for the 50 BEM forward models | https://www.humanconnectome.org |

By default the code expects the following layout under `data/` (set `RECOV_DATA_ROOT`, or the per-dataset variables
documented in `src/recoverability/paths.py`, to use other locations):

```
data/
  ds004752/                                   BIDS root
  d76994/data_nix/Data_Subject_*_Session_*.h5
  ccepcoreg/derivatives/epochs/sub-*/
  coreg-spikes/derivatives/epochs/sub-*/{eeg,ieeg}/
  mesial_networks/DataBase_BrainTopo/P*_N*/{EEG.mat,SEEG.mat}
  forward_models/
    hcp_hippunfold_forward_v1_1/<subject>/
        hippunfold-hippocampal-fixed-leadfield.npy     (339 x vertices, surface-normal)
        hippunfold-hippocampal-source-metadata.npz     (area_weights_m2, hemisphere_code)
        hippunfold-hippocampal-fwd.fif                 (MNE forward solution, channel order)
    hcp_forward_population_v3_1_r2/<subject>/cortical-fwd.fif
    */<subject>/bem/<subject>-ico4-bem-sol.fif       (unseen-head perturbation module only)
```

The forward models are three-shell BEM solutions (OpenMEEG/MNE-Python; 0.33, 0.006, and 0.33 S/m) on native folded
HippUnfold hippocampal surfaces (642 vertices per hemisphere) and a 339-electrode template montage. They are derived
from HCP-YA data, which is subject to the HCP data-use terms, and are therefore not included.

## Analysis pipeline

Each script writes new JSON/NPZ files under `results/` and never overwrites an existing output. Later scripts read
earlier outputs, so run them in this order:

| Step | Command | Output (`results/...`) | Content |
|---|---|---|---|
| 1 | `python analysis/forward_subspaces.py` | `forward_subspaces/` | montage-matched hippocampal subspaces, cortical capture rates |
| 2 | `python analysis/hybrid_bem_control.py` | `hybrid_bem_control/` | unseen-head hybrid BEM control; split-fold CCEP control |
| 3 | `python analysis/wm_baseline.py --split dev` then `--split confirm` | `wm_baseline/` | baseline working-memory decomposition (pair-specific trial sets) |
| 4 | `python analysis/calibration_and_cohorts.py` | `calibration/` | Monte Carlo calibration, conditioning bound, source-mixture uncertainty, first-pass cohort analyses |
| 5 | `python analysis/gpu_engines.py` | `gpu_controls/` | estimator and PCA calibration, boundary-surrogate calibration, CCEP and IED controls |
| 6 | `python analysis/primary_analyses.py --modules all` | `primary/` | working memory on common trial sets (H1-H3, sensitivity analyses), CCEP, units and IEDs, unseen-head perturbations |
| 7 | `python analysis/wm_secondary.py` | `primary/` | band profile, ROI comparisons, rank and channel-subset analyses |
| 8 | `python analysis/ied_epoch_screening.py` | `primary/` | IED epoch screening (overlap, flat-topped peaks) and screened 256-channel decomposition |
| 9 | `python analysis/mesial_ied_nonoverlap.py` | `primary/` | mesial IED decomposition on overlap-screened epochs |
| 10 | `python analysis/sensitivity_sweeps_and_controls.py --modules all` | `derived/` | delay-bound sweep ($\tau_{\max}\in[0,200]\text{ ms}$), $2\text{--}30\text{ Hz}$ restriction, referencing comparisons, sensor-chain & phase-slope simulations, HD-EEG PCA sweeps, $10^6$-draw WM group tests |
| 11 | `python analysis/constant_phase_decomposition.py` | `derived/` | zero-delay constant-phase ($\mathcal{N}_{T,0}$) decomposition on `ds004752` ($B=400$ refitted surrogates) |
| 12 | `python analysis/paired_constant_phase_bootstrap.py` | `derived/` | 200,000-draw paired patient-level percentile bootstrap and leave-one-patient-out contrasts for $\mathcal{N}_T \to \mathcal{N}_{T,0} \to \mathcal{N}_{T,\tau}$ |
| 13 | `python analysis/human_scale_benchmarks.py` | `derived/` | 12-cell human-scale matched-baseline Monte Carlo grid (`R^2_total` in {5%, 10%, 15%} x incompatible share in {0%, 15%, 30%, 50%}) |
| 14 | `python analysis/theoretical_boundary_checks.py` | `derived/` | 500,000-draw isotropic Wishart phase-cone check, partially saturated boundary calibration, and exact sign-flip $p$-values |
| 15 | `python analysis/fixed_cohort_pca_and_n200.py` | `derived/` | fixed-cohort ($n=28$) CCEP PCA rank plateau and high-replication ($n=200, B=100$) human-scale calibration |
| 16 | `python analysis/paired_phase_delay_coverage.py` | `derived/` | non-overlapping 100-cohort ($1,400$ independent draws) interval-coverage evaluation and paired phase-plus-delay benchmark |
| 17 | `python analysis/model_specific_null_calibration.py` | `derived/` | model-specific empirical-Bayes residual-surrogate null calibration ($n=200, B=100$) |

### Table-to-Script Reproducibility Map

| Table | Content | Generating Script(s) | Derived Output (`results/derived/`) |
|---|---|---|---|
| Main Table IV & Supp. Table X | Multi-cohort decompositions, $z_{\mathrm{null}}$, $d_z$, exact $p_{\mathrm{sf}}$, $10^6$-draw WM tests | `primary_analyses.py`, `sensitivity_sweeps_and_controls.py`, `constant_phase_decomposition.py`, `theoretical_boundary_checks.py` | `wm_group_inference_1e6.json`, `wm_constant_phase_decomposition.json`, `theoretical_wishart_and_boundary_checks.json` |
| Supp. Table V | Algebraic checks, coherent-null calibration, $H_1$ attenuation, short-window PCA, Wishart & boundary verification | `verification/verify_theory.py`, `calibration_and_cohorts.py`, `gpu_engines.py`, `theoretical_boundary_checks.py` | `theoretical_wishart_and_boundary_checks.json` |
| Supp. Table VI | Human-scale grid ($n=50, 200$), model-specific null calibration, non-overlapping 100-cohort coverage & paired phase/delay, sensor stress, phase-slope limits | `human_scale_benchmarks.py`, `fixed_cohort_pca_and_n200.py`, `model_specific_null_calibration.py`, `paired_phase_delay_coverage.py`, `sensitivity_sweeps_and_controls.py` | `human_scale_benchmark_grid.json`, `hdeeg_fixed_cohort_pca_and_n200.json`, `model_specific_null_calibration_n200.json`, `paired_phase_delay_coverage.json`, `sensor_chain_stress.json`, `phase_slope_discriminator.json` |
| Supp. Tables VII--IX | Patient-level WM decompositions (14 patients, 52 pairs), $H_3$ $\eta^2$ sensitivity, analysis chronology | `primary_analyses.py`, `constant_phase_decomposition.py`, `wm_secondary.py` | `wm_52_pairs_anatomy_summary.csv`, `wm_constant_phase_decomposition.json` |
| Supp. Table XI | Phase/delay ($\tau_{\max}$), $2\text{--}30\text{ Hz}$, referencing, and HD-EEG PCA sweeps (eligible & fixed $n=28$) | `sensitivity_sweeps_and_controls.py`, `paired_constant_phase_bootstrap.py`, `fixed_cohort_pca_and_n200.py` | `wm_sensitivity_sweeps.json`, `wm_paired_constant_phase_bootstrap.json`, `hdeeg_pca_rank_sweeps.json`, `hdeeg_fixed_cohort_pca_and_n200.json` |

### Two-Stage PCA Rank Selection
- **Primary HD-EEG analyses** (`primary_analyses.py`) apply the outer degree-of-freedom rule $q_{\mathrm{prim}} = \min\{q_{\max}, \max(2, \lfloor(K_{\mathrm{eff}}-6)/3\rfloor)\}$ ($q_{\max}=12$ for 185-ch CCEP, $q_{\max}=14$ for 256-ch IEDs).
- **PCA rank-sensitivity sweeps** (`sensitivity_sweeps_and_controls.py`, `fixed_cohort_pca_and_n200.py`) vary requested caps $q_{\mathrm{req}}\in[2,24]$ subject to $K_{\mathrm{eff}} > q_{\mathrm{req}} + 2$ and the inner precision guard $q = \min\{q_{\mathrm{req}}, \max(r+2, K_{\mathrm{eff}}-6)\}$ in `src/recoverability/crossval.py`.

### Configuration and Derived Summaries Included
- `configs/analysis_config_v2.json`: complete final analysis configuration ($B=400$, $10^6$-draw WM product-null, $2\times 10^5$-draw paired bootstrap, two-stage PCA rules, S3 MNI152 box, benchmark settings).
- `results/derived/wm_52_pairs_anatomy_summary.csv`: machine-readable MNI152 midpoint coordinates, S3 flags, and pair-level decompositions for all 52 working-memory bipolar pairs.
- `results/derived/*.json`: derived summary JSONs covering constant-phase separation, paired bootstrap contrasts, $10^6$-draw WM group tests, sensitivity sweeps, fixed-cohort PCA plateaus, human-scale benchmarks, non-overlapping coverage, and theoretical checks.

Steps 6-9 accept reduced test flags; Steps 4-17 use PyTorch on a CUDA GPU when available and fall back to CPU.

`configs/confirm_frozen.json` is the configuration frozen before the evaluation cohort was analyzed;
`wm_baseline.py --split confirm` refuses to run if its SHA-256 lock does not match. Do not run `--freeze-config`, which
would replace the frozen file. Departures from that configuration (permutation count, task windows, group-test
procedure, common trial sets, epoch screening) are implemented in the later steps.

## Reproducibility

- All random streams are seeded; patient-level surrogates use B = 400 within-session permutations. Working-memory group product-null tests use $10^6$ Monte Carlo draws (minimum attainable $p = 10^{-6}$); secondary cohorts and sweeps use $10^5$ draws ($10^{-5}$), supplemented by standardized null deviations $z_{\mathrm{null}}$, Cohen's $d_z$, and exact sign-flip $p$-values.
- Outputs record provenance (script name, settings, software versions, runtime).
- Output paths are checked by `recoverability.assert_output_path_safe`, which refuses to write into any input dataset.
