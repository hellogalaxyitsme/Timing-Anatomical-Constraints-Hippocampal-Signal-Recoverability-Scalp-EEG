# Timing and Anatomical Constraints on Scalp-Recoverable Hippocampal Signals

Code for a precision-weighted cross-spectral decomposition of the intracranial (hippocampal) signal variance that is
linearly recoverable from scalp EEG. Recoverable variance is split into components that are compatible or
incompatible with explicit signal-generation constraints:

| Constraint set | Model |
|---|---|
| `N_T` | instantaneous (zero-lag) conduction; strict-timing incompatibility equals a target-spectrum-weighted Multivariate Interaction Measure |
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

Steps 6-9 accept `--smoke` for a reduced run (small permutation counts, two patients or subjects) written to
`results/primary_smoke/`. Steps 4-9 use PyTorch on a CUDA GPU when available and fall back to the CPU, which is much
slower.

`configs/confirm_frozen.json` is the configuration frozen before the evaluation cohort was analyzed;
`wm_baseline.py --split confirm` refuses to run if its SHA-256 lock does not match. Do not run `--freeze-config`, which
would replace the frozen file. Departures from that configuration (permutation count, task windows, group-test
procedure, common trial sets, epoch screening) are implemented in the later steps.

## Reproducibility

- All random streams are seeded; patient-level surrogates use B = 400 within-session permutations and group tests use
  10^5 product-null draws (minimum attainable p = 1/100,001).
- Outputs of steps 6-9 record their provenance (script name and SHA-256, settings, software versions, runtime).
- Output paths are checked by `recoverability.assert_output_path_safe`, which refuses to write into any input dataset.
