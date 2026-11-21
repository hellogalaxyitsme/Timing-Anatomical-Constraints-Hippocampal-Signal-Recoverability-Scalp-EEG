"""Precision-weighted cross-spectral decomposition of scalp-recoverable intracranial signal variance.

Modules
-------
spectra           multitaper spectra and band envelopes
derivations       average reference, bipolar derivations, epoch harmonization and cleaning
nulls             projections onto timing, delay-tolerant, phase-invariant, and anatomical constraint sets
crossval          four-fold cross-fitted estimators with debiased precision weighting
surrogates        residual-permutation surrogates with refitted nuisance parameters
forward_subspace  montage-matched hippocampal forward subspaces
io_datasets       read-only loaders for the public datasets
stats             sign-flip tests, bootstrap intervals, Holm adjustment
paths             configurable dataset locations
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from . import paths

__version__ = "1.0.0"


def _is_within(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root.resolve())
        return True
    except ValueError:
        return False


def assert_output_path_safe(path: str | Path) -> Path:
    """Return the resolved path if it is a permitted output location, else raise ``PermissionError``.

    Outputs may be written inside the repository (or ``RECOV_RESULTS_ROOT``) and the system temporary directory,
    never inside a configured input dataset.
    """
    p = Path(path).resolve()
    for ro in paths.readonly_roots():
        if _is_within(p, ro):
            raise PermissionError(f"Refusing to write inside read-only input location '{ro}': {p}")
    allowed = (paths.PROJECT_ROOT, paths.RESULTS_ROOT, Path(tempfile.gettempdir()))
    if not any(_is_within(p, a) for a in allowed):
        raise PermissionError(f"Output path '{p}' is outside the repository, results root, and temporary directory.")
    return p
