"""Dataset and forward-model locations.

All inputs are read from configurable roots. By default every dataset is expected under ``<repo>/data``;
set ``RECOV_DATA_ROOT`` to use another root, or override individual datasets with the variables below.

=========================  ==================================================  ===============================
Variable                   Expected content                                    Default
=========================  ==================================================  ===============================
``RECOV_DS004752``         OpenNeuro ds004752 (BIDS)                           ``$RECOV_DATA_ROOT/ds004752``
``RECOV_D76994``           G-Node d76994 (NIX files under ``data_nix/``)       ``$RECOV_DATA_ROOT/d76994``
``RECOV_CCEPCOREG``        OSF ccepcoreg (``derivatives/epochs``)              ``$RECOV_DATA_ROOT/ccepcoreg``
``RECOV_COREG_SPIKES``     OSF coreg-spikes (``derivatives/epochs``)           ``$RECOV_DATA_ROOT/coreg-spikes``
``RECOV_MESIAL_NETWORKS``  Mendeley mesial networks (``DataBase_BrainTopo/``)  ``$RECOV_DATA_ROOT/mesial_networks``
``RECOV_FORWARD_ROOT``     HCP-YA/HippUnfold BEM forward-model derivatives      ``$RECOV_DATA_ROOT/forward_models``
=========================  ==================================================  ===============================
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA_ROOT = _env("RECOV_DATA_ROOT", PROJECT_ROOT / "data")
DS004752 = _env("RECOV_DS004752", DATA_ROOT / "ds004752")
D76994 = _env("RECOV_D76994", DATA_ROOT / "d76994")
CCEPCOREG = _env("RECOV_CCEPCOREG", DATA_ROOT / "ccepcoreg")
COREG_SPIKES = _env("RECOV_COREG_SPIKES", DATA_ROOT / "coreg-spikes")
MESIAL_NETWORKS = _env("RECOV_MESIAL_NETWORKS", DATA_ROOT / "mesial_networks")
FORWARD_ROOT = _env("RECOV_FORWARD_ROOT", DATA_ROOT / "forward_models")
HIPP_FORWARD = _env("RECOV_HIPP_FORWARD", FORWARD_ROOT / "hcp_hippunfold_forward_v1_1")
CORTICAL_FORWARD = _env("RECOV_CORTICAL_FORWARD", FORWARD_ROOT / "hcp_forward_population_v3_1_r2")
RESULTS_ROOT = _env("RECOV_RESULTS_ROOT", PROJECT_ROOT / "results")


def readonly_roots() -> tuple[Path, ...]:
    """Input locations that analysis code must never write into."""
    return (DS004752, D76994, CCEPCOREG, COREG_SPIKES, MESIAL_NETWORKS, FORWARD_ROOT)
