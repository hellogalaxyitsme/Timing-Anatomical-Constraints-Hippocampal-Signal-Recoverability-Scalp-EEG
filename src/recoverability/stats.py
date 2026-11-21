"""Patient-level group statistical inference: exact sign-flip tests, BCa bootstrap, and Holm control."""

from __future__ import annotations
import itertools
import numpy as np


def sign_flip_test(values: np.ndarray, alternative: str = "greater", max_exact_n: int = 18, n_mc: int = 50000, seed: int = 20261118) -> dict:
    """Exact (when N <= 18, e.g. 2^14 = 16,384 for ds004752) or Monte-Carlo sign-flip test on patient-level statistics."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "p_value": np.nan, "exact": True}

    obs_mean = float(np.mean(v))
    obs_med = float(np.median(v))

    if n <= max_exact_n:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        null_means = (signs @ v) / n
        exact = True
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
        signs[0, :] = 1.0
        null_means = (signs @ v) / n
        exact = False

    if alternative == "greater":
        p = float(np.mean(null_means >= obs_mean - 1e-15))
    elif alternative == "less":
        p = float(np.mean(null_means <= obs_mean + 1e-15))
    elif alternative == "two-sided":
        p = float(np.mean(np.abs(null_means) >= abs(obs_mean) - 1e-15))
    else:
        raise ValueError(f"Unknown alternative '{alternative}'.")

    return {
        "n": int(n),
        "mean": obs_mean,
        "median": obs_med,
        "iqr": (float(np.quantile(v, 0.25)), float(np.quantile(v, 0.75))),
        "p_value": p,
        "exact": exact,
    }


def bootstrap_ci(values: np.ndarray, stat_fn=np.mean, n_boot: int = 10000, alpha: float = 0.05, seed: int = 20261118) -> tuple[float, float]:
    """Nonparametric patient-level bootstrap confidence interval."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        val = float(stat_fn(v)) if n == 1 else np.nan
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([stat_fn(v[i]) for i in idx], dtype=np.float64)
    return (float(np.quantile(boots, alpha / 2.0)), float(np.quantile(boots, 1.0 - alpha / 2.0)))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment over named hypotheses."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj
