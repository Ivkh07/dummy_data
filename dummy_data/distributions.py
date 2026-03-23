from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

_CANDIDATES = [
    stats.norm,
    stats.lognorm,
    stats.expon,
    stats.gamma,
    stats.uniform,
]

KS_P_THRESHOLD = 0.05
MAX_EMPIRICAL_SAMPLES = 10_000


def fit_best(values: np.ndarray) -> dict:
    """Fit candidate distributions via MLE; return best params or empirical fallback."""
    values = values[~np.isnan(values)]
    if len(values) < 10:
        return _empirical(values)

    min_v, max_v = float(values.min()), float(values.max())

    best_p = -1.0
    best_result: dict | None = None

    for dist in _CANDIDATES:
        # beta requires data strictly in (0,1) — skip unless data fits
        if dist == stats.beta:
            if not (0 < min_v < max_v <= 1):
                continue
            fit_vals = np.clip(values, 1e-6, 1 - 1e-6)
        else:
            fit_vals = values

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params = dist.fit(fit_vals)
                _, p_val = stats.kstest(fit_vals, dist.cdf, args=params)
        except Exception:
            continue

        # Skip if fitting produced non-finite params
        if not all(np.isfinite(p) for p in params):
            continue

        if p_val > best_p:
            best_p = p_val
            best_result = {"method": dist.name, "params": list(params)}

    if best_p < KS_P_THRESHOLD or best_result is None:
        return _empirical(values)

    return best_result


def _empirical(values: np.ndarray) -> dict:
    if len(values) > MAX_EMPIRICAL_SAMPLES:
        values = np.random.choice(values, MAX_EMPIRICAL_SAMPLES, replace=False)
    return {"method": "empirical", "values": values.tolist()}


def sample(
    distribution_params: dict,
    n: int,
    min_val: float,
    max_val: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n samples from a fitted distribution, clipped to [min_val, max_val]."""
    method = distribution_params["method"]

    if method == "empirical":
        vals = np.array(distribution_params["values"])
        return rng.choice(vals, size=n, replace=True)

    dist = getattr(stats, method)
    params = distribution_params["params"]
    result = dist.rvs(*params, size=n, random_state=rng)

    return np.clip(result, min_val, max_val)
