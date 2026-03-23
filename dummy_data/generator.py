from __future__ import annotations

import string

import numpy as np
import pandas as pd

from dummy_data.types import ColumnKind, ColumnProfile


def generate_column(
    profile: ColumnProfile,
    num_rows: int,
    replicate_distribution: bool = False,
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """Generate a synthetic column matching the given ColumnProfile."""
    if rng is None:
        rng = np.random.default_rng()

    if profile.is_unique:
        _assert_unique_feasible(profile, num_rows)

    dispatch = {
        ColumnKind.ALL_NULL:    _gen_all_null,
        ColumnKind.BOOLEAN:     _gen_boolean,
        ColumnKind.INTEGER:     _gen_integer,
        ColumnKind.FLOAT:       _gen_float,
        ColumnKind.DATETIME:    _gen_datetime,
        ColumnKind.CATEGORICAL: _gen_categorical,
        ColumnKind.TEXT:        _gen_text,
    }

    series = dispatch[profile.kind](profile, num_rows, replicate_distribution, rng)

    # Inject nulls uniformly (skip for ALL_NULL — already all null)
    if profile.kind != ColumnKind.ALL_NULL and profile.null_fraction > 0:
        series = _inject_nulls(series, profile.null_fraction, rng)

    return series.rename(profile.name)


# ---------------------------------------------------------------------------
# Per-kind generators
# ---------------------------------------------------------------------------

def _gen_all_null(profile, n, dist, rng):
    return pd.Series([pd.NA] * n, dtype="object")


def _gen_boolean(profile, n, dist, rng):
    p_true = profile.min_val if profile.min_val is not None else 0.5
    values = rng.random(n) < p_true
    return pd.Series(pd.array(values, dtype=pd.BooleanDtype()))


def _gen_integer(profile, n, dist, rng):
    lo = int(profile.min_val) if profile.min_val is not None else 0
    hi = int(profile.max_val) if profile.max_val is not None else 100

    if lo == hi:
        values = np.full(n, lo, dtype=np.int64)
    elif profile.is_unique:
        values = rng.choice(np.arange(lo, hi + 1), size=n, replace=False)
    elif dist and profile.distribution_params:
        from dummy_data.distributions import sample as dist_sample
        raw = dist_sample(profile.distribution_params, n, float(lo), float(hi), rng)
        values = np.clip(np.round(raw).astype(np.int64), lo, hi)
    else:
        values = rng.integers(lo, hi + 1, size=n)

    return pd.Series(pd.array(values, dtype=pd.Int64Dtype()))


def _gen_float(profile, n, dist, rng):
    lo = float(profile.min_val) if profile.min_val is not None else 0.0
    hi = float(profile.max_val) if profile.max_val is not None else 1.0

    if lo == hi:
        values = np.full(n, lo)
    elif dist and profile.distribution_params:
        from dummy_data.distributions import sample as dist_sample
        values = dist_sample(profile.distribution_params, n, lo, hi, rng)
    else:
        values = rng.uniform(lo, hi, size=n)

    return pd.Series(values, dtype="float64")


def _gen_datetime(profile, n, dist, rng):
    lo = int(profile.min_val) if profile.min_val is not None else 0
    hi = int(profile.max_val) if profile.max_val is not None else lo + 86_400

    if lo == hi:
        epochs = np.full(n, lo, dtype=np.int64)
    elif dist and profile.distribution_params:
        from dummy_data.distributions import sample as dist_sample
        raw = dist_sample(profile.distribution_params, n, float(lo), float(hi), rng)
        epochs = np.clip(np.round(raw).astype(np.int64), lo, hi)
    else:
        epochs = rng.integers(lo, hi + 1, size=n)

    dt = pd.to_datetime(epochs, unit="s")
    if profile.timezone:
        try:
            dt = dt.tz_localize(profile.timezone)
        except Exception:
            pass

    return pd.Series(dt)


def _gen_categorical(profile, n, dist, rng):
    if not profile.categories:
        return pd.Series([""] * n, dtype="object")

    cats = [c[0] for c in profile.categories]
    freqs = np.array([c[1] for c in profile.categories], dtype=float)
    freqs /= freqs.sum()  # renormalize to guard against rounding errors

    if dist:
        values = rng.choice(cats, size=n, p=freqs)
    else:
        values = rng.choice(cats, size=n)

    return pd.Series(values, dtype="object")


def _gen_text(profile, n, dist, rng):
    min_len = profile.min_length or 3
    max_len = profile.max_length or 20
    vocab = profile.char_vocab or list(string.ascii_lowercase + string.digits + " ")
    vocab_arr = np.array(vocab)

    lengths = rng.integers(min_len, max_len + 1, size=n)
    result = ["".join(rng.choice(vocab_arr, size=int(l))) for l in lengths]

    return pd.Series(result, dtype="object")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _inject_nulls(series: pd.Series, null_fraction: float, rng: np.random.Generator) -> pd.Series:
    mask = rng.random(len(series)) < null_fraction
    series = series.copy()
    series[mask] = pd.NA
    return series


def _assert_unique_feasible(profile: ColumnProfile, num_rows: int) -> None:
    if profile.kind in (ColumnKind.INTEGER, ColumnKind.FLOAT):
        lo = profile.min_val or 0
        hi = profile.max_val or 0
        if profile.kind == ColumnKind.INTEGER and (int(hi) - int(lo) + 1) < num_rows:
            raise ValueError(
                f"Column '{profile.name}': integer range [{lo}, {hi}] has "
                f"{int(hi) - int(lo) + 1} values but {num_rows} unique rows requested."
            )
    elif profile.kind == ColumnKind.CATEGORICAL:
        n_cats = len(profile.categories or [])
        if n_cats < num_rows:
            raise ValueError(
                f"Column '{profile.name}': only {n_cats} unique categories but "
                f"{num_rows} unique rows requested."
            )
