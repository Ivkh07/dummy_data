from __future__ import annotations

import re

import numpy as np
import pandas as pd

from dummy_data.types import (
    ColumnKind,
    ColumnProfile,
    HIGH_CARDINALITY_THRESHOLD,
    MAX_CATEGORIES,
)

_DATETIME_NAME_HINTS = {"date", "time", "ts", "timestamp", "created", "updated", "at"}
_BOOL_STRING_VALS = {"true", "false", "yes", "no", "1", "0"}


def profile_dataframe(
    df: pd.DataFrame,
    replicate_distribution: bool = False,
    show_progress: bool = False,
) -> list[ColumnProfile]:
    """Profile every column in df and return a list of ColumnProfile objects."""
    cols = df.columns
    if show_progress:
        from tqdm.auto import tqdm
        cols = tqdm(cols, desc="  profiling columns", leave=False)
    return [_profile_column(df[col], replicate_distribution) for col in cols]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _profile_column(series: pd.Series, replicate_distribution: bool) -> ColumnProfile:
    name = series.name
    n_total = len(series)
    null_fraction = float(series.isna().sum() / n_total) if n_total > 0 else 1.0
    non_null = series.dropna()

    if len(non_null) == 0:
        return ColumnProfile(name=name, kind=ColumnKind.ALL_NULL, null_fraction=1.0)

    kind = _detect_kind(series, non_null)
    kwargs: dict = {"name": name, "kind": kind, "null_fraction": null_fraction}

    if kind == ColumnKind.ALL_NULL:
        pass

    elif kind == ColumnKind.BOOLEAN:
        # Reuse min_val to store p_true (proportion of True among non-null)
        kwargs["min_val"] = float(_coerce_bool(non_null).mean())

    elif kind in (ColumnKind.INTEGER, ColumnKind.FLOAT):
        numeric = pd.to_numeric(non_null, errors="coerce").dropna()
        kwargs["min_val"] = float(numeric.min())
        kwargs["max_val"] = float(numeric.max())
        if replicate_distribution:
            kwargs["distribution_params"] = _fit(numeric.values)

    elif kind == ColumnKind.DATETIME:
        dt_series = _to_datetime(non_null)
        epochs = (dt_series.astype("int64") // 10**9).values  # seconds
        kwargs["min_val"] = int(epochs.min())
        kwargs["max_val"] = int(epochs.max())
        tz = str(dt_series.dt.tz) if dt_series.dt.tz is not None else None
        kwargs["timezone"] = tz
        if replicate_distribution:
            kwargs["distribution_params"] = _fit(epochs.astype(float))

    elif kind == ColumnKind.CATEGORICAL:
        vc = non_null.astype(str).value_counts(normalize=True)
        kwargs["categories"] = [[str(v), float(f)] for v, f in vc.items()]

    elif kind == ColumnKind.TEXT:
        strs = non_null.astype(str)
        lengths = strs.str.len()
        kwargs["min_length"] = int(lengths.min())
        kwargs["max_length"] = int(lengths.max())
        kwargs["char_vocab"] = sorted(set("".join(strs.tolist())))

    return ColumnProfile(**kwargs)


def _detect_kind(series: pd.Series, non_null: pd.Series) -> ColumnKind:
    dtype = series.dtype

    if dtype == bool or pd.api.types.is_bool_dtype(dtype):
        return ColumnKind.BOOLEAN

    if isinstance(dtype, pd.CategoricalDtype):
        return ColumnKind.CATEGORICAL

    if pd.api.types.is_datetime64_any_dtype(dtype):
        return ColumnKind.DATETIME

    if pd.api.types.is_integer_dtype(dtype):
        return ColumnKind.INTEGER

    if pd.api.types.is_float_dtype(dtype):
        return ColumnKind.FLOAT

    # Object / string — apply heuristics
    sample = non_null.head(200)

    # Boolean-like strings
    if set(sample.astype(str).str.lower().unique()) <= _BOOL_STRING_VALS:
        return ColumnKind.BOOLEAN

    # Numeric strings
    numeric = pd.to_numeric(non_null, errors="coerce")
    if numeric.notna().mean() > 0.95:
        finite = numeric.dropna()
        if (finite % 1 == 0).all():
            return ColumnKind.INTEGER
        return ColumnKind.FLOAT

    # Datetime strings (cheap: name hint + small parse attempt)
    col_name = str(series.name).lower()
    col_tokens = set(re.split(r"[^a-z0-9]", col_name))
    if col_tokens & _DATETIME_NAME_HINTS:
        try:
            pd.to_datetime(sample.head(10), errors="raise")
            return ColumnKind.DATETIME
        except Exception:
            pass

    # Categorical vs Text
    n_unique = non_null.nunique()
    n_non_null = len(non_null)
    if n_unique <= MAX_CATEGORIES or (n_unique / n_non_null) < HIGH_CARDINALITY_THRESHOLD:
        return ColumnKind.CATEGORICAL

    return ColumnKind.TEXT


def _coerce_bool(series: pd.Series) -> pd.Series:
    """Map various bool-like representations to True/False."""
    s = series.astype(str).str.lower()
    return s.isin({"true", "yes", "1"})


def _to_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce").dropna()


def _fit(values: np.ndarray) -> dict:
    from dummy_data.distributions import fit_best
    return fit_best(values)
