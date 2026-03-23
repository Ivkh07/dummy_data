from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

HIGH_CARDINALITY_THRESHOLD = 0.05  # n_unique / n_non_null above this → TEXT
MAX_CATEGORIES = 50                # always CATEGORICAL if n_unique <= this
MAX_EMPIRICAL_SAMPLES = 10_000     # cap on empirical fallback value storage


class ColumnKind(str, Enum):
    INTEGER = "INTEGER"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    DATETIME = "DATETIME"
    CATEGORICAL = "CATEGORICAL"
    TEXT = "TEXT"
    ALL_NULL = "ALL_NULL"


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    kind: ColumnKind
    null_fraction: float
    # Numeric / datetime range (epoch seconds for DATETIME)
    min_val: float | int | None = None
    max_val: float | int | None = None
    # CATEGORICAL: list of [value, frequency] pairs, e.g. [["a", 0.6], ["b", 0.4]]
    categories: list[list] | None = None
    # Distribution params from scipy fit or empirical fallback
    distribution_params: dict[str, Any] | None = None
    is_unique: bool = False
    # TEXT column stats
    min_length: int | None = None
    max_length: int | None = None
    char_vocab: list[str] | None = None
    # DATETIME: original timezone string
    timezone: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "null_fraction": self.null_fraction,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "categories": self.categories,
            "distribution_params": self.distribution_params,
            "is_unique": self.is_unique,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "char_vocab": self.char_vocab,
            "timezone": self.timezone,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ColumnProfile:
        return cls(
            name=d["name"],
            kind=ColumnKind(d["kind"]),
            null_fraction=d["null_fraction"],
            min_val=d.get("min_val"),
            max_val=d.get("max_val"),
            categories=d.get("categories"),
            distribution_params=d.get("distribution_params"),
            is_unique=d.get("is_unique", False),
            min_length=d.get("min_length"),
            max_length=d.get("max_length"),
            char_vocab=d.get("char_vocab"),
            timezone=d.get("timezone"),
        )
