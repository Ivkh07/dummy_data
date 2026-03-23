# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Dummy Data Generator — a Python tool that generates synthetic datasets from existing CSV/Parquet files. It replicates column names, data types, value ranges, missing-value percentages, and optionally per-column distributions, without copying actual data. See `dummy_data_prd.md` for full requirements.

## Setup & Commands

This project uses **uv** for dependency management and Python 3.12.

```bash
# Install dependencies
uv sync

# Run the main script
uv run python main.py

# Run a Jupyter notebook
uv run jupyter notebook
```

No test framework is configured yet. No linter or formatter is configured yet.

## Dependencies

pandas, numpy, matplotlib, scikit-learn, statsmodels, ipykernel, tdqm (likely intended as tqdm).

## Key API (from PRD)

```python
def generate_dummy_data(
    input_path: str,
    output_path: str,
    num_rows: int,
    replicate_distribution: bool = False,
    unique_id_columns: list[str] | None = None
) -> None:
```

- Reads max 100K rows per file for profiling
- Generates columns independently (no cross-column correlation)
- Preserves format (CSV in → CSV out, Parquet in → Parquet out)

## Notes

- `.gitignore` excludes `*.csv` and `*.parquet` — data files are not committed
- The project is early stage; `main.py` is a stub
