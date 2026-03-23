# Dummy Data Generator

A lightweight Python tool that generates synthetic datasets from existing CSV or Parquet files. It replicates column names, data types, value ranges, and missing-value percentages — without copying actual data.

## Features

- Supports CSV and Parquet input/output (format is preserved)
- Samples up to 100,000 rows per file for profiling
- Generates any number of output rows
- Optionally replicates per-column statistical distributions
- Optionally enforces uniqueness on specified columns
- Columns are generated independently (no cross-column correlations)

## Setup

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

## Usage

```python
from dummy_data import generate_dummy_data

generate_dummy_data(
    input_path="data/input/",
    output_path="data/output/",
    num_rows=10000,
    replicate_distribution=False,   # True to approximate per-column distributions
    unique_id_columns=["id"]        # Optional: columns that must be unique
)
```

### Parameters

| Parameter               | Type              | Default | Description                                      |
|-------------------------|-------------------|---------|--------------------------------------------------|
| `input_path`            | `str`             | —       | Folder containing input CSV/Parquet files        |
| `output_path`           | `str`             | —       | Folder where generated files will be written     |
| `num_rows`              | `int`             | —       | Number of rows in each output file               |
| `replicate_distribution`| `bool`            | `False` | Approximate per-column distributions if `True`   |
| `unique_id_columns`     | `list[str] \| None` | `None` | Columns that must contain unique values          |

## Out of Scope

- Cross-column correlations
- ML-based synthetic data generation
- Data imputation
- Privacy guarantees (e.g. differential privacy)

## Development

```bash
# Run main script
uv run python main.py

# Launch Jupyter
uv run jupyter notebook
```

## Dependencies

pandas, numpy, matplotlib, scikit-learn, scipy, statsmodels, tqdm, pyarrow, ipykernel, ipywidgets, kagglehub
