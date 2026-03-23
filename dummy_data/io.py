from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

SUPPORTED_FORMATS = {".csv", ".parquet"}
MAX_SAMPLE_ROWS = 100_000


def discover_files(input_path: str) -> list[tuple[Path, str]]:
    """Return (path, format) pairs for all supported files in input_path."""
    input_dir = Path(input_path)
    if not input_dir.is_dir():
        raise ValueError(f"Not a directory: {input_path}")

    results = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in SUPPORTED_FORMATS:
            results.append((path, suffix.lstrip(".")))
        else:
            print(f"  [skip] {path.name} — unsupported format")

    return results


def read_sample(file_path: Path, max_rows: int = MAX_SAMPLE_ROWS) -> tuple[pd.DataFrame, int]:
    """Read up to max_rows rows. Returns (df_sample, total_row_count)."""
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        # Count total rows cheaply without loading the full file
        with open(file_path, "rb") as f:
            total_rows = sum(1 for _ in f) - 1  # subtract header
        df = pd.read_csv(file_path, nrows=max_rows)
        return df, max(total_rows, 0)

    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(file_path)
        total_rows = pf.metadata.num_rows

        if total_rows <= max_rows:
            df = pd.read_parquet(file_path)
        else:
            import pyarrow as pa
            batch = next(pf.iter_batches(batch_size=max_rows))
            df = pa.Table.from_batches([batch]).to_pandas()

        return df, total_rows

    else:
        raise ValueError(f"Unsupported format: {suffix}")


def save_config(
    config_path: str,
    input_path: str,
    output_path: str,
    file_entries: list[dict],
    num_rows: int,
    replicate_distribution: bool = False,
    unique_id_columns: list[str] | None = None,
    file_suffix: str = "_dummy",
    seed: int | None = None,
) -> None:
    """Serialize all profiling results and generation settings to gen.config."""
    config = {
        "version": "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_path": str(input_path),
        "output_path": str(output_path),
        "generation": {
            "num_rows": num_rows,
            "replicate_distribution": replicate_distribution,
            "unique_id_columns": unique_id_columns or [],
            "file_suffix": file_suffix,
            "seed": seed,
        },
        "files": file_entries,
    }
    Path(config_path).write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")


def load_config(config_path: str) -> dict:
    """Load and return gen.config as a dict."""
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def write_output(
    df: pd.DataFrame,
    source_file: str,
    output_path: str,
    suffix: str = "_dummy",
) -> Path:
    """Write df to output_path using the same format as source_file."""
    source = Path(source_file)
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_name = source.stem + suffix + source.suffix
    out_path = output_dir / out_name

    if source.suffix.lower() == ".csv":
        df.to_csv(out_path, index=False)
    elif source.suffix.lower() == ".parquet":
        df.to_parquet(out_path, index=False)

    return out_path
