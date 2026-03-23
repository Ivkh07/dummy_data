# Product Requirements Document (PRD)

**Project:** Dummy Data Generator (Python)

------------------------------------------------------------------------

## 1. Goal

Develop a lightweight Python tool that generates dummy datasets based on
existing data files. The tool replicates the **structure and key
properties** of input datasets without copying actual data. It is
simple, configurable, and suitable for analytics/testing.

------------------------------------------------------------------------

## 2. Scope

-   Input: Folder with one or more **CSV / Parquet** files\
-   Output: Folder with generated dummy files\
-   Each output mirrors:
    -   Column names\
    -   Data types\
    -   Value ranges\
    -   \% of missing values

------------------------------------------------------------------------

## 3. Functional Requirements

### 3.1 File Handling

-   Accept:
    -   `input_path` (folder)\
    -   `output_path` (folder)\
-   Process multiple files\
-   Preserve format (CSV → CSV, Parquet → Parquet)\
-   Optional file suffix (e.g., `_dummy`)

### 3.2 Sampling Limit

-   Read **maximum 100,000 rows per file**\
-   If file has fewer rows → read full file\
-   Used to infer structure and statistics

### 3.3 Output Size Control

-   Parameter: `num_rows: int`\
-   Output file contains exactly this number of rows

### 3.4 Column Structure Replication

-   Preserve column names and types\
-   Preserve value ranges:
    -   Numeric → min/max\
    -   Categorical → same unique values\
-   Preserve % of missing values\
-   No imputation

### 3.5 Statistical Distribution (Optional)

-   Parameter: `replicate_distribution: bool`
    -   False → range only\
    -   True → approximate per-column distributions\
-   No inter-column correlation

### 3.6 Column Independence

-   No relationships between columns\
-   Each column generated independently

### 3.7 Unique Identifier Columns (Optional)

-   Parameter: `unique_id_columns`\
-   Enforce uniqueness if provided

------------------------------------------------------------------------

## 4. API Design

``` python
def generate_dummy_data(
    input_path: str,
    output_path: str,
    num_rows: int,
    replicate_distribution: bool = False,
    unique_id_columns: list[str] | None = None
) -> None:
    pass
```

------------------------------------------------------------------------

## 5. Non-Functional Requirements

-   Efficient for large files\
-   Scalable batch processing\
-   Reliable schema matching\
-   Extensible design

------------------------------------------------------------------------

## 6. Out of Scope

-   Cross-column correlations\
-   ML-based synthetic data\
-   Data imputation\
-   Privacy guarantees

------------------------------------------------------------------------

## 7. Success Criteria

-   Max 100K rows used for profiling\
-   Output matches requested row count\
-   Schema and stats preserved\
-   Works across multiple files

------------------------------------------------------------------------

**Status:** Final
