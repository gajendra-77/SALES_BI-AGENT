
import pandas as pd
from pathlib import Path


# ==========================================
# 1. DATASET PROFILE
# ==========================================

def get_dataset_profile(df):
    """Return general information about any tabular dataset."""

    if df is None or df.empty:
        return {"error": "Dataset is empty."}

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    text_columns = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    date_columns = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    return {
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "numeric_columns": numeric_columns,
        "text_columns": text_columns,
        "date_columns": date_columns,
        "missing_values": {
            str(k): int(v) for k, v in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "data_types": {
            str(k): str(v) for k, v in df.dtypes.items()
        }
    }


# ==========================================
# 2. COLUMN ANALYSIS
# ==========================================

def analyze_column(df, column, operation):
    """Perform calculations on any selected column."""

    if column not in df.columns:
        return f"Column '{column}' does not exist."

    operation = str(operation).lower().strip()
    series = df[column]

    if operation == "count":
        return int(series.count())

    if operation == "unique_count":
        return int(series.nunique())

    if operation == "unique_values":
        return series.dropna().astype(str).unique().tolist()[:100]

    if operation in ["sum", "mean", "median", "min", "max"]:
        values = pd.to_numeric(series, errors="coerce").dropna()

        if values.empty:
            return f"Column '{column}' has no usable numeric values."

        if operation == "sum":
            return float(values.sum())
        if operation == "mean":
            return float(values.mean())
        if operation == "median":
            return float(values.median())
        if operation == "min":
            return float(values.min())
        if operation == "max":
            return float(values.max())

    return (
        "Unsupported operation. Use sum, mean, median, "
        "min, max, count, unique_count or unique_values."
    )


# ==========================================
# 3. GROUP ANALYSIS
# ==========================================

def group_analysis(df, group_by, metric, operation):
    """Group data and calculate a result for each group."""

    if group_by not in df.columns:
        return f"Grouping column '{group_by}' does not exist."

    if metric not in df.columns:
        return f"Metric column '{metric}' does not exist."

    operation = str(operation).lower().strip()

    if operation in ["sum", "mean"]:
        values = pd.to_numeric(df[metric], errors="coerce")

        if values.notna().sum() == 0:
            return f"Column '{metric}' has no usable numeric values."

        working_df = df.assign(_metric=values)

        if operation == "sum":
            result = working_df.groupby(
                group_by, dropna=False
            )["_metric"].sum(min_count=1)
        else:
            result = working_df.groupby(
                group_by, dropna=False
            )["_metric"].mean()

    elif operation == "count":
        result = df.groupby(
            group_by, dropna=False
        )[metric].count()

    elif operation == "unique_count":
        result = df.groupby(
            group_by, dropna=False
        )[metric].nunique()

    else:
        return "Use sum, mean, count or unique_count."

    return result.sort_values(ascending=False).to_dict()


# ==========================================
# 4. FILTER ANALYSIS
# ==========================================

def filter_analysis(df, column, value, metric, operation):
    """Filter records and calculate a result."""

    if column not in df.columns:
        return f"Filter column '{column}' does not exist."

    if metric not in df.columns:
        return f"Metric column '{metric}' does not exist."

    operation = str(operation).lower().strip()

    filtered_df = df[
        df[column].astype(str).str.strip().str.casefold()
        == str(value).strip().casefold()
    ]

    if filtered_df.empty:
        return f"No records found for {column} = {value}."

    return analyze_column(filtered_df, metric, operation)


# ==========================================
# 5. NUMERIC SUMMARY
# ==========================================

def get_numeric_summary(df):
    """Generate descriptive statistics for numeric columns."""

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return "No numeric columns available."

    return numeric_df.describe().round(2).to_dict()


# ==========================================
# 6. DATASET PREVIEW
# ==========================================

def get_dataset_preview(df, rows=5):
    """Return a preview of the uploaded dataset."""

    return df.head(rows)


# ==========================================
# 7. DATA QUALITY SUMMARY
# ==========================================

def get_data_quality(df):
    """Check missing values and duplicate records."""

    return {
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_cells": int(df.size),
        "complete_rows": int(df.notna().all(axis=1).sum())
    }


# ==========================================
# 8. OPTIONAL STANDALONE EXECUTION
# ==========================================

if __name__ == "__main__":

    dataset_path = Path(__file__).resolve().parent / "sales_bi_agent_dataset.csv"

    if dataset_path.exists():

        df = pd.read_csv(dataset_path)

        print("\n===== UNIVERSAL DATA ANALYSIS =====")

        print("\nDATASET PROFILE")
        print(get_dataset_profile(df))

        print("\nNUMERIC SUMMARY")
        print(get_numeric_summary(df))

        print("\nDATA QUALITY")
        print(get_data_quality(df))

        print("\nDATA PREVIEW")
        print(get_dataset_preview(df))

    else:
        print("Dataset not found. Place a CSV file in the project folder.")
