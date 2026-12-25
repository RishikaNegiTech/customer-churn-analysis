"""Data loading, quality auditing, and cleaning utilities for Telco Customer Churn."""

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "telco_customer_churn.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn_cleaned.csv"

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Please download telco_customer_churn.csv into the data/ folder."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Clean raw Telco Customer Churn data and return (cleaned_df, audit_report)."""
    raw_rows, raw_cols = df.shape
    cleaned = df.copy()

    # Strip accidental leading/trailing whitespace from string columns.
    obj_cols = cleaned.select_dtypes(include="object").columns
    for col in obj_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Audit duplicates before cleaning.
    duplicate_rows = int(cleaned.duplicated().sum())
    duplicate_ids = int(cleaned["customerID"].duplicated().sum())
    if duplicate_rows > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Convert TotalCharges from text to numeric; blank strings become NaN.
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    blank_total_charges = int(cleaned["TotalCharges"].isna().sum())

    missing_tc_rows = cleaned[cleaned["TotalCharges"].isna()]
    missing_tc_all_tenure_zero = bool(
        (missing_tc_rows["tenure"] == 0).all() if blank_total_charges > 0 else True
    )
    missing_tc_churn_counts = missing_tc_rows["Churn"].value_counts().to_dict()

    # Customers with tenure == 0 have not completed a billing cycle yet,
    # so filling their blank TotalCharges with 0.0 keeps valid records.
    if missing_tc_all_tenure_zero and blank_total_charges > 0:
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0.0)
        total_charges_action = "Filled blank values with 0.0 (all affected rows had tenure == 0)."
    else:
        cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)
        total_charges_action = "Dropped rows with missing TotalCharges."

    # Make SeniorCitizen human-readable for analysis and dashboard filters.
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Ensure numeric columns have clean dtypes.
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)
    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype(float)

    # Add a convenient binary target column for aggregations and correlation analysis.
    cleaned["ChurnFlag"] = cleaned["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    # Add tenure bucket column for EDA charts and dashboard filtering.
    cleaned["TenureGroup"] = pd.cut(
        cleaned["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(str)

    # Final null check across all columns.
    remaining_nulls = int(cleaned.isna().sum().sum())

    audit_report = {
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "cleaned_rows": int(cleaned.shape[0]),
        "cleaned_columns": int(cleaned.shape[1]),
        "duplicate_rows_found": duplicate_rows,
        "duplicate_customer_ids": duplicate_ids,
        "blank_total_charges_found": blank_total_charges,
        "missing_tc_all_tenure_zero": missing_tc_all_tenure_zero,
        "missing_tc_churn_counts": missing_tc_churn_counts,
        "total_charges_action": total_charges_action,
        "remaining_null_values": remaining_nulls,
        "churn_counts": cleaned["Churn"].value_counts().to_dict(),
        "churn_rate_pct": round(float(cleaned["ChurnFlag"].mean() * 100), 2),
    }

    return cleaned, audit_report


def save_cleaned_data(df: pd.DataFrame, path: Path = CLEAN_DATA_PATH) -> Path:
    """Save the cleaned dataset to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_or_clean_data() -> Tuple[pd.DataFrame, Dict]:
    """Load raw data, clean it, save the cleaned CSV, and return (df, report)."""
    raw_df = load_raw_data()
    cleaned_df, report = clean_data(raw_df)
    save_cleaned_data(cleaned_df)
    return cleaned_df, report


if __name__ == "__main__":
    df_clean, audit = load_or_clean_data()
    print("Cleaning completed successfully.")
    for key, value in audit.items():
        print(f"  {key}: {value}")
    print(f"Saved cleaned file to: {CLEAN_DATA_PATH}")
