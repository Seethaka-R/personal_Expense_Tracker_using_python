"""
============================================================
etl_pipeline.py — ETL Pipeline: Extract, Transform, Load
============================================================
PURPOSE:
    Loads the raw messy CSV, applies a full cleaning pipeline,
    categorizes transactions using keyword mapping, and saves
    a clean, analysis-ready dataset.

PIPELINE STAGES:
    E — Extract  : Read raw CSV, log shape and issues
    T — Transform : Fix dates, clean amounts, drop dupes,
                    handle nulls, standardize text, categorize
    L — Load     : Save processed CSV to data/processed/

WHY EACH STEP EXISTS:
    - Date normalization   → ML models need consistent datetime features
    - Amount cleaning      → Removes ₹/INR prefixes that break numeric ops
    - Duplicate removal    → Prevents double-counting in aggregations
    - Null handling        → Prevents NaN propagation in Pandas groupbys
    - Text standardization → Enables reliable keyword matching
    - Categorization       → Adds the business logic layer (rule-based NLP)

OUTPUT:
    data/processed/transactions_clean.csv
============================================================
"""

import pandas as pd
import numpy as np
import re
import os
from datetime import datetime

# ─────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────
RAW_PATH       = os.path.join("data", "raw",       "transactions_raw.csv")
PROCESSED_PATH = os.path.join("data", "processed", "transactions_clean.csv")

# ─────────────────────────────────────────────────────────
# CATEGORY KEYWORD MAP
# Rule-based categorization: maps merchant keywords → category
# This simulates the rule engines used by apps like YNAB or Mint.
# ─────────────────────────────────────────────────────────
CATEGORY_RULES = {
    "food": [
        "swiggy", "zomato", "mcdonalds", "mcdonald", "starbucks",
        "bigbasket", "big basket", "dominos", "burger king", "kfc",
        "subway", "pizza", "restaurant", "cafe", "food", "grocery",
        "dmart", "d-mart", "d mart", "nature's basket",
    ],
    "transport": [
        "uber", "ola", "bmtc", "rapido", "irctc", "railways",
        "railway", "metro", "bus", "auto", "taxi", "cab", "petrol",
        "fuel", "namma metro",
    ],
    "utilities": [
        "bescom", "airtel", "jio", "act", "fibernet", "electricity",
        "water", "gas", "broadband", "wifi", "internet", "postpaid",
        "prepaid", "recharge", "piped",
    ],
    "shopping": [
        "amazon", "flipkart", "myntra", "ajio", "meesho", "croma",
        "reliance digital", "nykaa", "shopping", "store", "mart",
    ],
    "entertainment": [
        "netflix", "spotify", "bookmyshow", "bms", "youtube",
        "hotstar", "disney", "prime video", "zee5", "sonyliv",
        "gaming", "steam", "cinema",
    ],
    "healthcare": [
        "apollo", "practo", "1mg", "medplus", "netmeds",
        "pharmacy", "hospital", "clinic", "doctor", "medical",
        "health", "diagnostic",
    ],
    "education": [
        "udemy", "coursera", "linkedin learning", "skillshare",
        "edx", "byju", "unacademy", "books", "course", "tutorial",
    ],
    "income": [
        "salary", "credit", "freelance", "payment received",
        "transfer in", "refund", "cashback", "dividend",
    ],
}


# ─────────────────────────────────────────────────────────
# STAGE 1: EXTRACT
# ─────────────────────────────────────────────────────────
def extract(path: str) -> pd.DataFrame:
    """
    Load the raw CSV and log basic data quality metrics.
    This is the 'E' in ETL.
    """
    print("\n[EXTRACT] Loading raw data...")
    df = pd.read_csv(path, dtype=str)  # Load everything as str to avoid auto-parsing errors

    print(f"  Rows loaded        : {len(df)}")
    print(f"  Columns            : {list(df.columns)}")
    print(f"  Missing values     :\n{df.isnull().sum().to_string()}")
    print(f"  Duplicate rows     : {df.duplicated().sum()}")

    return df


# ─────────────────────────────────────────────────────────
# STAGE 2: TRANSFORM — individual cleaning functions
# ─────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop fully duplicate rows. In real bank data these come from
    double exports or system retries on failed transactions.
    """
    before = len(df)
    df = df.drop_duplicates()
    after  = len(df)
    print(f"  [dedup] Removed {before - after} duplicate rows. Remaining: {after}")
    return df.reset_index(drop=True)


def parse_date(date_str: str) -> pd.Timestamp | None:
    """
    Try to parse a date string using multiple known formats.
    Returns None (NaT) if none match — these rows get dropped later.
    This handles the mixed-format date chaos from data_generator.py.
    """
    if pd.isna(date_str) or str(date_str).strip() == "":
        return None

    DATE_FORMATS = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%d %b %Y",
        "%Y/%m/%d",
        "%d-%m-%Y",
    ]

    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except ValueError:
            continue

    return None   # unparseable date → NaT


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply date parsing to the 'date' column.
    Rows with unresolvable dates are dropped.
    Also adds: year, month, month_name, week columns for groupby analytics.
    """
    print("  [dates] Normalizing date formats...")

    df["date"] = df["date"].apply(parse_date)
    df["date"] = pd.to_datetime(df["date"])  # convert to Timestamp

    before = len(df)
    df = df.dropna(subset=["date"])          # drop rows where date couldn't be parsed
    print(f"    Unparseable dates dropped: {before - len(df)}")

    # Derived time features for analytics
    df["year"]       = df["date"].dt.year
    df["month"]      = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b %Y")   # e.g. "Jan 2024"
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"]= df["date"].dt.day_name()

    return df


def clean_amount(amount_str) -> float | None:
    """
    Clean the amount field:
      - Strip currency symbols (₹, INR, $)
      - Remove commas (e.g., "1,200.00" → 1200.00)
      - Convert to float
      - Return None for values that can't be parsed (handled downstream)
    """
    if pd.isna(amount_str) or str(amount_str).strip() in ["", "None", "nan"]:
        return None

    # Remove known currency prefixes and whitespace
    cleaned = str(amount_str).strip()
    cleaned = re.sub(r"[₹$€£]", "", cleaned)          # remove currency symbols
    cleaned = re.sub(r"\bINR\b", "", cleaned, flags=re.IGNORECASE)  # remove "INR"
    cleaned = cleaned.replace(",", "")                  # remove thousand separators
    cleaned = cleaned.strip()

    try:
        return float(cleaned)
    except ValueError:
        return None


def normalize_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply amount cleaning. Rows with missing/unparseable amounts
    get the median imputed (conservative approach for spending estimates).
    Income rows (positive) and expense rows (negative) are kept distinct.
    """
    print("  [amounts] Cleaning and imputing amount values...")

    df["amount"] = df["amount"].apply(clean_amount)

    # Impute missing amounts with median of their sign group (income vs expense)
    median_expense = df[df["amount"] < 0]["amount"].median()
    median_income  = df[df["amount"] > 0]["amount"].median()

    # Fallback: if median can't be computed, use -500 (typical small expense)
    if pd.isna(median_expense):
        median_expense = -500.0
    if pd.isna(median_income):
        median_income = 60000.0

    missing_mask = df["amount"].isna()
    print(f"    Imputing {missing_mask.sum()} missing amounts with group median")

    df.loc[missing_mask, "amount"] = median_expense  # conservative: treat as expense

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    return df


def clean_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the description/merchant name field:
      - Strip leading/trailing whitespace
      - Lowercase everything
      - Remove special characters (!, @, #, digits embedded in names)
      - Fill missing descriptions with "unknown"
    This is critical for keyword-based categorization to work reliably.
    """
    print("  [descriptions] Standardizing merchant names...")

    df["description"] = df["description"].fillna("unknown")

    # Lowercase and strip
    df["description"] = df["description"].str.lower().str.strip()

    # Remove special characters but keep letters, spaces, digits
    df["description"] = df["description"].apply(
        lambda x: re.sub(r"[^a-z0-9\s]", "", str(x))
    )

    # Collapse multiple spaces into one
    df["description"] = df["description"].apply(
        lambda x: re.sub(r"\s+", " ", x).strip()
    )

    return df


def clean_account(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing account names with 'Unknown Account'."""
    df["account"] = df["account"].fillna("Unknown Account").str.strip()
    return df


def clean_notes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the notes field."""
    df["notes"] = df["notes"].fillna("").str.strip()
    return df


def categorize_transaction(description: str) -> str:
    """
    Rule-based categorizer: scans description for keywords
    defined in CATEGORY_RULES and returns the first match.
    Falls back to 'other' if no keyword matches.

    In a production system this would be replaced by a fine-tuned
    text classifier, but rule-based is transparent and auditable.
    """
    for category, keywords in CATEGORY_RULES.items():
        for keyword in keywords:
            if keyword in description:
                return category
    return "other"


def apply_categorization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply categorization to every row.
    The 'category' column was intentionally left blank in the raw data.
    """
    print("  [categorize] Applying rule-based categorization...")

    df["category"] = df["description"].apply(categorize_transaction)

    category_counts = df["category"].value_counts()
    print(f"    Category distribution:\n{category_counts.to_string()}")

    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add business-logic columns used by the ML engine and dashboard:
      - abs_amount   : absolute value for anomaly detection
      - is_expense   : boolean flag
      - is_income    : boolean flag
      - rolling_7d   : 7-day rolling average of spending (per row order by date)
    """
    print("  [features] Adding derived analytics features...")

    df = df.sort_values("date").reset_index(drop=True)

    df["abs_amount"] = df["amount"].abs()
    df["is_expense"] = df["amount"] < 0
    df["is_income"]  = df["amount"] > 0

    # Rolling 7-day spending average (expenses only)
    expense_mask = df["is_expense"]
    df.loc[expense_mask, "rolling_7d"] = (
        df.loc[expense_mask, "abs_amount"]
        .rolling(window=7, min_periods=1)
        .mean()
        .values
    )
    df["rolling_7d"] = df["rolling_7d"].fillna(0)

    return df


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master transform function — runs all cleaning steps in sequence.
    Order matters:
      1. Remove duplicates first (reduces noise in all subsequent steps)
      2. Dates (needed for time features)
      3. Amounts (needed for derived features)
      4. Descriptions (needed for categorization)
      5. Supporting fields
      6. Categorization (depends on clean descriptions)
      7. Derived features (depends on clean amounts + dates)
    """
    print("\n[TRANSFORM] Running cleaning pipeline...")

    df = remove_duplicates(df)
    df = normalize_dates(df)
    df = normalize_amounts(df)
    df = clean_descriptions(df)
    df = clean_account(df)
    df = clean_notes(df)
    df = apply_categorization(df)
    df = add_derived_features(df)

    # ── Final column ordering for clean output ──────────────
    output_cols = [
        "date", "year", "month", "month_name", "week", "day_of_week",
        "description", "category", "amount", "abs_amount",
        "is_expense", "is_income", "rolling_7d",
        "account", "notes",
    ]
    # Keep only columns that exist (safety check)
    output_cols = [c for c in output_cols if c in df.columns]
    df = df[output_cols]

    print(f"\n[TRANSFORM] Pipeline complete.")
    print(f"  Final shape : {df.shape}")
    print(f"  Date range  : {df['date'].min().date()} → {df['date'].max().date()}")

    return df


# ─────────────────────────────────────────────────────────
# STAGE 3: LOAD
# ─────────────────────────────────────────────────────────
def load(df: pd.DataFrame, path: str) -> None:
    """
    Save the cleaned DataFrame to a CSV.
    This is the 'L' in ETL — the data is now ready for downstream use.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n[LOAD] Clean data saved → {path}")
    print(f"  Rows in final dataset : {len(df)}")
    print(f"\n[Preview — first 5 rows of clean data]")
    print(df.head().to_string())


# ─────────────────────────────────────────────────────────
# PUBLIC API — used by main.py and dashboard.py
# ─────────────────────────────────────────────────────────
def run_etl_pipeline(
    raw_path:       str = RAW_PATH,
    processed_path: str = PROCESSED_PATH
) -> pd.DataFrame:
    """
    Single entry point that runs the full ETL pipeline.
    Returns the cleaned DataFrame (so the dashboard can use it directly
    without re-reading from disk).
    """
    print("=" * 55)
    print("  STEP 2 — ETL Pipeline: Extract → Transform → Load")
    print("=" * 55)

    df_raw   = extract(raw_path)
    df_clean = transform(df_raw)
    load(df_clean, processed_path)

    print("\n[✓] ETL pipeline complete.")
    return df_clean


def load_clean_data(path: str = PROCESSED_PATH) -> pd.DataFrame:
    """
    Convenience loader: reads the already-processed CSV
    with correct dtypes. Used by the dashboard and ML engine
    when re-running without re-doing ETL.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df["is_expense"] = df["is_expense"].astype(bool)
    df["is_income"]  = df["is_income"].astype(bool)
    return df


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_clean = run_etl_pipeline()

    print("\n[Summary Statistics — Expenses]")
    expenses = df_clean[df_clean["is_expense"]]
    print(expenses.groupby("category")["abs_amount"].agg(["count", "sum", "mean"]).round(2).to_string())
