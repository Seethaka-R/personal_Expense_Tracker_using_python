"""
============================================================
data_generator.py — Synthetic Messy Bank Data Generator
============================================================
PURPOSE:
    Generates 1 year of realistic, intentionally messy bank transaction data.
    Simulates real-world issues: typos in merchant names, missing values,
    inconsistent date formats, duplicate entries, and currency noise.

WHY THIS MATTERS:
    Real FinTech pipelines never receive clean data. This script simulates
    the kind of export you'd get from a CSV bank statement — imperfect,
    noisy, and requiring proper ETL treatment before analysis.

OUTPUT:
    data/raw/transactions_raw.csv
============================================================
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

# ─────────────────────────────────────────────────────────
# CONFIGURATION — tweak these to change the dataset
# ─────────────────────────────────────────────────────────
RANDOM_SEED     = 42          # Reproducibility
NUM_RECORDS     = 500         # Total transactions for 1 year
START_DATE      = "2024-01-01"
END_DATE        = "2024-12-31"
MISSING_RATE    = 0.06        # 6% of records will have missing fields
DUPLICATE_RATE  = 0.03        # 3% duplicates (common in real exports)
OUTPUT_PATH     = os.path.join("data", "raw", "transactions_raw.csv")

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────────────────
# MERCHANT DATA — realistic names per spending category
# Each tuple: (clean_name, messy_variants, category_tag, avg_amount, std_dev)
# ─────────────────────────────────────────────────────────
MERCHANT_PROFILES = [
    # Food & Dining
    ("Swiggy",          ["swiggy", "SWIggy", "SWIGGY!", "Swiggyy", "swiggi"],        "food",         320,  150),
    ("Zomato",          ["Zomato", "zomato", "ZOMATO", "Zom4to", "zomatoo"],          "food",         280,  130),
    ("McDonald's",      ["mcdonalds", "Mc Donald", "McDonals", "MCDONALD'S"],         "food",         180,   80),
    ("Starbucks",       ["Starbacks", "STARBUCKS", "starbucks", "Strbucks"],          "food",         350,  120),
    ("BigBasket",       ["Big basket", "BIGBASKET", "bigbasket", "Big Baske"],        "food",         900,  400),

    # Transport
    ("Uber",            ["uber", "UBER", "Uber!", "Ube r", "UBer"],                   "transport",    220,  100),
    ("Ola",             ["ola", "OLA", "Ol4", "OLa cabs"],                            "transport",    180,   90),
    ("BMTC Bus",        ["bmtc", "BMTC", "Bmtc bus", "bmtcbus"],                      "transport",     30,   10),
    ("Indian Railways", ["IRCTC", "irctc", "Indian rail", "railways"],                "transport",    600,  400),
    ("Rapido",          ["rapido", "RAPIDO", "Rapido Bike", "Rap1do"],                "transport",    100,   50),

    # Utilities
    ("BESCOM",          ["bescom", "BESCOM", "Bescom Electric", "BESCOME"],            "utilities",    800,  200),
    ("Airtel",          ["airtel", "AIRTEL", "Airtle", "Airtell", "aitel"],           "utilities",    499,  100),
    ("Jio",             ["jio", "JIO", "Ji0", "Jio Recharge"],                        "utilities",    299,   50),
    ("ACT Fibernet",    ["ACT", "act fibernet", "ACTfibernet", "act"],                "utilities",    999,  200),
    ("Piped Gas",       ["piped gas", "GAS BILL", "Gas bill", "gas"],                 "utilities",    400,  150),

    # Shopping
    ("Amazon",          ["amazon", "AMAZON", "Amazn", "amazon.in", "Amazon In"],      "shopping",    1200,  800),
    ("Flipkart",        ["flipkart", "FLIPKART", "Flipkrt", "flip kart"],             "shopping",    1100,  700),
    ("Myntra",          ["myntra", "MYNTRA", "Myntr4", "Myntara"],                    "shopping",     900,  500),
    ("DMart",           ["dmart", "D-Mart", "DMART", "D Mart"],                       "shopping",    1500,  600),
    ("Croma",           ["croma", "CROMA", "Crom4", "Cromaa"],                        "shopping",    3000, 2000),

    # Entertainment
    ("Netflix",         ["netflix", "NETFLIX", "Net flix", "Netfl1x"],                "entertainment", 649,  100),
    ("Spotify",         ["spotify", "SPOTIFY", "Spotif", "spot1fy"],                  "entertainment", 119,   30),
    ("BookMyShow",      ["bookmyshow", "BMS", "Book My Show", "BOOKMYSHOW"],          "entertainment", 450,  200),
    ("YouTube Premium", ["youtube", "YOUTUBE", "YouTube Prem", "YT Premium"],         "entertainment", 139,   20),
    ("Disney+ Hotstar", ["hotstar", "HOTSTAR", "disney hotstar", "Hotst4r"],          "entertainment", 299,   50),

    # Healthcare
    ("Apollo Pharmacy", ["apollo", "APOLLO", "Apollo pharm", "apollo pharmacy"],      "healthcare",   500,  300),
    ("Practo",          ["practo", "PRACTO", "Practoo", "praacto"],                  "healthcare",   800,  400),
    ("1mg",             ["1mg", "1MG", "one mg", "1 mg"],                             "healthcare",   600,  350),

    # Education
    ("Udemy",           ["udemy", "UDEMY", "Udem y", "Udmey"],                        "education",    500,  300),
    ("Coursera",        ["coursera", "COURSERA", "Coursra", "cour sera"],             "education",    800,  400),

    # Income (positive amounts)
    ("Salary Credit",   ["SALARY", "salary credit", "Sal credit", "SALRY"],          "income",      60000, 2000),
    ("Freelance Pay",   ["freelance", "FREELANCE", "freelnace pay", "freelanc"],     "income",      15000, 5000),
]

# ─────────────────────────────────────────────────────────
# DATE FORMAT CHAOS — simulate different export formats
# ─────────────────────────────────────────────────────────
DATE_FORMATS = [
    "%Y-%m-%d",       # 2024-01-15
    "%d/%m/%Y",       # 15/01/2024
    "%m-%d-%Y",       # 01-15-2024
    "%d %b %Y",       # 15 Jan 2024
    "%Y/%m/%d",       # 2024/01/15
    "%d-%m-%Y",       # 15-01-2024
]


def generate_random_date(start: str, end: str) -> datetime:
    """Return a random datetime between start and end strings."""
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt   = datetime.strptime(end,   "%Y-%m-%d")
    delta    = end_dt - start_dt
    return start_dt + timedelta(days=random.randint(0, delta.days))


def format_date_messily(dt: datetime) -> str:
    """Apply a random date format to simulate messy exports."""
    fmt = random.choice(DATE_FORMATS)
    return dt.strftime(fmt)


def generate_amount(avg: float, std: float, is_income: bool) -> float:
    """
    Generate a transaction amount with Gaussian noise.
    Income amounts are positive; expenses are negative.
    Occasionally inserts a spending spike (anomaly).
    """
    amount = abs(np.random.normal(avg, std))
    # 3% chance of a spending spike (anomaly) for expense categories
    if not is_income and random.random() < 0.03:
        amount *= random.uniform(3.0, 6.0)  # spike: 3–6x normal
    return round(amount, 2) if is_income else round(-amount, 2)


def add_currency_noise(amount: float) -> str:
    """
    Some rows store amounts as strings with currency symbols —
    a common issue when copy-pasting from PDFs.
    """
    noise_type = random.random()
    if noise_type < 0.05:
        return f"₹{abs(amount)}"     # adds rupee symbol as string
    elif noise_type < 0.08:
        return f"INR {abs(amount)}"  # adds INR prefix
    else:
        return str(amount)           # normal numeric string


def generate_transactions() -> pd.DataFrame:
    """
    Core generator: builds the full transactions DataFrame row by row.
    Each transaction is drawn from a merchant profile with injected noise.
    """
    records = []

    for _ in range(NUM_RECORDS):
        # Pick a random merchant profile
        profile = random.choice(MERCHANT_PROFILES)
        clean_name, messy_variants, category, avg_amt, std_amt = profile

        is_income = (category == "income")

        # Build one transaction record
        transaction_date = generate_random_date(START_DATE, END_DATE)
        amount           = generate_amount(avg_amt, std_amt, is_income)

        record = {
            "date":        format_date_messily(transaction_date),  # messy date
            "description": random.choice(messy_variants),           # messy merchant name
            "amount":      add_currency_noise(amount),              # possibly string with symbol
            "category":    None,                                     # intentionally left blank (ETL fills it)
            "account":     random.choice(["HDFC Savings", "SBI Current", "Kotak", None]),  # missing sometimes
            "notes":       random.choice(["", None, "autopay", "UPI", "card", "EMI", ""]),
        }
        records.append(record)

    df = pd.DataFrame(records)

    # ── Inject Missing Values ──────────────────────────────
    # Randomly blank out fields to simulate export gaps
    for col in ["description", "amount", "account"]:
        mask = np.random.random(len(df)) < MISSING_RATE
        df.loc[mask, col] = None

    # ── Inject Duplicate Rows ─────────────────────────────
    # Real bank exports sometimes duplicate the last N entries
    n_duplicates = int(NUM_RECORDS * DUPLICATE_RATE)
    duplicate_rows = df.sample(n=n_duplicates, random_state=RANDOM_SEED)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    # ── Shuffle the whole dataset ─────────────────────────
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    return df


def save_raw_data(df: pd.DataFrame, path: str) -> None:
    """Save the generated DataFrame to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[✓] Raw data saved → {path}")
    print(f"    Rows generated : {len(df)}")
    print(f"    Columns        : {list(df.columns)}")
    print(f"\n[Preview — first 5 rows]")
    print(df.head().to_string())


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 1 — Generating Synthetic Messy Bank Data")
    print("=" * 55)

    df_raw = generate_transactions()
    save_raw_data(df_raw, OUTPUT_PATH)

    print("\n[✓] Data generation complete.")
    print(f"    Total records (with duplicates): {len(df_raw)}")
    print(f"    Missing values per column:\n{df_raw.isnull().sum().to_string()}")
