"""
============================================================
ml_engine.py — ML Engine: Anomaly Detection + Forecasting
============================================================
PURPOSE:
    Provides two core ML capabilities:
    1. ANOMALY DETECTION  — flags unusual spending spikes
    2. BUDGET FORECASTING — predicts next month's total spend

MODELS USED:
    Anomaly Detection:
      - Primary : Isolation Forest (sklearn) — unsupervised, handles outliers
                  well in high-dimensional tabular data
      - Fallback : Z-Score method — interpretable, fast, requires no training
      - Why both? Isolation Forest is industry standard for fraud/anomaly
                  detection in FinTech; Z-Score is the "explain to the PM" version.

    Forecasting:
      - Linear Regression on monthly aggregates (sklearn)
      - Rolling average as a confidence baseline
      - Why not ARIMA/Prophet? For a portfolio project, demonstrating that
        you know WHEN to use simple models is more impressive than always
        reaching for complex ones. Linear Regression on monthly totals is
        interpretable, fast, and sufficient for 12-point time series.

OUTPUTS (returned as Python objects, consumed by dashboard.py):
    - df with 'anomaly_flag', 'anomaly_score' columns added
    - forecast dict: {month, predicted_spend, lower, upper, method}
============================================================
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────
ISOLATION_FOREST_CONTAMINATION = 0.05   # expect ~5% anomalies
ZSCORE_THRESHOLD               = 2.5    # flag if |z| > 2.5
FORECAST_CONFIDENCE            = 0.15   # ±15% for confidence band


# ─────────────────────────────────────────────────────────
# ── PART 1: ANOMALY DETECTION ────────────────────────────
# ─────────────────────────────────────────────────────────

def build_anomaly_features(df_expenses: pd.DataFrame) -> np.ndarray:
    """
    Engineer features for the anomaly detector from the expenses DataFrame.
    We use multiple signals so the model can distinguish true anomalies
    from naturally high-spend categories (e.g. rent is large but not anomalous).

    Features:
        - abs_amount      : raw transaction size
        - rolling_7d      : 7-day rolling mean (context: is this unusual for this period?)
        - amount_vs_rolling: ratio of transaction to rolling average (spike detector)
        - month           : seasonality (Dec spending is higher — model should know)
        - day_of_week_num : some categories spike on weekends
    """
    df = df_expenses.copy()

    # Guard: rolling_7d might be 0 → avoid division by zero
    df["rolling_7d"] = df["rolling_7d"].replace(0, df["rolling_7d"].median())
    df["rolling_7d"] = df["rolling_7d"].fillna(df["abs_amount"].median())

    df["amount_vs_rolling"] = df["abs_amount"] / df["rolling_7d"]

    # Day of week as numeric
    day_map = {
        "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
        "Friday": 4, "Saturday": 5, "Sunday": 6
    }
    df["day_of_week_num"] = df["day_of_week"].map(day_map).fillna(3).astype(int)

    feature_cols = ["abs_amount", "rolling_7d", "amount_vs_rolling", "month", "day_of_week_num"]
    X = df[feature_cols].fillna(0).values

    return X


def detect_anomalies_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    """
    Isolation Forest Anomaly Detection.

    Algorithm intuition:
        - Randomly partition features; anomalies are isolated in fewer splits
        - contamination=0.05 means we expect ~5% of data to be anomalous
        - Returns -1 for anomalies, 1 for normal — we convert to boolean flag

    Industry use:
        - Used by Stripe, PayPal, banks for transaction anomaly scoring
        - Scales well to millions of rows (O(n log n))
        - No labeled data needed (unsupervised)
    """
    df_expenses = df[df["is_expense"]].copy()

    if len(df_expenses) < 10:
        df["anomaly_flag"]  = False
        df["anomaly_score"] = 0.0
        return df

    X = build_anomaly_features(df_expenses)

    # Scale features — IsolationForest is scale-sensitive for path-length calc
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=ISOLATION_FOREST_CONTAMINATION,
        random_state=42,
        n_estimators=100,
        max_samples="auto",
    )
    predictions     = model.fit_predict(X_scaled)     # -1 = anomaly, 1 = normal
    anomaly_scores  = model.score_samples(X_scaled)   # negative: lower = more anomalous

    # Map back to original df index
    expense_index = df_expenses.index

    df.loc[expense_index, "anomaly_flag"]  = predictions == -1
    df.loc[expense_index, "anomaly_score"] = -anomaly_scores  # invert: higher = more anomalous

    # Fill non-expense rows
    df["anomaly_flag"]  = df["anomaly_flag"].fillna(False).astype(bool)
    df["anomaly_score"] = df["anomaly_score"].fillna(0.0)

    n_anomalies = df["anomaly_flag"].sum()
    print(f"  [IsolationForest] Anomalies detected: {n_anomalies} / {len(df_expenses)} expenses")

    return df


def detect_anomalies_zscore(df: pd.DataFrame, threshold: float = ZSCORE_THRESHOLD) -> pd.DataFrame:
    """
    Z-Score Anomaly Detection — Fallback / Comparison Method.

    Algorithm intuition:
        - Compute how many standard deviations each transaction is from the mean
        - Flag if |z| > threshold (default 2.5 — tighter than the usual 3)
        - Applied per-category so a ₹3000 Croma purchase isn't flagged
          just because most food transactions are ₹300

    When to prefer this over Isolation Forest:
        - When you need human-interpretable thresholds
        - When the dataset is small (< 50 rows per group)
        - When a compliance team needs to audit the logic
    """
    df_expenses = df[df["is_expense"]].copy()
    df["zscore_flag"] = False

    for category, group in df_expenses.groupby("category"):
        if len(group) < 3:
            continue  # too few points for meaningful z-score

        z_scores = np.abs(stats.zscore(group["abs_amount"]))
        flagged_idx = group.index[z_scores > threshold]
        df.loc[flagged_idx, "zscore_flag"] = True

    # Consensus flag: mark as anomaly if EITHER method flags it
    if "anomaly_flag" in df.columns:
        df["anomaly_flag"] = df["anomaly_flag"] | df["zscore_flag"]
    else:
        df["anomaly_flag"] = df["zscore_flag"]

    df["zscore_flag"] = df["zscore_flag"].fillna(False).astype(bool)

    n_zscore = df["zscore_flag"].sum()
    print(f"  [Z-Score]          Anomalies detected: {n_zscore} (consensus with IsoForest applied)")

    return df


def run_anomaly_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master anomaly detection pipeline.
    Runs both methods and returns the df with anomaly columns added.
    """
    print("\n[ML] Running Anomaly Detection...")
    df = detect_anomalies_isolation_forest(df)
    df = detect_anomalies_zscore(df)
    return df


# ─────────────────────────────────────────────────────────
# ── PART 2: BUDGET FORECASTING ───────────────────────────
# ─────────────────────────────────────────────────────────

def build_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate daily transactions into a monthly spending series.
    This is the time series that Linear Regression will learn from.

    Returns a DataFrame with:
        month_num (1–12), total_spend, avg_daily_spend, transaction_count
    """
    expenses = df[df["is_expense"]].copy()

    monthly = (
        expenses
        .groupby("month")
        .agg(
            total_spend      = ("abs_amount", "sum"),
            avg_daily_spend  = ("abs_amount", "mean"),
            transaction_count= ("abs_amount", "count"),
        )
        .reset_index()
        .rename(columns={"month": "month_num"})
        .sort_values("month_num")
    )

    return monthly


def forecast_next_month_linear(monthly: pd.DataFrame) -> dict:
    """
    Linear Regression Forecast.

    Approach:
        - X = [month_num, transaction_count, rolling_mean_3m]
        - y = total_spend
        - Predict month 13 (next month after Dec → Jan of next year)

    Confidence interval:
        - Using residual standard deviation of training predictions
        - This is a heuristic CI — not a true statistical interval —
          but it's honest and useful for a budgeting context.

    Returns:
        dict with predicted amount, confidence band, and model metadata.
    """
    if len(monthly) < 3:
        return {"error": "Not enough monthly data for regression"}

    # Feature engineering for regression
    monthly = monthly.copy()
    monthly["rolling_3m"] = monthly["total_spend"].rolling(window=3, min_periods=1).mean()

    X_train = monthly[["month_num", "transaction_count", "rolling_3m"]].values
    y_train = monthly["total_spend"].values

    # Scale features
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_scaled, y_train)

    # Compute training residuals for CI
    y_pred_train = model.predict(X_scaled)
    residuals    = y_train - y_pred_train
    residual_std = np.std(residuals)

    # Build next-month feature vector
    next_month_num      = monthly["month_num"].max() + 1
    next_txn_count      = monthly["transaction_count"].mean()  # assume avg activity
    next_rolling_mean   = monthly["total_spend"].tail(3).mean()

    X_next = np.array([[next_month_num, next_txn_count, next_rolling_mean]])
    X_next_scaled = scaler.transform(X_next)

    predicted = float(model.predict(X_next_scaled)[0])
    predicted = max(predicted, 0)  # spending can't be negative

    # Confidence band: ±1 residual std + 15% buffer
    lower = max(0, predicted - residual_std - predicted * FORECAST_CONFIDENCE)
    upper = predicted + residual_std + predicted * FORECAST_CONFIDENCE

    # R² score on training data
    ss_res = np.sum((y_train - y_pred_train) ** 2)
    ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
    r2     = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    return {
        "method"              : "Linear Regression",
        "next_month_num"      : int(next_month_num),
        "predicted_spend"     : round(predicted, 2),
        "lower_bound"         : round(lower, 2),
        "upper_bound"         : round(upper, 2),
        "model_r2"            : round(r2, 4),
        "residual_std"        : round(residual_std, 2),
        "training_months"     : len(monthly),
        "monthly_series"      : monthly,       # for the forecast chart
    }


def forecast_rolling_average(monthly: pd.DataFrame) -> dict:
    """
    Rolling Average Forecast — simple baseline method.
    Uses the last 3 months' average as the next month's prediction.
    Useful as a sanity-check against the regression model.
    """
    last_3 = monthly["total_spend"].tail(3)
    predicted = float(last_3.mean())
    std       = float(last_3.std()) if len(last_3) > 1 else predicted * 0.1

    return {
        "method"         : "Rolling 3-Month Average",
        "predicted_spend": round(predicted, 2),
        "lower_bound"    : round(max(0, predicted - std), 2),
        "upper_bound"    : round(predicted + std, 2),
    }


def run_forecasting(df: pd.DataFrame) -> dict:
    """
    Master forecasting pipeline.
    Returns a unified forecast result dict used by the dashboard.
    """
    print("\n[ML] Running Budget Forecasting...")

    monthly = build_monthly_series(df)
    print(f"  Monthly data points : {len(monthly)}")
    print(f"  Total spend range   : ₹{monthly['total_spend'].min():,.0f} – ₹{monthly['total_spend'].max():,.0f}")

    lr_forecast  = forecast_next_month_linear(monthly)
    ra_forecast  = forecast_rolling_average(monthly)

    print(f"  [Linear Regression] Predicted: ₹{lr_forecast.get('predicted_spend', 0):,.0f}  (R²={lr_forecast.get('model_r2', 0):.3f})")
    print(f"  [Rolling Average]   Predicted: ₹{ra_forecast['predicted_spend']:,.0f}")

    return {
        "monthly_series"    : monthly,
        "linear_regression" : lr_forecast,
        "rolling_average"   : ra_forecast,
    }


# ─────────────────────────────────────────────────────────
# ── PART 3: SUMMARY ANALYTICS ────────────────────────────
# ─────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Compute the top-line KPIs displayed on the dashboard.
    Centralising these here keeps the dashboard code clean.
    """
    expenses = df[df["is_expense"]]
    income   = df[df["is_income"]]

    total_spend     = expenses["abs_amount"].sum()
    total_income    = income["abs_amount"].sum()
    net_savings     = total_income - total_spend
    savings_rate    = (net_savings / total_income * 100) if total_income > 0 else 0

    top_category    = (
        expenses.groupby("category")["abs_amount"]
        .sum()
        .idxmax()
        if not expenses.empty else "N/A"
    )
    avg_daily_spend = expenses.groupby("date")["abs_amount"].sum().mean()

    n_anomalies     = int(df.get("anomaly_flag", pd.Series(False)).sum()) if "anomaly_flag" in df.columns else 0

    return {
        "total_spend"    : round(total_spend,     2),
        "total_income"   : round(total_income,    2),
        "net_savings"    : round(net_savings,     2),
        "savings_rate"   : round(savings_rate,    1),
        "top_category"   : top_category,
        "avg_daily_spend": round(avg_daily_spend, 2),
        "n_transactions" : len(expenses),
        "n_anomalies"    : n_anomalies,
    }


def run_ml_engine(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """
    Single entry point for the full ML pipeline.
    Called by main.py and dashboard.py.

    Returns:
        df_with_flags  : original df + anomaly columns
        forecast_result: forecast dict from run_forecasting()
        kpis           : KPI dict from compute_kpis()
    """
    print("=" * 55)
    print("  STEP 3 — ML Engine: Anomaly Detection + Forecasting")
    print("=" * 55)

    df_flagged      = run_anomaly_detection(df)
    forecast_result = run_forecasting(df_flagged)
    kpis            = compute_kpis(df_flagged)

    print(f"\n[KPIs Computed]")
    for k, v in kpis.items():
        print(f"  {k:<18}: {v}")

    print("\n[✓] ML engine complete.")
    return df_flagged, forecast_result, kpis


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.etl_pipeline import load_clean_data
    import os

    processed_path = os.path.join("data", "processed", "transactions_clean.csv")

    if not os.path.exists(processed_path):
        print("[!] Clean data not found. Run etl_pipeline.py first.")
    else:
        df_clean = load_clean_data(processed_path)
        df_flagged, forecast, kpis = run_ml_engine(df_clean)

        print("\n[Anomaly Sample]")
        anomalies = df_flagged[df_flagged["anomaly_flag"]][
            ["date", "description", "category", "abs_amount", "anomaly_score"]
        ].sort_values("anomaly_score", ascending=False).head(10)
        print(anomalies.to_string())

        print(f"\n[Forecast — Linear Regression]")
        lr = forecast["linear_regression"]
        print(f"  Predicted Next Month Spend: ₹{lr['predicted_spend']:,.0f}")
        print(f"  Confidence Band: ₹{lr['lower_bound']:,.0f} – ₹{lr['upper_bound']:,.0f}")
        print(f"  Model R²: {lr.get('model_r2', 0)}")
