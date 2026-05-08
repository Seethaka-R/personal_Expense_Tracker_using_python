"""
============================================================
main.py — Project Entry Point
============================================================
PURPOSE:
    Unified entry point for both:
    A) CLI mode  : python main.py --pipeline
       Runs data generator → ETL → ML engine in sequence.
       Useful for automated runs and CI/CD pipelines.

    B) Streamlit : streamlit run main.py
       Launches the interactive dashboard.
       Streamlit detects this and calls render_dashboard().

USAGE:
    # Run full pipeline via terminal:
    python main.py --pipeline

    # Launch interactive dashboard:
    streamlit run main.py

    # Run pipeline then immediately open dashboard:
    python main.py --pipeline && streamlit run main.py
============================================================
"""

import sys
import os
import argparse

# ── Ensure src/ is importable from the project root ──────
sys.path.insert(0, os.path.dirname(__file__))


def run_cli_pipeline():
    """
    CLI Mode: runs the full data pipeline end-to-end.
    Useful for verifying each stage works before launching the dashboard.
    Also creates the outputs/ directory with a summary CSV.
    """
    from src.data_generator import generate_transactions, save_raw_data, OUTPUT_PATH
    from src.etl_pipeline   import run_etl_pipeline
    from src.ml_engine      import run_ml_engine

    print("\n" + "=" * 60)
    print("  PERSONAL EXPENSE TRACKER — Full Pipeline Run")
    print("=" * 60)

    # ── Stage 1: Generate synthetic data ─────────────────
    print("\n[STAGE 1/3] Data Generation")
    df_raw = generate_transactions()
    save_raw_data(df_raw, OUTPUT_PATH)

    # ── Stage 2: ETL pipeline ────────────────────────────
    print("\n[STAGE 2/3] ETL Pipeline")
    df_clean = run_etl_pipeline()

    # ── Stage 3: ML engine ───────────────────────────────
    print("\n[STAGE 3/3] ML Engine")
    df_flagged, forecast, kpis = run_ml_engine(df_clean)

    # ── Save outputs ─────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)

    # Anomaly report
    anomalies = df_flagged[df_flagged["anomaly_flag"]][[
        "date", "description", "category", "abs_amount", "anomaly_score"
    ]].sort_values("anomaly_score", ascending=False)

    anomaly_path = os.path.join("outputs", "anomaly_report.csv")
    anomalies.to_csv(anomaly_path, index=False)

    # Category summary
    expenses = df_flagged[df_flagged["is_expense"]]
    cat_summary = (
        expenses.groupby("category")
        .agg(
            total_spend      =("abs_amount", "sum"),
            avg_transaction  =("abs_amount", "mean"),
            transaction_count=("abs_amount", "count"),
        )
        .round(2)
        .reset_index()
    )
    summary_path = os.path.join("outputs", "category_summary.csv")
    cat_summary.to_csv(summary_path, index=False)

    # ── Print final summary ───────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE — Summary")
    print("=" * 60)
    print(f"\n  Total Spend     : ₹{kpis['total_spend']:>12,.2f}")
    print(f"  Total Income    : ₹{kpis['total_income']:>12,.2f}")
    print(f"  Net Savings     : ₹{kpis['net_savings']:>12,.2f}")
    print(f"  Savings Rate    : {kpis['savings_rate']:>11.1f}%")
    print(f"  Anomalies Found : {kpis['n_anomalies']:>12}")
    print(f"  Transactions    : {kpis['n_transactions']:>12}")

    lr = forecast["linear_regression"]
    print(f"\n  Forecast (Next Month): ₹{lr.get('predicted_spend', 0):,.0f}")
    print(f"  Forecast R²          : {lr.get('model_r2', 0):.4f}")

    print(f"\n  Reports saved:")
    print(f"    {anomaly_path}")
    print(f"    {summary_path}")
    print(f"\n  To launch dashboard: streamlit run main.py")
    print("=" * 60)


def run_streamlit_dashboard():
    """
    Streamlit Mode: renders the interactive dashboard.
    This is called automatically when Streamlit runs this file.
    """
    from src.dashboard import render_dashboard
    render_dashboard()


# ─────────────────────────────────────────────────────────
# ENTRY POINT DETECTION
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Parse CLI arguments
    parser = argparse.ArgumentParser(
        description="Personal Expense Tracker — Pipeline Runner",
        epilog="To launch dashboard: streamlit run main.py"
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Run the full data pipeline (generator → ETL → ML) in CLI mode"
    )
    args = parser.parse_args()

    if args.pipeline:
        run_cli_pipeline()
    else:
        run_streamlit_dashboard()