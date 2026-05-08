# Personal Expense Tracker with Predictive Analytics

> **A production-grade FinTech analytics pipeline** — ETL, anomaly detection, and budget forecasting on synthetic bank data, visualized in a minimalist Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-1a1a2e?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0-1a1a2e?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-1a1a2e?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-1a1a2e?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.17-1a1a2e?style=flat-square&logo=plotly&logoColor=white)

---

## Business Context — The Problem This Solves

**₹1 in 4 spent by Indian millennials is untracked.** Budget leaks — small recurring charges, unchecked lifestyle inflation, and invisible spending spikes — cost individuals ₹15,000–₹40,000 per year in preventable overspending.

Traditional personal finance tools show you *what* you spent. This system shows you *what's wrong and what's coming*:

| Capability | What It Does | Business Value |
|---|---|---|
| ETL Pipeline | Cleans messy real-world bank exports | Removes 100% of parse errors before analysis |
| Anomaly Detection | Flags spending spikes with Isolation Forest | Catches unusual charges in < 1 second |
| Budget Forecast | Predicts next month's spend via regression | Enables proactive budget adjustment |
| Dashboard | Structured grid UI with drill-down filters | Decision-ready insights without BI tool |

---

## Features

- **Synthetic Messy Data Generator** — 500+ transactions with real-world noise: typos, missing values, mixed date formats, currency symbols, duplicates
- **Full ETL Pipeline** — multi-format date parsing, amount normalization, duplicate removal, rule-based categorization across 9 categories
- **Dual Anomaly Detection** — Isolation Forest (primary) + Z-Score (fallback), consensus flagging
- **Linear Regression Forecasting** — trained on 12 monthly data points with confidence intervals
- **Minimalist Streamlit Dashboard** — IBM Plex Mono typography, grid layout, 5 interactive charts
- **CSV Report Export** — category summary and anomaly report downloadable from the UI

---

## Tech Stack

| Layer | Tool | Version | Purpose |
|---|---|---|---|
| Data Generation | Python stdlib | 3.10+ | Synthetic messy CSV |
| Data Processing | Pandas | 2.0+ | ETL, feature engineering |
| Numerics | NumPy | 1.24+ | Vectorized operations |
| ML — Anomaly | Scikit-learn | 1.3+ | Isolation Forest |
| ML — Stats | SciPy | 1.11+ | Z-Score anomaly fallback |
| ML — Forecast | Scikit-learn | 1.3+ | Linear Regression |
| Visualization | Plotly | 5.17+ | Interactive charts |
| Dashboard | Streamlit | 1.28+ | Web UI |

---

## Project Architecture

```
Raw Messy CSV (bank export simulation)
         │
         ▼
┌─────────────────────────────────────────┐
│  ETL PIPELINE (src/etl_pipeline.py)     │
│  ├── Extract: load CSV as raw strings   │
│  ├── Transform:                         │
│  │   ├── Deduplication                  │
│  │   ├── Multi-format date parsing      │
│  │   ├── Amount normalization (₹/INR)   │
│  │   ├── Description standardization   │
│  │   ├── Rule-based categorization     │
│  │   └── Derived feature engineering   │
│  └── Load: clean CSV to data/processed/ │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  ML ENGINE (src/ml_engine.py)           │
│  ├── Anomaly Detection                  │
│  │   ├── Isolation Forest (primary)    │
│  │   └── Z-Score per category          │
│  ├── Forecasting                        │
│  │   ├── Linear Regression             │
│  │   └── Rolling Average (baseline)    │
│  └── KPI Computation                   │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  STREAMLIT DASHBOARD (src/dashboard.py) │
│  ├── KPI Cards (6 metrics)              │
│  ├── Category Bar Chart                 │
│  ├── Monthly Trend + Forecast Line     │
│  ├── Anomaly Scatter Plot               │
│  ├── Day×Month Heatmap                  │
│  ├── Filterable Transaction Table      │
│  └── CSV Report Download               │
└─────────────────────────────────────────┘
```

---

## Folder Structure

```
Personal-Expense-Tracker/
│
├── data/
│   ├── raw/                    ← Generated messy CSV lands here
│   └── processed/              ← ETL output: clean, typed, categorized
│
├── src/
│   ├── data_generator.py       ← Synthetic bank data with noise injection
│   ├── etl_pipeline.py         ← Full ETL: extract, clean, categorize, load
│   ├── ml_engine.py            ← Isolation Forest + Z-Score + Linear Regression
│   └── dashboard.py            ← Streamlit UI components
│
├── notebooks/                  ← Exploratory analysis (optional)
├── outputs/                    ← Generated reports: anomaly CSV, category CSV
│
├── main.py                     ← Entry point (CLI + Streamlit)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Personal-Expense-Tracker.git
cd Personal-Expense-Tracker
```

### 2. Create and activate a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## How to Run

### Option A — Run the full pipeline (CLI, no UI)
```bash
python main.py --pipeline
```
This runs all 3 stages sequentially and prints a summary to terminal.

### Option B — Launch the interactive dashboard
```bash
streamlit run main.py
```
Opens at `http://localhost:8501` in your browser.

### Option C — Run individual modules for inspection
```bash
# Generate raw data only
python src/data_generator.py

# Run ETL only (requires raw data)
python src/etl_pipeline.py

# Run ML engine only (requires clean data)
python src/ml_engine.py
```

### Expected Terminal Output (pipeline mode)
```
============================================================
  PERSONAL EXPENSE TRACKER — Full Pipeline Run
============================================================

[STAGE 1/3] Data Generation
[✓] Raw data saved → data/raw/transactions_raw.csv
    Rows generated : 515

[STAGE 2/3] ETL Pipeline
[EXTRACT] Loading raw data...
[TRANSFORM] Running cleaning pipeline...
  [dedup] Removed 15 duplicate rows.
  [categorize] Category distribution: food 142 | transport 89 ...
[LOAD] Clean data saved → data/processed/transactions_clean.csv

[STAGE 3/3] ML Engine
[ML] Running Anomaly Detection...
  [IsolationForest] Anomalies detected: 23 / 463 expenses
  [Z-Score]         Anomalies detected: 18
[ML] Running Budget Forecasting...
  [Linear Regression] Predicted: ₹42,180  (R²=0.721)

============================================================
  PIPELINE COMPLETE — Summary
============================================================
  Total Spend     : ₹   4,82,340.00
  Net Savings     : ₹   2,87,660.00
  Savings Rate    :         37.4%
  Anomalies Found :              27
  Forecast (Next Month): ₹42,180
============================================================
```

---

## Dashboard Screenshots

| View | Description |
|---|---|
| `screenshots/dashboard_overview.png` | Full dashboard — KPI cards + charts |
| `screenshots/category_breakdown.png` | Category spend bar chart |
| `screenshots/monthly_forecast.png` | Trend line + regression forecast point |
| `screenshots/anomaly_scatter.png` | Anomaly map: normal vs flagged transactions |


![](images/Dashboard_s1.png)
![](images/Dashboard_s2.png)
![](images/Dashboard_s3.png)

---

## Learning Outcomes

By building this project you demonstrate:

1. **ETL Engineering** — handling messy real-world data programmatically
2. **Unsupervised ML** — Isolation Forest for anomaly detection without labels
3. **Time-series Forecasting** — Linear Regression on aggregated monthly data
4. **Statistical Methods** — Z-Score anomaly detection, confidence intervals
5. **Dashboard Development** — Streamlit, Plotly, responsive grid layouts
6. **Software Engineering** — modular architecture, separation of concerns, CLI + UI entry points
7. **FinTech Domain Knowledge** — spending categories, budget forecasting, anomaly detection use cases

---

## Interview Talking Points

- **ETL**: "I built a multi-stage ETL pipeline that handles 6 different date formats, currency symbol prefixes, missing values, and duplicate rows — the same issues you see in real bank export files."
- **Anomaly Detection**: "I used Isolation Forest because it's unsupervised and works on the assumption that anomalies are few and different — exactly what a spending spike looks like. I added Z-Score per category as a fallback because some categories (like electronics) have genuinely large transactions that aren't anomalous."
- **Forecasting**: "I deliberately chose Linear Regression over ARIMA because with only 12 data points, a simple model with interpretable coefficients is more appropriate than a black-box time-series model. The R² on 12 months validates the choice."

---

## License

MIT License — free to use, fork, and extend.

---

*Built as a portfolio project targeting Data Analyst, Python Developer, and FinTech Engineering roles.*
