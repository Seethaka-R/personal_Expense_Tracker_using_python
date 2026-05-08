"""
============================================================
dashboard.py — FINAL FULLY FIXED VERSION
============================================================
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os

from src.data_generator import (
    generate_transactions,
    save_raw_data,
    OUTPUT_PATH
)

from src.etl_pipeline import (
    run_etl_pipeline,
    load_clean_data,
    PROCESSED_PATH,
    RAW_PATH
)

from src.ml_engine import run_ml_engine


# ─────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────
CHART_THEME = dict(

    template="plotly_white",

    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",

    font=dict(
        family="Arial",
        size=13,
        color="#111827"
    ),

    margin=dict(
        l=70,
        r=40,
        t=80,
        b=70
    )
)

COLORS = {
    "primary": "#1e293b",
    "highlight": "#ef4444",
    "success": "#16a34a",
    "muted": "#64748b",
    "background": "#f8fafc",
    "border": "#e2e8f0"
}

CATEGORY_COLORS = {
    "food": "#2563eb",
    "transport": "#0f766e",
    "utilities": "#7c3aed",
    "shopping": "#dc2626",
    "entertainment": "#ea580c",
    "healthcare": "#059669",
    "education": "#9333ea",
    "income": "#475569",
    "other": "#64748b",
}


# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
def configure_page():

    st.set_page_config(
        page_title="Expense Tracker Dashboard",
        page_icon="📊",
        layout="wide"
    )


# ─────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────
def inject_css():

    st.markdown("""
    <style>

    .stApp {
        background-color: #f8fafc;
    }

    .dashboard-title {
        font-size: 2rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0;
    }

    .dashboard-subtitle {
        font-size: 1rem;
        color: #64748b;
        margin-top: 0;
        margin-bottom: 2rem;
    }

    .section-header {
        font-size: 1rem;
        font-weight: 700;
        color: #475569;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #cbd5e1;
        padding-bottom: 0.5rem;
    }

    .kpi-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1e293b;
        border-radius: 8px;
        padding: 1rem;
    }

    .kpi-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
    }

    .kpi-value {
        font-size: 2rem;
        font-weight: bold;
        color: #111827;
    }

    .js-plotly-plot .plotly,
    .js-plotly-plot .plotly div {
        color: #111827 !important;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_process_all():

    if not os.path.exists(RAW_PATH):

        df_raw = generate_transactions()

        save_raw_data(df_raw, OUTPUT_PATH)

    if not os.path.exists(PROCESSED_PATH):

        df_clean = run_etl_pipeline(
            RAW_PATH,
            PROCESSED_PATH
        )

    else:

        df_clean = load_clean_data(PROCESSED_PATH)

    df_flagged, forecast, kpis = run_ml_engine(df_clean)

    return df_flagged, forecast, kpis


# ─────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────
def render_header(kpis):

    col1, col2 = st.columns([4, 1])

    with col1:

        st.markdown("""
        <div class="dashboard-title">
            Personal Expense Tracker
        </div>

        <div class="dashboard-subtitle">
            Financial Analytics Dashboard
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div style="text-align:right; margin-top:20px;">
            <span style="color:#64748b;">
                {kpis['n_transactions']} transactions
            </span>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────
def render_kpi_cards(kpis):

    st.markdown(
        '<div class="section-header">Key Performance Indicators</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("Total Spend", f"₹{kpis['total_spend']:,.0f}"),
        ("Total Income", f"₹{kpis['total_income']:,.0f}"),
        ("Net Savings", f"₹{kpis['net_savings']:,.0f}"),
        ("Anomalies", f"{kpis['n_anomalies']}")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4],
        metrics
    ):

        with col:

            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# CATEGORY CHART
# ─────────────────────────────────────────────────────────
def render_category_chart(df):

    expenses = df[df["is_expense"]]

    cat_spend = (
        expenses.groupby("category")["abs_amount"]
        .sum()
        .reset_index()
        .sort_values("abs_amount")
    )

    fig = go.Figure(go.Bar(

        x=cat_spend["abs_amount"],

        y=cat_spend["category"],

        orientation="h",

        marker_color=[
            CATEGORY_COLORS.get(cat, COLORS["primary"])
            for cat in cat_spend["category"]
        ],

        text=[f"₹{v:,.0f}" for v in cat_spend["abs_amount"]],

        textposition="outside",

        textfont=dict(
            color="#111827",
            size=11
        ),

        cliponaxis=False
    ))

    fig.update_layout(

        **CHART_THEME,

        title=dict(
            text="<b>Spend by Category</b>",
            font=dict(
                color="#111827",
                size=18
            )
        ),

        height=450,

        showlegend=False,

        xaxis=dict(

            title=dict(
                text="Amount (₹)",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=True,

            gridcolor="#e5e7eb",

            automargin=True
        ),

        yaxis=dict(

            title=dict(
                text="Category",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=False,

            automargin=True
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )


# ─────────────────────────────────────────────────────────
# MONTHLY TREND
# ─────────────────────────────────────────────────────────
def render_monthly_trend(forecast):

    monthly = forecast["monthly_series"]

    lr = forecast["linear_regression"]

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=monthly["month_num"],

        y=monthly["total_spend"],

        mode="lines+markers",

        name="Actual Spend",

        line=dict(
            color="#1e293b",
            width=3
        ),

        marker=dict(
            size=8,
            color="#1e293b"
        )
    ))

    fig.add_trace(go.Scatter(

        x=[lr["next_month_num"]],

        y=[lr["predicted_spend"]],

        mode="markers",

        name="Forecast",

        marker=dict(
            size=14,
            color="#ef4444",
            symbol="star"
        )
    ))

    fig.update_layout(

        **CHART_THEME,

        title=dict(
            text="<b>Monthly Spending Trend + Forecast</b>",
            font=dict(
                color="#111827",
                size=18
            )
        ),

        height=450,

        showlegend=True,

        legend=dict(
            orientation="h",
            y=1.08,
            x=0,

            font=dict(
                color="#111827",
                size=11
            ),

            bgcolor="rgba(0,0,0,0)"
        ),

        xaxis=dict(

            title=dict(
                text="Month Number",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=True,

            gridcolor="#e5e7eb",

            automargin=True
        ),

        yaxis=dict(

            title=dict(
                text="Total Spend (₹)",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=True,

            gridcolor="#e5e7eb",

            automargin=True
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )


# ─────────────────────────────────────────────────────────
# ANOMALY CHART
# ─────────────────────────────────────────────────────────
def render_anomaly_chart(df):

    expenses = df[df["is_expense"]]

    fig = px.scatter(

        expenses,

        x="date",

        y="abs_amount",

        color="anomaly_flag",

        size="anomaly_score",

        color_discrete_map={
            True: "#ef4444",
            False: "#2563eb"
        },

        hover_data=[
            "description",
            "category",
            "abs_amount"
        ]
    )

    fig.update_traces(

        marker=dict(
            opacity=0.75,
            line=dict(
                width=1,
                color="white"
            )
        )
    )

    fig.update_layout(

        **CHART_THEME,

        title=dict(
            text="<b>Transaction Anomalies</b>",
            font=dict(
                color="#111827",
                size=18
            )
        ),

        height=500,

        legend=dict(
            font=dict(
                color="#111827",
                size=11
            ),

            bgcolor="rgba(0,0,0,0)"
        ),

        xaxis=dict(

            title=dict(
                text="Date",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=True,

            gridcolor="#e5e7eb",

            automargin=True
        ),

        yaxis=dict(

            title=dict(
                text="Amount (₹)",
                font=dict(
                    color="#111827",
                    size=13
                )
            ),

            tickfont=dict(
                color="#111827",
                size=11
            ),

            showgrid=True,

            gridcolor="#e5e7eb",

            automargin=True
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )


# ─────────────────────────────────────────────────────────
# TABLE
# ─────────────────────────────────────────────────────────
def render_transaction_table(df):

    st.markdown(
        '<div class="section-header">Transaction Explorer</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df,
        width="stretch",
        height=400,
        hide_index=True
    )


# ─────────────────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────────────────
def render_download(df):

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Transactions CSV",
        data=csv,
        file_name="transactions.csv",
        mime="text/csv"
    )


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
def render_sidebar(kpis):

    with st.sidebar:

        st.title("Controls")

        if st.button("🔄 Regenerate Data"):

            st.cache_data.clear()

            st.rerun()

        st.markdown("---")

        st.write(f"Transactions: {kpis['n_transactions']}")

        st.write(f"Anomalies: {kpis['n_anomalies']}")

        st.write(f"Savings Rate: {kpis['savings_rate']}%")


# ─────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────────────────
def render_dashboard():

    configure_page()

    inject_css()

    with st.spinner("Running ML pipeline..."):

        df, forecast, kpis = load_and_process_all()

    render_sidebar(kpis)

    render_header(kpis)

    render_kpi_cards(kpis)

    st.markdown(
        '<div class="section-header">Spending Analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        render_category_chart(df)

    with col2:

        render_monthly_trend(forecast)

    st.markdown(
        '<div class="section-header">Anomaly Detection</div>',
        unsafe_allow_html=True
    )

    render_anomaly_chart(df)

    render_transaction_table(df)

    render_download(df)

    st.markdown("---")

    st.caption(
        "Built with Streamlit • Plotly • Scikit-learn"
    )