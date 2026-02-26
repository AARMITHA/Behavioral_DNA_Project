import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from data_loader import load_data
from feature_engineering import add_features
from anomaly_model import train_isolation_forest, predict_anomalies



# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Behavioral DNA Risk Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧬 Behavioral DNA Manipulation Risk Monitor")
st.markdown("Early Warning System for Stock Behavioral Deviations")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("Configuration")

ticker = st.sidebar.selectbox(
    "Select Stock",
    ["ADANIENT.NS", "RELIANCE.NS", "YESBANK.NS", "TCS.NS"]
)

contamination = st.sidebar.slider(
    "Anomaly Sensitivity",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.01
)

# --------------------------------------------------
# LOAD & PROCESS DATA
# --------------------------------------------------
with st.spinner("Loading and computing Behavioral DNA..."):
    df = load_data(ticker)
    df = add_features(df)

    feature_cols = [
        "rolling_vol",
        "elasticity_roll",
        "acf1",
        "liq_ratio_roll"
    ]

    split = int(len(df) * 0.7)
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()

    model, scaler = train_isolation_forest(
        train, feature_cols, contamination=contamination
    )

    test = predict_anomalies(model, scaler, test, feature_cols)

# --------------------------------------------------
# RISK METRICS
# --------------------------------------------------
latest_risk = test["Risk_Level"].iloc[-1]
high_risk_ratio = (test["Risk_Level"] == "High").mean()

col1, col2, col3 = st.columns(3)

col1.metric("Current Risk Level", latest_risk)
col2.metric("High Risk Frequency", f"{high_risk_ratio:.2%}")
col3.metric("Latest Anomaly Score",
            f"{test['anomaly_score'].iloc[-1]:.4f}")

# --------------------------------------------------
# PRICE + RISK CHART
# --------------------------------------------------
st.subheader("📈 Price & Risk Signals")

fig = go.Figure()

# Price
fig.add_trace(
    go.Scatter(
        x=test.index,
        y=test["Close"],
        name="Close Price",
        line=dict(width=2)
    )
)

# Highlight High Risk Points
high_risk_points = test[test["Risk_Level"] == "High"]

fig.add_trace(
    go.Scatter(
        x=high_risk_points.index,
        y=high_risk_points["Close"],
        mode="markers",
        name="High Risk",
        marker=dict(size=8, symbol="x")
    )
)

fig.update_layout(
    template="plotly_dark",
    height=500,
    xaxis_title="Date",
    yaxis_title="Price",
    legend_title="Legend"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DNA GENE VISUALIZATION
# --------------------------------------------------
st.subheader("🧬 Behavioral DNA Genes")

gene_tabs = st.tabs([
    "Volatility",
    "Volume Elasticity",
    "Autocorrelation",
    "Liquidity Proxy"
])

gene_mapping = {
    "Volatility": "rolling_vol",
    "Volume Elasticity": "elasticity_roll",
    "Autocorrelation": "acf1",
    "Liquidity Proxy": "liq_ratio_roll"
}

for tab, gene in zip(gene_tabs, gene_mapping.values()):
    with tab:
        fig_gene = px.line(
            test,
            x=test.index,
            y=gene,
            template="plotly_dark"
        )
        fig_gene.update_layout(height=400)
        st.plotly_chart(fig_gene, use_container_width=True)

# --------------------------------------------------
# RISK DISTRIBUTION
# --------------------------------------------------
st.subheader("📊 Risk Distribution")

risk_counts = test["Risk_Level"].value_counts().reset_index()
risk_counts.columns = ["Risk_Level", "Count"]

fig_bar = px.bar(
    risk_counts,
    x="Risk_Level",
    y="Count",
    template="plotly_dark"
)

st.plotly_chart(fig_bar, use_container_width=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    "Behavioral DNA Model | Isolation Forest Based Early Manipulation Risk Detection"
)