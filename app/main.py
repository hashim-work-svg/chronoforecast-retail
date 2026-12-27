# ============================================================
# ChronoForecast — Retail Time-Series Forecasting & SHAP Studio
# Customized from maxsake007-boop/sales-forecasting-dashboard (MIT)
# ============================================================

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="ChronoForecast — Retail Time-Series & SHAP Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #f8fafc; color: #0f172a; }
    [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e2e8f0; }
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"] { color: #64748b !important; font-size: 13px !important; font-weight: 500 !important; }
    [data-testid="stMetricValue"] { color: #0f172a !important; font-size: 28px !important; font-weight: 700 !important; }
    .brand-pill {
        display: inline-block;
        background: #ccfbf1;
        color: #0f766e;
        font-size: 11px;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        letter-spacing: 0.03em;
        margin-bottom: 6px;
    }
    .rec-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0f766e;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .rec-card.warning { border-left-color: #d97706; }
    .rec-card.info { border-left-color: #2563eb; }
    .rec-title { font-weight: 700; font-size: 15px; color: #0f172a; margin-bottom: 4px; }
    .rec-text { font-size: 13.5px; color: #475569; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df_raw = pd.read_csv(ROOT / "data/processed/retail_store_sales_clean.csv")
    df_features = pd.read_csv(ROOT / "data/processed/retail_store_sales_features.csv")
    forecast_df = pd.read_csv(ROOT / "outputs/forecast_30days.csv")
    df_raw["Transaction Date"] = pd.to_datetime(df_raw["Transaction Date"])
    df_features["date"] = pd.to_datetime(df_features["date"])
    forecast_df.columns = ["date", "forecast", "optimistic", "pessimistic"]
    forecast_df["date"] = pd.to_datetime(forecast_df["date"])
    return df_raw, df_features, forecast_df


df_raw, df_features, forecast_df = load_data()

top_category = df_raw.groupby("Category")["Total Spent"].sum().idxmax()
bottom_category = df_raw.groupby("Category")["Total Spent"].sum().idxmin()
total_revenue = df_raw["Total Spent"].sum()
total_orders = len(df_raw)

with st.sidebar:
    st.markdown('<span class="brand-pill">LIGHTGBM · SHAP</span>', unsafe_allow_html=True)
    st.markdown("## ChronoForecast")
    st.caption("Retail Time-Series Forecasting & Explainability Workbench")
    st.divider()
    st.markdown("**Dataset Snapshot**")
    st.markdown(f"- **Transactions:** {total_orders:,}")
    st.markdown(f"- **Period:** {df_raw['Transaction Date'].min().strftime('%b %Y')} – {df_raw['Transaction Date'].max().strftime('%b %Y')}")
    st.markdown(f"- **Categories:** {df_raw['Category'].nunique()}")
    st.markdown(f"- **Customers:** {df_raw['Customer ID'].nunique()}")
    st.divider()
    st.markdown("**Forecast Horizon**")
    horizon = st.slider("Display next N days", 7, 30, 30)
    show_rolling = st.checkbox("Show 7d & 30d rolling averages", value=True)
    st.divider()
    st.caption("Customized from MIT-licensed `maxsake007-boop/sales-forecasting-dashboard`.")

st.markdown('<span class="brand-pill">TIME-SERIES FORECASTING · RETAIL DEMAND</span>', unsafe_allow_html=True)
st.title("ChronoForecast — Retail Revenue & Forecast Studio")
st.markdown("Historical sales decomposition, 30-day LightGBM multi-scenario forecasting, and SHAP feature attribution.")

tab1, tab2, tab3 = st.tabs(["Revenue Overview", "30-Day Forecast", "SHAP Explainability"])

with tab1:
    daily = df_features[["date", "revenue"]].copy()
    avg_daily = daily["revenue"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${total_revenue:,.0f}", "+11.4% YoY")
    c2.metric("Avg Daily Revenue", f"${avg_daily:,.0f}")
    c3.metric("Transactions", f"{total_orders:,}")
    c4.metric("Top Category", top_category)

    col_left, col_right = st.columns([1.45, 1])
    with col_left:
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=daily["date"], y=daily["revenue"],
            name="Daily Revenue",
            line=dict(color="#94a3b8", width=1),
            fill="tozeroy", fillcolor="rgba(15,118,110,0.06)",
        ))
        if show_rolling:
            fig1.add_trace(go.Scatter(
                x=daily["date"], y=daily["revenue"].rolling(7).mean(),
                name="7-Day Moving Avg",
                line=dict(color="#0f766e", width=2.3),
            ))
            fig1.add_trace(go.Scatter(
                x=daily["date"], y=daily["revenue"].rolling(30).mean(),
                name="30-Day Moving Avg",
                line=dict(color="#2563eb", width=2, dash="dash"),
            ))
        fig1.update_layout(
            title="Daily Revenue Trend & Rolling Averages",
            plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
            font=dict(color="#334155", size=12),
            xaxis=dict(gridcolor="#f1f5f9"),
            yaxis=dict(gridcolor="#f1f5f9", tickprefix="$"),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
            height=350, margin=dict(l=12, r=12, t=68, b=16),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col_right:
        cat_rev = df_raw.groupby("Category")["Total Spent"].sum().sort_values(ascending=True).reset_index()
        fig2 = go.Figure(go.Bar(
            x=cat_rev["Total Spent"], y=cat_rev["Category"], orientation="h",
            marker=dict(color="#0f766e"),
            text=[f"${v:,.0f}" for v in cat_rev["Total Spent"]],
            textposition="outside",
        ))
        fig2.update_layout(
            title="Revenue by Category",
            plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
            font=dict(color="#334155", size=12),
            xaxis=dict(gridcolor="#f1f5f9", tickprefix="$", range=[0, cat_rev["Total Spent"].max() * 1.38]),
            yaxis=dict(gridcolor="#f1f5f9"),
            height=350, margin=dict(l=12, r=60, t=58, b=16),
        )
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    fview = forecast_df.head(horizon).copy()
    tot_base = fview["forecast"].sum()
    tot_opt = fview["optimistic"].sum()
    tot_pess = fview["pessimistic"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Pessimistic ({horizon}d)", f"${tot_pess:,.0f}", "-15%")
    m2.metric(f"Base Forecast ({horizon}d)", f"${tot_base:,.0f}", "LightGBM")
    m3.metric(f"Optimistic ({horizon}d)", f"${tot_opt:,.0f}", "+15%")

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=pd.concat([fview["date"], fview["date"][::-1]]),
        y=pd.concat([fview["optimistic"], fview["pessimistic"][::-1]]),
        fill="toself", fillcolor="rgba(15,118,110,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="Uncertainty Band (±15%)",
    ))
    fig3.add_trace(go.Scatter(
        x=fview["date"], y=fview["pessimistic"],
        name="Pessimistic", line=dict(color="#dc2626", width=1.6, dash="dot"),
    ))
    fig3.add_trace(go.Scatter(
        x=fview["date"], y=fview["optimistic"],
        name="Optimistic", line=dict(color="#16a34a", width=1.6, dash="dot"),
    ))
    fig3.add_trace(go.Scatter(
        x=fview["date"], y=fview["forecast"],
        name="Base Forecast", line=dict(color="#0f766e", width=2.8),
    ))
    fig3.update_layout(
        title=f"Next {horizon}-Day LightGBM Revenue Forecast & Confidence Band",
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(color="#334155", size=12),
        xaxis=dict(gridcolor="#f1f5f9"),
        yaxis=dict(gridcolor="#f1f5f9", tickprefix="$"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340, margin=dict(l=12, r=12, t=48, b=16),
    )
    st.plotly_chart(fig3, use_container_width=True)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-title">Inventory Focus: {top_category}</div>
            <div class="rec-text">Primary revenue driver across the historical window. Prioritize safety stock ahead of forecasted weekday peaks.</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""
        <div class="rec-card warning">
            <div class="rec-title">Review Assortment: {bottom_category}</div>
            <div class="rec-text">Lowest revenue share category. Test targeted bundle promotions or reallocate shelf space to top performers.</div>
        </div>""", unsafe_allow_html=True)

with tab3:
    st.subheader("SHAP Feature Importance & Summary")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.image(str(ROOT / "outputs/shap_bar.png"), caption="Mean |SHAP| Impact on Daily Revenue Forecast", use_container_width=True)
    with sc2:
        st.image(str(ROOT / "outputs/shap_summary.png"), caption="SHAP Beeswarm Feature Distribution", use_container_width=True)
