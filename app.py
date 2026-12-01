"""Kenya fertilizer-use forecasting dashboard (DSA 8102 / DSA 8201 project).

Reads only the CSV files exported by the notebook (Section 7.9g) from ./app_data/.
Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "app_data"
USE_COL = {"N": "N_use", "P2O5": "P2O5_use", "K2O": "K2O_use", "Total": "total_use"}
FLAG_COLOURS = {"A": "#2c7fb8", "E": "#7fcdbb", "X": "#bdbdbd", "I": "#fdae61"}
FLAG_TEXT = {"A": "official", "E": "estimated", "X": "other organisation", "I": "imputed"}

st.set_page_config(page_title="Kenya fertilizer-use forecasts", layout="wide")


@st.cache_data
def load():
    panel = pd.read_csv(DATA / "panel.csv"); panel = panel.rename(columns={panel.columns[0]: "year"}).set_index("year")
    flags = pd.read_csv(DATA / "flags.csv"); flags = flags.rename(columns={flags.columns[0]: "year"}).set_index("year")
    fc = pd.read_csv(DATA / "forecasts.csv"); met = pd.read_csv(DATA / "metrics.csv")
    return panel, flags, fc, met


try:
    panel, flags, fc, met = load()
except FileNotFoundError:
    st.error("app_data/ not found. Run notebook Section 7.9g first and copy outputs/app_data next to app.py.")
    st.stop()

st.title("Fertilizer nutrient use in Kenya: history and forecasts")
st.caption("Source: FAOSTAT (Fertilizers by Nutrient, Fertilizers by Product, Land Use). National, annual. "
           "A large share of recent values is imputed by FAO: see the Data quality tab.")

series = st.sidebar.selectbox("Nutrient series", list(USE_COL), index=3,
                              format_func=lambda s: {"N": "Nitrogen (N)", "P2O5": "Phosphate (P₂O₅)", "K2O": "Potash (K₂O)", "Total": "Total NPK"}[s])
models = sorted(fc["model"].unique())
default = [m for m in ["FAWSE", "Ensemble", "Naive"] if m in models]
chosen = st.sidebar.multiselect("Forecast models", models, default=default)
start_year = st.sidebar.slider("History from", int(panel.index.min()), 2000, 1990)

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Data quality", "Model evaluation", "Download"])

with tab1:
    hist = panel[USE_COL[series]].loc[start_year:] / 1000
    fig = go.Figure(go.Scatter(x=hist.index, y=hist.values, name="History", line=dict(color="black", width=3)))
    for m in chosen:
        d = fc[(fc["series"] == series) & (fc["model"] == m)].sort_values("year")
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["year"], y=d["forecast_t"] / 1000, name=m, mode="lines+markers"))
        if m == "FAWSE" and d["lo90_t"].notna().all():
            fig.add_trace(go.Scatter(x=list(d["year"]) + list(d["year"])[::-1],
                                     y=list(d["hi90_t"] / 1000) + list(d["lo90_t"] / 1000)[::-1],
                                     fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(width=0),
                                     name="FAWSE 90 % band", hoverinfo="skip"))
    fig.update_layout(yaxis_title="Thousand tonnes of nutrient", xaxis_title="Year", height=480, legend_orientation="h")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fc[(fc["series"] == series) & fc["model"].isin(chosen)]
                 .pivot_table(index="year", columns="model", values="forecast_t").round(0), use_container_width=True)
    st.info("Bands are empirical 90 % intervals from past back-test errors. Treat forecasts as scenarios, not guarantees: "
            "the 2022 fall in use was not predictable from past use and trade alone.")

with tab2:
    col = f"{series}_use" if series != "Total" else None
    cols = [f"{n}_use" for n in ["N", "P2O5", "K2O"]] if col is None else [col]
    long = flags[cols].stack().rename("flag").reset_index(); long.columns = ["year", "series", "flag"]
    long["decade"] = (long["year"] // 10 * 10).astype(str) + "s"
    share = long.pivot_table(index="decade", columns="flag", values="year", aggfunc="count").fillna(0)
    share = share.div(share.sum(axis=1), axis=0).mul(100).round(1).rename(columns=FLAG_TEXT)
    st.subheader("Share of observations by FAO quality flag (%)")
    st.bar_chart(share)
    st.dataframe(share, use_container_width=True)

with tab3:
    m = met[met["series"] == series]
    st.subheader("Back-test on the evaluation window (origins 2011–2023)")
    st.write("rMAE below 1 means the model beats the naïve (last value) forecast.")
    st.dataframe(m.pivot_table(index="model", columns="h", values="rMAE").round(3).sort_values(1), use_container_width=True)
    st.dataframe(m.pivot_table(index="model", columns="h", values="RMSE").round(0).sort_values(1), use_container_width=True)

with tab4:
    st.download_button("Download forecasts (CSV)", fc.to_csv(index=False), "kenya_fertilizer_forecasts.csv", "text/csv")
    st.download_button("Download evaluation metrics (CSV)", met.to_csv(index=False), "kenya_fertilizer_metrics.csv", "text/csv")
