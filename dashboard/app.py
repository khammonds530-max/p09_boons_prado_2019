
"""Interactive Basis-Momentum Explorer.

Reads the panel, returns and signals written by ``src/build_futures_dataset.py``
(run ``doit futures_dataset`` first). Start with ``streamlit run dashboard/app.py``.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Basis-Momentum Explorer",
    page_icon="📈",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from datastream_config import PANEL_FILE, RETURNS_FILE, SIGNALS_FILE
from live_monitor import render_live_monitor

SIGNALS = {
    "Basis": "basis",
    "Momentum": "momentum",
    "Basis-Momentum": "basis_momentum",
}

# --------------------------------------------------
# Load data
# --------------------------------------------------

@st.cache_data
def load_data():
    panel = pd.read_parquet(
        PANEL_FILE
    )
    returns = pd.read_parquet(
        RETURNS_FILE
    )
    signals = pd.read_parquet(
        SIGNALS_FILE
    )

    for df in [panel, returns, signals]:
        df["month"] = pd.to_datetime(
            df["month"].astype(str)
        )

    panel["settlement"] = pd.to_numeric(
        panel["settlement"], errors="coerce"
    )
    panel["contract_month"] = panel["contract_month"].astype(str)

    returns["monthly_return"] = pd.to_numeric(
        returns["monthly_return"], errors="coerce"
    )

    returns["next_month"] = pd.to_datetime(
        returns["next_month"].astype(str)
    )

    for column in SIGNALS.values():
        signals[column] = pd.to_numeric(
            signals[column], errors="coerce"
        ).astype(float)

    return panel, returns, signals


try:
    panel, returns, signals = load_data()
except FileNotFoundError:
    st.error(
        "Processed data not found. "
        "Please run the project's data pipeline first."
    )
    st.stop()

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Basis-Momentum Explorer")

st.markdown(
    "An interactive exploration of commodity futures "
    "curves, returns, and predictive characteristics "
    "based on Boons & Prado (2019)."
)

st.caption(
    "FINM 32800 | Data Pipelines for Quantitative Research"
)

# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------

st.sidebar.header("Research Settings")

commodity = st.sidebar.selectbox(
    "Commodity",
    sorted(panel["commodity"].unique()),
)

min_year = int(signals["month"].dt.year.min())
max_year = int(signals["month"].dt.year.max())

start_year, end_year = st.sidebar.slider(
    "Sample period",
    min_value=min_year,
    max_value=max_year,
    value=(1986, max_year),
)

start = pd.Timestamp(f"{start_year}-01-01")
end = pd.Timestamp(f"{end_year}-12-31")

panel = panel[
    panel["month"].between(start, end)
]

returns = returns[
    returns["next_month"].between(start, end)
]

signals = signals[
    signals["month"].between(start, end)
]

st.sidebar.divider()

st.sidebar.markdown(
    "**Data source:** WRDS Datastream"
)

st.sidebar.caption(
    "Historical research prototype. "
    "Data is loaded locally and is not uploaded to GitHub."
)

# --------------------------------------------------
# Summary metrics
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Commodities",
    panel["commodity"].nunique(),
)

col2.metric(
    "Curve observations",
    f"{len(panel):,}",
)

col3.metric(
    "Nearby contracts",
    panel["nearby_rank"].nunique(),
)

col4.metric(
    "Sample period",
    f"{start_year}–{end_year}",
)

st.divider()

# --------------------------------------------------
# Dashboard tabs
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Futures Curves",
    "Historical Returns",
    "Signal Explorer",
    "Commodity Rankings",
    "Live Monitor",
])

# --------------------------------------------------
# Tab 1: Futures curves
# --------------------------------------------------

with tab1:
    st.subheader(f"{commodity} Futures Curve")

    commodity_panel = panel[
        panel["commodity"] == commodity
    ]

    months = sorted(
        commodity_panel["month"]
        .dt.strftime("%Y-%m")
        .unique(),
        reverse=True,
    )

    if not months:
        st.warning("No data in the selected period.")

    else:
        selected_month = st.selectbox(
            "Select month",
            months,
            key="curve_month",
        )

        curve = commodity_panel[
            commodity_panel["month"].dt.strftime("%Y-%m")
            == selected_month
        ].sort_values("nearby_rank")

        fig = px.line(
            curve,
            x="nearby_rank",
            y="settlement",
            markers=True,
            hover_data=["contract_month", "dsmnem"],
            labels={
                "nearby_rank": "Nearby Contract",
                "settlement": "Settlement Price",
            },
            title=f"{commodity} | {selected_month}",
        )

        fig.update_traces(
            line=dict(width=3),
            marker=dict(size=10),
        )

        fig.update_xaxes(
            tickvals=[1, 2, 3, 4],
            ticktext=["T1", "T2", "T3", "T4"],
        )

        st.plotly_chart(fig, use_container_width=True)

        prices = curve.set_index("nearby_rank")["settlement"]

        if 1 in prices.index and 2 in prices.index:
            first = prices.loc[1]
            second = prices.loc[2]

            if pd.notna(first) and pd.notna(second) and first != 0:
                basis = second / first - 1

                c1, c2 = st.columns(2)

                c1.metric("Basis", f"{basis:.2%}")

                if second > first:
                    structure = "Contango"
                elif second < first:
                    structure = "Backwardation"
                else:
                    structure = "Flat"

                c2.metric("Front Curve Structure", structure)

        st.dataframe(
            curve[
                [
                    "nearby_rank",
                    "contract_month",
                    "settlement",
                    "volume",
                    "openinterest",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

# --------------------------------------------------
# Tab 2: Historical returns
# --------------------------------------------------

with tab2:
    st.subheader(f"{commodity} Monthly Returns")

    selected_ranks = st.multiselect(
        "Nearby contracts",
        [1, 2, 3, 4],
        default=[1, 2],
        format_func=lambda x: f"T{x}",
    )

    commodity_returns = returns[
        (returns["commodity"] == commodity)
        & (returns["nearby_rank"].isin(selected_ranks))
    ].copy()

    commodity_returns["Contract"] = (
        "T" + commodity_returns["nearby_rank"].astype(str)
    )

    commodity_returns = commodity_returns.sort_values(
        "next_month"
    )

    fig = px.line(
        commodity_returns,
        x="next_month",
        y="monthly_return",
        color="Contract",
        labels={
            "next_month": "Return Month",
            "monthly_return": "Monthly Excess Return",
        },
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

    summary = (
        commodity_returns.groupby("Contract")["monthly_return"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    summary["Annualized Return (%)"] = summary["mean"] * 1200
    summary["Annualized Volatility (%)"] = (
        summary["std"] * (12 ** 0.5) * 100
    )

    st.dataframe(
        summary[
            [
                "Contract",
                "Annualized Return (%)",
                "Annualized Volatility (%)",
                "count",
            ]
        ].round(2),
        hide_index=True,
        use_container_width=True,
    )

# --------------------------------------------------
# Tab 3: Signal explorer
# --------------------------------------------------

with tab3:
    st.subheader(f"{commodity} Historical Characteristics")

    selected_signals = st.multiselect(
        "Select characteristics",
        list(SIGNALS.keys()),
        default=["Basis-Momentum"],
    )

    commodity_signals = signals[
        signals["commodity"] == commodity
    ].sort_values("month")

    if selected_signals:
        columns = [
            SIGNALS[name] for name in selected_signals
        ]

        fig = px.line(
            commodity_signals,
            x="month",
            y=columns,
            labels={
                "month": "Month",
                "value": "Characteristic",
                "variable": "Signal",
            },
        )

        fig.update_yaxes(tickformat=".0%")
        fig.add_hline(y=0, line_dash="dash")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Select at least one characteristic.")

    with st.expander("What do these signals measure?"):
        st.markdown("""
        - **Basis:** Relative price difference between
          the first- and second-nearby contracts.
        - **Momentum:** Compounded return over the
          previous 12 months.
        - **Basis-Momentum:** Difference between the
          previous 12-month compounded returns of
          the first- and second-nearby contracts.
        """)

# --------------------------------------------------
# Tab 4: Commodity rankings
# --------------------------------------------------

with tab4:
    st.subheader("Cross-Sectional Commodity Rankings")

    c1, c2 = st.columns(2)

    characteristic = c1.selectbox(
        "Ranking characteristic",
        list(SIGNALS.keys()),
        index=2,
    )

    ranking_month = c2.selectbox(
        "Ranking month",
        sorted(
            signals["month"].dt.strftime("%Y-%m").unique(),
            reverse=True,
        ),
    )

    signal_column = SIGNALS[characteristic]

    rankings = signals[
        signals["month"].dt.strftime("%Y-%m")
        == ranking_month
    ].dropna(subset=[signal_column])

    rankings = rankings.sort_values(
        signal_column,
        ascending=False,
    ).reset_index(drop=True)

    rankings["Portfolio"] = "Mid"

    if len(rankings) >= 9:
        rankings.loc[:3, "Portfolio"] = "High4"
        rankings.loc[
            len(rankings) - 4:, "Portfolio"
        ] = "Low4"
    else:
        rankings["Portfolio"] = "Insufficient coverage"

    fig = px.bar(
        rankings,
        x=signal_column,
        y="commodity",
        color="Portfolio",
        orientation="h",
        color_discrete_map={
            "High4": "#16a34a",
            "Mid": "#94a3b8",
            "Low4": "#dc2626",
        },
        labels={
            signal_column: characteristic,
            "commodity": "Commodity",
        },
    )

    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        rankings[
            ["commodity", signal_column, "Portfolio"]
        ],
        hide_index=True,
        use_container_width=True,
    )

# --------------------------------------------------
# Tab 5: Live soft commodities monitor
# --------------------------------------------------

with tab5:
    render_live_monitor()

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Boons, M. & Prado, M. P. (2019). "
    "Basis-Momentum. The Journal of Finance, "
    "74(1), 239–279."
)
