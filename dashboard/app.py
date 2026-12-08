"""Basis-Momentum Monitor: the project's interactive dashboard.

Three strategy analysis tabs (positions and performance, trading costs,
and robustness) read the outputs of ``doit extension``.

The Live Market Monitor tracks daily settlements, weekly futures curve
changes, and monthly signals for four soft commodities using incremental
WRDS updates through ``doit update_monitor``.

Four historical explorer tabs (curves, returns, signals, and rankings)
read the shared futures dataset.

Run ``doit`` first, then ``streamlit run dashboard/app.py``.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Basis-Momentum Monitor",
    page_icon="📈",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import extension_analysis as ext
from analysis_config import EXTENSION_DIR, N_EXTREME
from build_futures_dataset import load
from data_config import PANEL_FILE, RETURNS_FILE, SIGNALS_FILE
from live_monitor import render_live_monitor
from settings import END_DATE
from table1 import signals_and_outcomes

# Reference palette (categorical slots 1-2), used by every chart that has legs.
EXT_COLORS = {"nearby": "#2a78d6", "spreading": "#eb6834"}
EXT_LABELS = {"nearby": "Nearby", "spreading": "Spreading"}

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

st.title("Basis-Momentum Monitor")

st.markdown(
    "Explore the basis-momentum strategy of Boons & Prado (2019), "
    "including portfolio performance, trading costs, and robustness. "
    "The Live Market Monitor tracks recent soft commodity settlements "
    "and weekly futures curve changes. The last four tabs explore "
    "historical commodity futures curves, returns, and signals."
)

st.caption(
    "FINM 32800 | Data Pipelines for Quantitative Research"
)

# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------

st.sidebar.header("Explorer settings")
st.sidebar.caption("Apply to the four explorer tabs (Futures Curves to Commodity Rankings).")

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
    f"**Data:** WRDS Datastream and Databento, through {END_DATE:%B %Y}"
)

st.sidebar.caption(
    "Licensed data stay on this machine and are never committed. "
    "Refresh the Strategy Monitor with `python src/refresh_monitor.py`. "
    "Refresh the Live Market Monitor with `doit update_monitor`."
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

tab5, tab6, tab7, tab8, tab1, tab2, tab3, tab4 = st.tabs([
    "Strategy Monitor",
    "Trading Costs",
    "Robustness",
    "Live Market Monitor",
    "Futures Curves",
    "Historical Returns",
    "Signal Explorer",
    "Commodity Rankings",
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
            line={"width": 3},
            marker={"size": 10},
        )

        fig.update_xaxes(
            tickvals=[1, 2, 3, 4],
            ticktext=["T1", "T2", "T3", "T4"],
        )

        st.plotly_chart(fig, width="stretch")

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
            width="stretch",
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

    st.plotly_chart(fig, width="stretch")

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
        width="stretch",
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

        st.plotly_chart(fig, width="stretch")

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

    # Same rule as Table 1: sort on the signal, break ties by name.
    rankings = rankings.sort_values(
        [signal_column, "commodity"],
        ascending=[False, True],
    ).reset_index(drop=True)

    rankings["Portfolio"] = "Mid"

    if len(rankings) >= 2 * N_EXTREME:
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
            "High4": EXT_COLORS["nearby"],
            "Mid": "#c3c2b7",
            "Low4": EXT_COLORS["spreading"],
        },
        labels={
            signal_column: characteristic,
            "commodity": "Commodity",
        },
    )

    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickformat=".0%")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        rankings[
            ["commodity", signal_column, "Portfolio"]
        ],
        hide_index=True,
        width="stretch",
    )

# --------------------------------------------------
# Tab 8: Live soft commodities monitor
# --------------------------------------------------

with tab8:
    render_live_monitor()

# --------------------------------------------------
# Extension tabs: monitor, trading costs, robustness
# (outputs of `doit extension`; see README "Extension")
# --------------------------------------------------

EXT_DIR = EXTENSION_DIR
EXT_FILES = [
    "monitor_current_positions", "monitor_tracking", "monitor_rolling",
    "monitor_long_short", "costs_turnover", "costs_net_returns",
    "robustness_exclusions", "robustness_liquidity",
    "case_study_drawdown", "case_study_contributions",
]


@st.cache_data
def load_extension():
    """Generated extension tables, keyed by file name."""
    return {
        name: pd.read_csv(EXT_DIR / f"{name}.csv", dtype={"holding_month": str, "month": str})
        for name in EXT_FILES
    }


@st.cache_data
def load_combined():
    """Formation-month signals and next-month outcomes (Table 1's input)."""
    return signals_and_outcomes(load(SIGNALS_FILE), load(RETURNS_FILE))


def event_lines(fig):
    """Mark the end of the paper's sample and the publication date."""
    for month, text in [(ext.PAPER_SAMPLE[1], "Paper sample ends"), (ext.PUBLISHED, "Published")]:
        x = pd.Period(month, freq="M").to_timestamp(how="end")
        fig.add_vline(x=x, line_dash="dash", line_color="#898781")
        fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False,
                           font={"color": "#898781", "size": 11}, xanchor="left", yanchor="top")


def to_dates(months):
    """Month-end timestamps for YYYY-MM month labels."""
    return pd.PeriodIndex(months, freq="M").to_timestamp(how="end")


try:
    extension = load_extension()
except FileNotFoundError:
    extension = None

missing_extension = (
    "Extension outputs not found. Run `doit extension` (or `doit`) first."
)

with tab5:
    st.subheader("Positions and Performance")
    if extension is None:
        st.warning(missing_extension)
    else:
        positions = extension["monitor_current_positions"]
        bm_positions = positions[positions.signal.eq("bm12")]
        formed = bm_positions.month.iloc[0]
        held = bm_positions.holding_month.iloc[0]
        st.markdown(
            f"Signals formed at the end of **{formed}**; positions are held during "
            f"**{held}**. To refresh with the newest data on WRDS, run "
            "`python src/refresh_monitor.py`."
        )
        c1, c2 = st.columns(2)
        for column, side, label in [(c1, "High4", "Long (High4)"), (c2, "Low4", "Short (Low4)")]:
            rows = bm_positions[bm_positions.portfolio.eq(side)]
            column.markdown(f"**{label}**")
            column.dataframe(
                rows[["rank", "commodity", "signal_value"]].rename(
                    columns={"signal_value": "basis-momentum"}
                ),
                hide_index=True, width="stretch",
            )

        tracking = extension["monitor_tracking"]
        bm = tracking[tracking.signal.eq("bm12") & tracking.portfolio.eq("High4-Low4")]
        st.markdown("**Is it still working?** BM High4–Low4, annualized")
        st.dataframe(
            bm[["period", "window", "metric", "avg_ret", "t_stat", "sharpe", "n_months"]]
            .round(2),
            hide_index=True, width="stretch",
        )

        ls = extension["monitor_long_short"].set_index("holding_month")
        fig = go.Figure()
        for metric in ["nearby", "spreading"]:
            fig.add_trace(go.Scatter(
                x=to_dates(ls.index), y=ext.cumulative_log_return(ls[metric]),
                name=EXT_LABELS[metric], line={"color": EXT_COLORS[metric], "width": 2},
            ))
        event_lines(fig)
        fig.update_layout(title="Cumulative log return, BM High4–Low4",
                          hovermode="x unified", yaxis_title="Cumulative log return")
        st.plotly_chart(fig, width="stretch")

        rolling = extension["monitor_rolling"]
        fig = go.Figure()
        for metric in ["nearby", "spreading"]:
            r = rolling[rolling.metric.eq(metric)]
            fig.add_trace(go.Scatter(
                x=to_dates(r.holding_month), y=r.t_stat, name=EXT_LABELS[metric],
                line={"color": EXT_COLORS[metric], "width": 2},
            ))
        fig.add_hline(y=1.96, line_color="#898781")
        event_lines(fig)
        fig.update_layout(title=f"Rolling {ext.ROLLING_MONTHS}-month t statistic (line at 1.96)",
                          hovermode="x unified", yaxis_title="t statistic")
        st.plotly_chart(fig, width="stretch")

        episode = extension["case_study_drawdown"].iloc[0]
        with st.expander(
            f"Case study: the {episode.peak[:4]}–{episode.trough[:4]} drawdown "
            f"({100 * episode.depth:.0f}%)"
        ):
            recovered = (f"It regained its peak in {episode.recovery}."
                         if isinstance(episode.recovery, str) else "It has not regained its peak.")
            st.markdown(
                f"Nearby BM High4–Low4 peaked in **{episode.peak}** and fell "
                f"**{-100 * episode.depth:.0f}%** to **{episode.trough}**. {recovered} "
                "Each bar is a commodity's summed contribution while it was held."
            )
            contrib = extension["case_study_contributions"]
            contrib = contrib[contrib.contribution.abs() > 1e-9].copy()
            contrib["leg"] = contrib.portfolio.map({"High4": "Held long", "Low4": "Held short"})
            contrib["pp"] = 100 * contrib.contribution
            contrib["name"] = contrib.commodity + " (" + contrib.leg.str.lower() + ")"
            fig = px.bar(
                contrib.sort_values("pp"), x="pp", y="name", color="leg", orientation="h",
                color_discrete_map={"Held long": EXT_COLORS["nearby"],
                                    "Held short": EXT_COLORS["spreading"]},
                labels={"pp": "Contribution (percentage points)", "name": ""},
                hover_data=["months_held"],
            )
            st.plotly_chart(fig, width="stretch")

with tab6:
    st.subheader("Can You Trade It? Returns After Costs")
    if extension is None:
        st.warning(missing_extension)
    else:
        st.markdown(
            "Turnover counts every contract traded, including rolls into the next "
            "contract. Cost is charged per unit of notional traded, one way."
        )
        c1, c2 = st.columns([1, 2])
        metric = c1.radio("Strategy", ["nearby", "spreading"], format_func=EXT_LABELS.get)
        bps = c2.slider("Cost per unit traded (bps, one way)", 0, 60, 10)

        ls = extension["monitor_long_short"].set_index("holding_month")
        trades = extension["costs_turnover"]
        trades = trades[trades.metric.eq(metric)]
        gross = ls[metric]
        net = ext.net_of_costs(gross, trades, bps)
        be = ext.break_even_bps(gross, trades)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gross return (% / yr)", f"{1200 * gross.mean():.2f}")
        m2.metric(f"Net at {bps} bps (% / yr)", f"{1200 * net.mean():.2f}")
        m3.metric("Break-even cost (bps)", f"{be:.0f}")
        roll_share = trades.roll_turnover.mean() / trades.turnover.mean()
        m4.metric("Turnover from rolls", f"{roll_share:.0%}")

        fig = go.Figure()
        for series, name, dash in [(gross, "Gross", "solid"), (net, f"Net of {bps} bps", "dot")]:
            fig.add_trace(go.Scatter(
                x=to_dates(series.index), y=ext.cumulative_log_return(series), name=name,
                line={"color": EXT_COLORS[metric], "width": 2, "dash": dash},
            ))
        event_lines(fig)
        fig.update_layout(title=f"{EXT_LABELS[metric]} BM High4–Low4, gross and net",
                          hovermode="x unified", yaxis_title="Cumulative log return")
        st.plotly_chart(fig, width="stretch")

        grid = extension["costs_net_returns"]
        st.dataframe(
            grid[grid.metric.eq(metric)][
                ["period", "cost_bps", "avg_ret", "t_stat", "sharpe", "break_even_bps",
                 "avg_monthly_turnover", "avg_monthly_roll_turnover"]
            ].round(2),
            hide_index=True, width="stretch",
        )

with tab7:
    st.subheader("How Robust Is It?")
    if extension is None:
        st.warning(missing_extension)
    else:
        st.markdown(
            "Drop commodities and pick a window; the exact Table 1 sorts rerun on the "
            "rest. Signals outside the window are not used."
        )
        combined = load_combined()
        names = sorted(combined.commodity.unique())
        thin = extension["robustness_liquidity"].commodity.head(ext.N_THIN_MARKETS).tolist()
        c1, c2 = st.columns([2, 1])
        preset = c2.selectbox("Preset", ["None", "Thinnest markets"] + list(ext.SECTORS))
        default = thin if preset == "Thinnest markets" else ext.SECTORS.get(preset, [])
        dropped = c1.multiselect("Commodities to exclude", names, default=default)
        first = int(str(combined.month.min())[:4])
        last = int(str(combined.month.max())[:4])
        years = st.slider("Formation years", first, last, (1986, last))

        with st.spinner("Rerunning the sorts..."):
            custom, _ = ext.portfolios(combined, exclude=dropped,
                                       start=f"{years[0]}-01", end=f"{years[1]}-12")
            base, _ = ext.portfolios(combined, start=f"{years[0]}-01", end=f"{years[1]}-12")
        periods = {"Selected window": (f"{years[0]}-01", None)}
        rows = []
        for label, monthly in [("All commodities", base), ("Your selection", custom)]:
            sel = monthly[monthly.signal.eq("bm12") & monthly.portfolio.eq("High4-Low4")]
            table = ext.stats_by_period(sel, periods, keys=("metric",))
            rows.append(table.assign(universe=label))
        st.dataframe(
            pd.concat(rows)[["universe", "metric", "avg_ret", "t_stat", "sharpe", "n_months"]]
            .round(2),
            hide_index=True, width="stretch",
        )

        st.markdown("**Precomputed: drop each commodity, each sector, or the thinnest markets**")
        robust = extension["robustness_exclusions"]
        period = st.radio("Period", ["Paper sample", "Full sample"], horizontal=True)
        view = robust[robust.period.eq(period) & robust.metric.eq("nearby")].sort_values("avg_ret")
        fig = go.Figure(go.Scatter(
            x=view.avg_ret, y=view.label, mode="markers",
            marker={"size": 10, "color": EXT_COLORS["nearby"]},
            customdata=view.t_stat, hovertemplate="%{y}: %{x:.2f}% (t = %{customdata:.2f})",
        ))
        fig.update_layout(height=750, xaxis_title="Nearby BM High4–Low4 (% per year)",
                          showlegend=False)
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Boons, M. & Prado, M. P. (2019). "
    "Basis-Momentum. The Journal of Finance, "
    "74(1), 239–279."
)
