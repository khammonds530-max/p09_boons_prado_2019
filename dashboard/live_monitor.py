
"""Automatically refreshing soft commodities monitor."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from update_monitor import (
    current_snapshot_dir,
    monitor_update_due,
    weekly_curve_comparison,
)

ROOT = Path(__file__).resolve().parents[1]

SIGNALS = {
    "Basis": "basis",
    "Momentum": "momentum",
    "Basis-Momentum": "basis_momentum",
}


@st.fragment(run_every="1h")
def render_live_monitor():
    """Display the latest monitor outputs and refresh every hour."""

    st.subheader("Live Soft Commodities Monitor")

    st.markdown(
        "Monitor the latest available futures settlements and "
        "monthly characteristics for Cotton, Coffee, Cocoa "
        "and Orange Juice."
    )

    st.caption(
        "Source: WRDS Datastream | Daily settlement data, "
        "not an intraday market feed."
    )

    # Automatic and manual data acquisition
    manual_refresh = st.button(
        "Refresh market data",
        key="refresh_monitor",
    )

    now = pd.Timestamp.now(tz="America/Chicago")

    last_attempt = st.session_state.get(
        "monitor_last_attempt"
    )

    # Avoid repeatedly querying WRDS if an update fails.
    retry_allowed = (
        last_attempt is None
        or now - last_attempt >= pd.Timedelta(hours=1)
    )

    automatic_refresh = (
        monitor_update_due(now)
        and retry_allowed
    )

    if manual_refresh or automatic_refresh:

        st.session_state["monitor_last_attempt"] = now

        with st.spinner("Retrieving latest WRDS data..."):

            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "src" / "update_monitor.py"),
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    stdin=subprocess.DEVNULL,
                )

                if result.returncode == 0:
                    st.success("Monitor successfully updated.")

                elif result.returncode == 2:
                    st.info("Another monitor update is already running.")

                else:
                    st.warning(
                        "WRDS update failed. Displaying previously "
                        "saved data if available."
                    )

            except subprocess.TimeoutExpired:
                st.warning(
                    "WRDS connection timed out. "
                    "Please try again later."
                )

    # Read all files from the same published snapshot.
    try:
        snapshot_dir = current_snapshot_dir()

        metadata = json.loads(
            (snapshot_dir / "metadata.json").read_text()
        )

        signals = pd.read_parquet(
            snapshot_dir / "signals.parquet"
        )

        curves = pd.read_parquet(
            snapshot_dir / "latest_curves.parquet"
        )

        coverage = pd.read_parquet(
            snapshot_dir / "coverage.parquet"
        )

        daily_curves = pd.read_parquet(
            snapshot_dir / "daily_curves.parquet"
        )

    except (OSError, ValueError, KeyError, TypeError):
        st.info(
            "Monitor data unavailable. Click Refresh market data "
            "or run python src/update_monitor.py."
        )
        return

    signals["month"] = pd.to_datetime(
        signals["month"].astype(str)
    )

    # Data freshness
    updated = pd.Timestamp(
        metadata["updated_utc"]
    ).tz_convert("America/Chicago")

    latest_date = pd.to_datetime(
        coverage["latest_date"]
    ).min()

    age = (
        pd.Timestamp.now(tz="America/Chicago").date()
        - latest_date.date()
    ).days

    # Select latest month with all three signals for all four
    complete = signals.dropna(
        subset=list(SIGNALS.values())
    )

    counts = complete.groupby("month")["commodity"].nunique()
    common_months = counts[counts == 4]

    latest_month = (
        common_months.index.max()
        if not common_months.empty
        else None
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Active commodities", len(coverage))

    c2.metric(
        "Oldest latest settlement",
        latest_date.strftime("%b %d, %Y"),
    )

    c3.metric(
        "Latest common signal month",
        latest_month.strftime("%b %Y")
        if latest_month is not None
        else "Unavailable",
    )

    c4.metric("Data age", f"{age} days")

    st.caption(
        f"Last successful update: "
        f"{updated.strftime('%b %d, %Y %I:%M %p %Z')} | "
        "Scheduled incremental acquisition: 6 PM CT, "
        "Monday–Friday. "
        "Automatic update checks occur hourly. "
        "New observations depend on WRDS publication schedules. "
        "Use the manual refresh button to check for new data immediately."
    )

    if age > 5:
        st.warning(
            "Market data may be stale. Updates depend on "
            "WRDS publication and exchange trading schedules."
        )

    st.divider()

    # Latest monthly rankings
    st.subheader("Latest Monthly Commodity Rankings")

    characteristic = st.selectbox(
        "Ranking characteristic",
        list(SIGNALS.keys()),
        index=2,
        key="live_ranking_signal",
    )

    signal_column = SIGNALS[characteristic]

    if latest_month is not None:

        rankings = complete[
            complete["month"] == latest_month
        ].sort_values(
            signal_column,
            ascending=False,
        ).reset_index(drop=True)

        rankings["Rank"] = rankings.index + 1

        fig = px.bar(
            rankings,
            x=signal_column,
            y="commodity",
            orientation="h",
            color=signal_column,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            labels={
                signal_column: characteristic,
                "commodity": "Commodity",
            },
        )

        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat=".1%")
        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="live_rankings_chart",
        )

        table = rankings[
            ["Rank", "commodity", *SIGNALS.values()]
        ].rename(columns={
            "commodity": "Commodity",
            "basis": "Basis",
            "momentum": "Momentum",
            "basis_momentum": "Basis-Momentum",
        })

        for column in SIGNALS:
            table[column] = table[column].map(
                lambda value: f"{value:.2%}"
            )

        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
        )

    else:
        st.warning("No complete common signal month available.")

    st.caption(
        "Rankings use completed monthly observations only. "
        "The four-commodity universe is insufficient to "
        "construct the paper's High4-Low4 portfolios."
    )

    st.divider()

    # Current futures curves
    st.subheader("Latest Available Futures Curves")

    commodity = st.selectbox(
        "Monitor commodity",
        sorted(curves["commodity"].unique()),
        key="live_curve_commodity",
    )

    curve = curves[
        curves["commodity"] == commodity
    ].copy()

    curve = curve.sort_values("delivery_month")

    fig = px.line(
        curve,
        x="delivery_month",
        y="settlement",
        markers=True,
        hover_data=["dsmnem", "volume", "openinterest"],
        labels={
            "delivery_month": "Contract Delivery Month",
            "settlement": "Settlement Price",
        },
        title=(
            f"{commodity} | "
            f"{curve['date_'].max():%Y-%m-%d}"
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="live_curve_chart",
    )

    st.caption(
        "Shows available contracts on the latest observation "
        "date, rather than only the four replication-eligible "
        "nearby contracts."
    )

    st.dataframe(
        curve[
            [
                "delivery_month",
                "settlement",
                "volume",
                "openinterest",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    st.subheader("Weekly Futures Curve Comparison")

    weekly_commodity = st.selectbox(
        "Select commodity",
        sorted(daily_curves["commodity"].unique()),
        key="weekly_commodity",
    )

    weekly_ticker = daily_curves.loc[
        daily_curves["commodity"] == weekly_commodity,
        "ticker",
    ].iloc[0]

    previous, current, comparison = weekly_curve_comparison(
        daily_curves,
        weekly_ticker,
    )

    if previous.empty or current.empty:
        st.info(
            "Settlement data for two consecutive weeks "
            "is not yet available."
        )

    else:
        previous_date = previous["date_"].max().strftime("%b %d, %Y")
        current_date = current["date_"].max().strftime("%b %d, %Y")

        st.caption(
            f"Previous week: {previous_date} | "
            f"Latest available week: {current_date}"
        )

        plot_data = pd.concat(
            [
                previous.assign(observation=previous_date),
                current.assign(observation=current_date),
            ],
            ignore_index=True,
        )

        fig = px.line(
            plot_data,
            x="delivery_month",
            y="settlement",
            color="observation",
            markers=True,
            title=f"{weekly_commodity}: Weekly Futures Curves",
            labels={
                "delivery_month": "Delivery Month",
                "settlement": "Settlement Price",
                "observation": "Observation Date",
            },
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Each curve uses the latest available settlement "
            "date in its calendar week. The latest week may "
            "be incomplete due to WRDS publication delays."
        )

        if comparison.empty:
            st.info("No identical contracts available for comparison.")

        else:
            st.write("Contract-Level Price Changes")

            display = comparison[
                [
                    "delivery_month",
                    "settlement_previous",
                    "settlement_current",
                    "price_change",
                    "pct_change",
                ]
            ].rename(columns={
                "delivery_month": "Delivery Month",
                "settlement_previous": "Previous Settlement",
                "settlement_current": "Latest Settlement",
                "price_change": "Price Change",
                "pct_change": "Percentage Change",
            })

            st.dataframe(
                display.style.format({
                    "Previous Settlement": "{:,.2f}",
                    "Latest Settlement": "{:,.2f}",
                    "Price Change": "{:+,.2f}",
                    "Percentage Change": "{:+.2%}",
                }),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Price changes compare identical futures contracts "
                "to avoid contract-roll effects."
            )

    st.divider()

    # Historical signal trends
    st.subheader("Recent Monthly Signal Trends")

    selected_signal = st.selectbox(
        "Characteristic",
        list(SIGNALS.keys()),
        index=2,
        key="live_trend_signal",
    )

    column = SIGNALS[selected_signal]

    fig = px.line(
        signals.dropna(subset=[column]).sort_values("month"),
        x="month",
        y=column,
        color="commodity",
        markers=True,
        labels={
            "month": "Month",
            column: selected_signal,
            "commodity": "Commodity",
        },
    )

    fig.update_yaxes(tickformat=".0%")
    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="live_trends_chart",
    )

    with st.expander("Data coverage and freshness"):
        st.dataframe(
            coverage,
            hide_index=True,
            use_container_width=True,
        )
