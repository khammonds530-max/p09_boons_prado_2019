"""Charts for ChartBook."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis_config import (
    TABLE1_DIR,
    UPDATE_DIR,
    PAPER_WINDOW,
    PUBLISHED,
)
from run_update import LABELS, COLORS, long_short


def build_interactive_returns():
    monthly = pd.read_csv(
        TABLE1_DIR / "monthly_portfolio_returns.csv"
    )

    rows = long_short(monthly)

    rows = rows[
        rows["holding_month"] >= PAPER_WINDOW[0]
    ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Nearby returns",
            "Spreading returns",
        ],
        vertical_spacing=0.12,
    )

    for row, metric in enumerate(
        ["nearby", "spreading"], start=1
    ):

        wide = rows.loc[
            rows.metric.eq(metric)
        ].pivot(
            index="holding_month",
            columns="signal",
            values="value",
        ).sort_index()

        wide.index = pd.PeriodIndex(
            wide.index, freq="M"
        )

        wide = wide.reindex(
            pd.period_range(
                wide.index.min(),
                wide.index.max(),
                freq="M",
            )
        )

        wide["basis"] = -wide["basis"]

        dates = wide.index.to_timestamp(how="end")

        for signal in ["bm12", "basis", "momentum"]:

            returns = wide[signal]

            cumulative = (
                np.log1p(returns.fillna(0))
                .cumsum()
                .where(returns.notna())
            )

            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=cumulative,
                    name=LABELS[signal],
                    legendgroup=signal,
                    showlegend=(row == 1),
                    line=dict(
                        color=COLORS[signal],
                        width=2,
                    ),
                    connectgaps=False,
                    hovertemplate=(
                        "%{x|%B %Y}<br>"
                        "Cumulative log return: "
                        "%{y:.3f}<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )

        for month in [PAPER_WINDOW[1], PUBLISHED]:

            date = pd.Period(
                month, freq="M"
            ).to_timestamp(how="end")

            fig.add_vline(
                x=date,
                line_dash="dash",
                line_color="gray",
                row=row,
                col=1,
            )

        fig.update_yaxes(
            title_text="Cumulative log return",
            row=row,
            col=1,
        )

    fig.update_layout(
        title="Basis-Momentum Strategy Performance",
        template="plotly_white",
        height=750,
        hovermode="x unified",
        legend=dict(orientation="h"),
    )

    fig.update_xaxes(
        rangeslider_visible=True,
        row=2,
        col=1,
    )

    UPDATE_DIR.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        UPDATE_DIR / "update_interactive.html",
        include_plotlyjs=True,
        full_html=True,
    )


if __name__ == "__main__":
    build_interactive_returns()