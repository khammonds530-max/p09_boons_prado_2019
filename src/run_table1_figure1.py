"""Build Table 1 and Figure 1: portfolio statistics, tables and the cumulative-return figure.

Reads the shared monthly panel and returns, forms the basis-momentum, basis and
momentum sorts with ``table1_figure1``, and writes to ``TABLE1_FIGURE1_DIR``:
monthly portfolio returns, memberships, statistics by sample period, Table 1
(CSV, HTML, LaTeX), the High4-minus-Low4 factor returns and Figure 1.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_config import TABLE1_FIGURE1_DIR as OUTPUT_DIR
from data_config import PANEL_FILE, RETURNS_FILE
from table1_figure1 import (
    SIGNAL_LABELS,
    SIGNALS,
    export_factors,
    format_table1,
    period_stats,
    portfolio_series,
    select_period,
)


def plot_figure1(monthly, start, end, filename):
    """Plot cumulative nearby and spreading strategy returns."""

    sample = select_period(monthly, start, end)

    sample = sample[
        sample["portfolio"] == "High4-Low4"
    ].copy()

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 9),
        sharex=True,
    )

    for ax, metric in zip(
        axes, ["nearby", "spreading"]
    ):

        subset = sample[sample["metric"] == metric]

        wide = subset.pivot(
            index="holding_month",
            columns="signal",
            values="value",
        ).reindex(columns=SIGNALS).sort_index()

        # Compare strategies over the same available months
        valid = wide.dropna()

        if valid.empty:
            ax.set_title(f"No valid {metric} returns")
            continue

        calendar = pd.period_range(
            valid.index.min(), valid.index.max(), freq="M"
        )

        missing = len(calendar) - len(valid)

        if missing:
            print(
                f"Warning: {metric} figure excludes "
                f"{missing} missing common months."
            )

        # Reverse basis only for Figure 1
        valid = valid.copy()
        valid["basis"] = -valid["basis"]

        if (valid <= -1).any().any():
            raise ValueError(
                "Nonpositive wealth: log plot is undefined."
            )

        wealth = np.log1p(valid).cumsum()

        wealth.index = pd.PeriodIndex(
            wealth.index, freq="M"
        ).to_timestamp(how="end")

        initial_date = (
            pd.Period(valid.index[0], freq="M") - 1
        ).to_timestamp(how="end")

        initial = pd.DataFrame(
            0.0,
            index=[initial_date],
            columns=SIGNALS,
        )

        wealth = pd.concat([initial, wealth])
        
        # Preserve calendar gaps without imputing missing returns.
        calendar_dates = pd.period_range(
            start=pd.Period(initial_date, freq="M"),
            end=pd.Period(valid.index[-1], freq="M"),
            freq="M",
        ).to_timestamp(how="end")

        wealth = wealth.reindex(calendar_dates)

        for signal in SIGNALS:

            ax.plot(
                wealth.index,
                wealth[signal],
                label=(
                    "Basis (reversed)"
                    if signal == "basis"
                    else SIGNAL_LABELS[signal]
                ),
            )

        ax.set_title(
            f"Cumulative {metric} returns (1986–2014)"
            + (f" — {missing} missing month(s)" if missing else "")
        )

        ax.set_ylabel("Cumulative log return")
        ax.axhline(0, linestyle="--", linewidth=0.7)
        ax.legend()
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")

    plt.close(fig)

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns = pd.read_parquet(RETURNS_FILE)
    panel = pd.read_parquet(PANEL_FILE)

    print("Loaded futures data.")

    monthly, memberships = portfolio_series(
        returns, panel
    )

    if monthly.empty:
        raise ValueError("No portfolios could be formed.")

    monthly = select_period(monthly, "1986-01")
    memberships = select_period(memberships, "1986-01")

    monthly.to_csv(
        OUTPUT_DIR / "monthly_portfolio_returns.csv",
        index=False,
    )

    memberships.to_csv(
        OUTPUT_DIR / "table1_memberships.csv",
        index=False,
    )

    stats = period_stats(monthly)

    stats.to_csv(
        OUTPUT_DIR / "table1_statistics.csv",
        index=False,
    )

    table1 = format_table1(stats)

    table1.to_csv(
        OUTPUT_DIR / "table1.csv",
        index=False,
    )

    table1.round(3).to_html(
        OUTPUT_DIR / "table1.html",
        index=False,
    )
    
    table1.to_latex(
        OUTPUT_DIR / "table1.tex",
        index=False,
        float_format="%.3f",
        escape=True,
    )

    plot_figure1(
        monthly,
        start="1986-01",
        end="2014-02",
        filename=OUTPUT_DIR / "figure1_all_historical.png",
    )

    factors = export_factors(monthly)

    factors.to_csv(
        OUTPUT_DIR / "high4_low4.csv",
        index=False,
    )

    print("\nHistorical High4-Low4 results:")

    print(
        stats.loc[
            (stats["period"] == "historical")
            & (stats["portfolio"] == "High4-Low4"),
            [
                "metric",
                "signal",
                "avg_ret",
                "t_stat",
                "sharpe",
                "n_months",
            ],
        ].to_string(index=False)
    )

    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()