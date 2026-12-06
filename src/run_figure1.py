"""Build Figure 1: cumulative returns of the Table 1 High4-minus-Low4 portfolios.

Reads the monthly portfolio returns written by ``run_table1.py``, so the
figure plots exactly the portfolios in Table 1, over the paper's sample, and
writes ``FIGURE1_DIR/figure1_all_historical.png``.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_config import FIGURE1_DIR as OUTPUT_DIR
from analysis_config import SAMPLE_END, SAMPLE_START, TABLE1_DIR
from table1 import SIGNAL_LABELS, SIGNALS, select_period

TABLE1_RETURNS = TABLE1_DIR / "monthly_portfolio_returns.csv"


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
    """Plot Figure 1 from Table 1's monthly portfolio returns."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # round_trip parsing reads back exactly the floats Table 1 wrote.
    monthly = pd.read_csv(TABLE1_RETURNS, dtype={"month": str, "holding_month": str},
                          float_precision="round_trip")
    filename = OUTPUT_DIR / "figure1_all_historical.png"
    plot_figure1(monthly, start=SAMPLE_START, end=SAMPLE_END, filename=filename)
    print(f"Saved {filename}")


if __name__ == "__main__":
    main()
