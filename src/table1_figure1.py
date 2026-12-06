"""Replicate Table 1 and Figure 1 of Boons and Prado (2019).

Construct commodity portfolios sorted on basis-momentum,
basis, and momentum, and evaluate their performance
in historical and post-publication samples.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datastream_config import PANEL_FILE, RETURNS_FILE
from portfolio_sorts import portfolio_mean, sort_members, summarize
from table4_table5 import maturity_signals

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "_output" / "table1_figure1"

SIGNALS = ["bm12", "basis", "momentum"]

SIGNAL_LABELS = {
    "bm12": "Basis-momentum",
    "basis": "Basis",
    "momentum": "Momentum",
}

PERIODS = {
    "historical": ("1986-01", "2014-02"),
    "paper_comparison": ("1986-02", "2014-02"),
    "post_sample": ("2014-03", None),
    "pre_publication": ("2014-03", "2019-02"),
    "post_publication": ("2019-03", None),
    "extended": ("1986-01", None),
}

def signals_and_outcomes(returns, panel):
    """Combine formation-month signals with next-month returns."""

    returns = returns.copy()
    panel = panel.copy()

    returns["month"] = pd.PeriodIndex(
        returns["month"], freq="M"
    )

    panel["month"] = pd.PeriodIndex(
        panel["month"], freq="M"
    )

    signals = maturity_signals(returns)[
        ["commodity", "month", "bm12", "momentum"]
    ]

    prices = panel.pivot(
        index=["commodity", "month"],
        columns="nearby_rank",
        values="settlement",
    ).reindex(columns=[1, 2])

    outcomes = returns.pivot(
        index=["commodity", "month"],
        columns="nearby_rank",
        values="monthly_return",
    ).reindex(columns=[1, 2])

    basis = (prices[2] / prices[1] - 1).where(
        (prices[1] > 0) & (prices[2] > 0)
    )

    basis = basis.rename("basis").reset_index()

    outcomes = pd.DataFrame({
        "nearby": outcomes[1],
        "spreading": outcomes[1] - outcomes[2],
    }).reset_index()

    combined = signals.merge(
        basis,
        on=["commodity", "month"],
        how="left",
        validate="one_to_one",
    )

    combined = combined.merge(
        outcomes,
        on=["commodity", "month"],
        how="left",
        validate="one_to_one",
    )

    return combined


def portfolio_series(returns, panel, common=True):
    """Construct monthly characteristic-sorted portfolios.

    By default, use commodities with all three signals available
    so that the sorts share a common eligible universe.
    """

    combined = signals_and_outcomes(returns, panel)
    return portfolios_from_combined(combined, common=common)


def portfolios_from_combined(combined, common=True):
    """Sort an existing signal/outcome frame into monthly portfolios.

    Split out of ``portfolio_series`` so the extension can rerun the exact
    Table 1 sorts on a subset of commodities or months.
    """

    rows = []
    memberships = []

    for month, group in combined.groupby("month", sort=True):

        if common:
            group = group.dropna(subset=SIGNALS)

        indexed = group.set_index("commodity")

        for signal in SIGNALS:

            selections = sort_members(group, signal)

            if selections is None:
                continue

            for portfolio, names in selections.items():

                for name in names:

                    memberships.append({
                        "month": str(month),
                        "holding_month": str(month + 1),
                        "signal": signal,
                        "portfolio": portfolio,
                        "commodity": name,
                        "signal_value": indexed.loc[name, signal],
                    })
            for metric in ["nearby", "spreading"]:

                values = {}

                for portfolio, names in selections.items():

                    values[portfolio] = portfolio_mean(
                        indexed[metric],
                        names,
                    )

                # Long High4 and short Low4
                values["High4-Low4"] = (
                    values["High4"] - values["Low4"]
                )

                for portfolio, value in values.items():

                    rows.append({
                        "month": str(month),
                        "holding_month": str(month + 1),
                        "signal": signal,
                        "metric": metric,
                        "portfolio": portfolio,
                        "value": value,
                        "n_eligible": sum(
                            len(names)
                            for names in selections.values()
                        ),
                    })

    return pd.DataFrame(rows), pd.DataFrame(memberships)

def select_period(frame, start, end=None):
    """Filter observations by return realization month."""

    dates = pd.PeriodIndex(
        frame["holding_month"], freq="M"
    )

    mask = dates >= pd.Period(start, freq="M")

    if end is not None:
        mask &= dates <= pd.Period(end, freq="M")

    return frame.loc[mask].copy()


def period_stats(monthly):
    """Calculate portfolio statistics across sample periods."""

    results = []

    for name, (start, end) in PERIODS.items():

        sample = select_period(monthly, start, end)

        if sample.empty or sample["value"].notna().sum() == 0:
            continue

        stats = summarize(
            sample,
            ["metric", "signal", "portfolio"],
        )

        stats["period"] = name

        results.append(stats)

    if not results:
        raise ValueError("No valid portfolio returns found.")

    return pd.concat(results, ignore_index=True)

def format_table1(stats):
    """Reshape statistics into the paper's Table 1 layout."""

    columns = [
        ("bm12", "High4"),
        ("bm12", "Mid"),
        ("bm12", "Low4"),
        ("bm12", "High4-Low4"),
        ("basis", "High4-Low4"),
        ("momentum", "High4-Low4"),
    ]

    labels = [
        "BM High4",
        "BM Mid",
        "BM Low4",
        "BM High4-Low4",
        "Basis High4-Low4",
        "Momentum High4-Low4",
    ]

    statistics = {
        "avg_ret": "Average return (%)",
        "t_stat": "t-statistic",
        "sharpe": "Sharpe ratio",
    }

    rows = []

    for (period, metric), group in stats.groupby(
        ["period", "metric"], sort=False
    ):
        indexed = group.set_index(["signal", "portfolio"])

        for stat, label in statistics.items():
            row = {
                "period": period,
                "metric": metric,
                "statistic": label,
            }

            for key, name in zip(columns, labels):
                row[name] = (
                    indexed.loc[key, stat]
                    if key in indexed.index
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)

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

def export_factors(monthly):
    """Export monthly High4-minus-Low4 factor returns."""

    factors = monthly[
        monthly["portfolio"] == "High4-Low4"
    ].copy()

    factors = factors.pivot(
        index="holding_month",
        columns=["signal", "metric"],
        values="value",
    )

    factors.columns = [
        f"{signal}_{metric}"
        for signal, metric in factors.columns
    ]

    factors = factors.sort_index().reset_index()

    return factors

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