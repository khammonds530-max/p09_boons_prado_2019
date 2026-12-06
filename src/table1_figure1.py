"""Table 1 and Figure 1: commodity portfolios sorted on basis-momentum.

Pure calculations: formation-month signals and next-month outcomes, the
High4/Mid/Low4 sorts on basis-momentum, basis and momentum (a common universe
in which all three signals exist), statistics by sample period, and the Table 1
layout. ``run_table1_figure1.py`` reads the data and writes the outputs.
"""


import numpy as np
import pandas as pd

from analysis_config import (
    PAPER_WINDOW,
    POST_PUBLICATION_START,
    POST_SAMPLE_START,
    PUBLISHED,
    SAMPLE_END,
    SAMPLE_START,
)
from build_futures_signals import maturity_signals
from portfolio_sorts import portfolio_mean, sort_members, summarize

SIGNALS = ["bm12", "basis", "momentum"]

SIGNAL_LABELS = {
    "bm12": "Basis-momentum",
    "basis": "Basis",
    "momentum": "Momentum",
}

PERIODS = {
    "historical": (SAMPLE_START, SAMPLE_END),
    "paper_comparison": PAPER_WINDOW,
    "post_sample": (POST_SAMPLE_START, None),
    "pre_publication": (POST_SAMPLE_START, PUBLISHED),
    "post_publication": (POST_PUBLICATION_START, None),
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
