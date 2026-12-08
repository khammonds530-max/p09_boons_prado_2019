
"""Compare basis-momentum under the paper and GSCI-style roll rules."""

import numpy as np
import pandas as pd

from build_futures_dataset import load
from build_futures_signals import calculate_basis, maturity_signals
from data_config import PANEL_FILE
from gsci_roll import GSCI_RETURNS_FILE
from settings import config
from portfolio_sorts import summary_stats
from table1 import (
    SIGNALS,
    signals_and_outcomes,
    portfolios_from_combined,
)


GSCI_OUTPUT_DIR = config("OUTPUT_DIR") / "gsci"

COMPARISON_FILE = GSCI_OUTPUT_DIR / "roll_comparison.csv"
MONTHLY_FILE = GSCI_OUTPUT_DIR / "roll_comparison_monthly.csv"
TABLE_FILE = GSCI_OUTPUT_DIR / "roll_comparison.tex"

SAMPLE_START = "2010-03"
SAMPLE_END = "2014-02"


def build_signals(returns, basis):
    """Recalculate momentum and basis-momentum for a roll rule."""
    signals = maturity_signals(returns).rename(
        columns={"bm12": "basis_momentum"}
    )

    return signals.merge(
        basis,
        on=["commodity", "month"],
        how="left",
        validate="one_to_one",
    )


def common_universe(paper, gsci):
    """Restrict both specifications to common observable signals."""
    keys = ["commodity", "month"]

    paper_valid = paper.loc[
        np.isfinite(paper[SIGNALS]).all(axis=1),
        keys,
    ]

    gsci_valid = gsci.loc[
        np.isfinite(gsci[SIGNALS]).all(axis=1),
        keys,
    ]

    common = paper_valid.merge(
        gsci_valid,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    paper = paper.merge(
        common,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    gsci = gsci.merge(
        common,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    return paper, gsci


def bm_portfolios(combined):
    """Reuse the existing Table 1 basis-momentum portfolio sorts."""
    monthly, _ = portfolios_from_combined(
        combined, common=True
    )

    return monthly.loc[
        monthly["signal"].eq("bm12")
        & monthly["portfolio"].eq("High4-Low4")
    ].copy()


def compare_portfolios(paper, gsci):
    """Match portfolio returns over identical realized months."""
    keys = ["holding_month", "metric"]

    matched = paper[keys + ["value"]].merge(
        gsci[keys + ["value"]],
        on=keys,
        how="inner",
        suffixes=("_paper", "_gsci"),
        validate="one_to_one",
    )

    dates = pd.PeriodIndex(
        matched["holding_month"], freq="M"
    )

    matched = matched.loc[
        (dates >= pd.Period(SAMPLE_START))
        & (dates <= pd.Period(SAMPLE_END))
    ]

    # Require both specifications and both return metrics
    # to be observable in every retained holding month.
    wide = matched.pivot(
        index="holding_month",
        columns="metric",
        values=["value_paper", "value_gsci"],
    )

    required = pd.MultiIndex.from_product(
        [
            ["value_paper", "value_gsci"],
            ["nearby", "spreading"],
        ]
    )

    wide = wide.reindex(columns=required)

    complete = wide.index[
        np.isfinite(wide).all(axis=1)
    ]

    matched = matched.loc[
        matched["holding_month"].isin(complete)
    ].copy()

    matched["difference"] = (
        matched["value_gsci"]
        - matched["value_paper"]
    )

    return matched.sort_values(
        ["holding_month", "metric"]
    ).reset_index(drop=True)


def comparison_stats(monthly):
    """Summarize both roll rules over the matched sample."""
    rows = []

    for metric, group in monthly.groupby("metric"):
        paper = summary_stats(group["value_paper"])
        gsci = summary_stats(group["value_gsci"])

        for stat, label in [
            ("avg_ret", "Annualized return (%)"),
            ("t_stat", "t-statistic"),
            ("sharpe", "Sharpe ratio"),
            ("n_months", "Holding months"),
        ]:
            rows.append({
                "Portfolio": metric.capitalize(),
                "Statistic": label,
                "Paper roll": paper[stat],
                "GSCI-style roll": gsci[stat],
                "Difference": gsci[stat] - paper[stat],
            })

    return pd.DataFrame(rows)


def main():
    """Generate the matched-sample roll sensitivity comparison."""
    panel = load(PANEL_FILE)
    gsci_returns = load(GSCI_RETURNS_FILE)

    paper_returns = gsci_returns.copy()
    paper_returns["monthly_return"] = (
        paper_returns["paper_return"]
    )

    basis = calculate_basis(panel)

    paper_signals = build_signals(
        paper_returns, basis
    )

    gsci_signals = build_signals(
        gsci_returns, basis
    )

    paper_combined = signals_and_outcomes(
        paper_signals, paper_returns
    )

    gsci_combined = signals_and_outcomes(
        gsci_signals, gsci_returns
    )

    paper_combined, gsci_combined = common_universe(
        paper_combined, gsci_combined
    )

    paper_monthly = bm_portfolios(paper_combined)
    gsci_monthly = bm_portfolios(gsci_combined)

    matched = compare_portfolios(
        paper_monthly, gsci_monthly
    )

    if matched.empty:
        raise ValueError("No common portfolio return months.")

    comparison = comparison_stats(matched)

    GSCI_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    matched.to_csv(MONTHLY_FILE, index=False)
    comparison.to_csv(COMPARISON_FILE, index=False)

    TABLE_FILE.write_text(
        comparison.to_latex(
            index=False,
            escape=True,
            float_format="%.2f",
        )
    )

    print("\nGSCI-STYLE ROLL COMPARISON")
    print(comparison.round(4).to_string(index=False))

    months = sorted(matched["holding_month"].unique())

    print("\nMATCHED SAMPLE")
    print("First holding month:", months[0])
    print("Last holding month:", months[-1])
    print("Number of holding months:", len(months))

    expected = pd.period_range(
        SAMPLE_START, SAMPLE_END, freq="M"
    ).astype(str)

    excluded = sorted(set(expected) - set(months))

    print("Excluded holding months:", excluded)

    print("\nCOMMON ELIGIBLE UNIVERSE")
    eligible = paper_combined.groupby("month")[
        "commodity"
    ].nunique()

    eligible = eligible.loc[
        eligible.index.isin(
            pd.PeriodIndex(months, freq="M") - 1
        )
    ]

    print(eligible.describe().round(2).to_string())

    print(f"\nSaved comparison: {COMPARISON_FILE}")
    print(f"Saved monthly returns: {MONTHLY_FILE}")
    print(f"Saved LaTeX table: {TABLE_FILE}")


if __name__ == "__main__":
    main()
