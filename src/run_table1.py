"""Build Table 1: portfolio statistics and the Table 1 layout.

Reads the shared futures signals and returns, forms the basis-momentum, basis
and momentum sorts with ``table1``, and writes to ``TABLE1_DIR``: monthly
portfolio returns (which Figure 1 and the update read), memberships,
statistics by sample period, Table 1 (CSV, HTML, LaTeX) and the
High4-minus-Low4 factor returns.
"""

import pandas as pd

from analysis_config import SAMPLE_START
from analysis_config import TABLE1_DIR as OUTPUT_DIR
from build_futures_dataset import load
from data_config import RETURNS_FILE, SIGNALS_FILE
from table1 import (
    export_factors,
    format_table1,
    period_stats,
    portfolio_series,
    select_period,
)


def paper_targets():
    """The paper's Table 1 for 1986-02 to 2014-02 (2017 manuscript, Panels A and B).

    Annualized average returns (%) and t statistics, transcribed for the
    comparison with the paper; never used to choose filters.
    """
    panels = {
        "nearby": [
            ("bm12", "High4", 13.56, 3.82),
            ("bm12", "Mid", 2.43, 0.98),
            ("bm12", "Low4", -3.21, -1.09),
            ("bm12", "High4-Low4", 16.77, 4.23),
            ("basis", "High4-Low4", -6.07, -1.48),
            ("momentum", "High4-Low4", 14.53, 2.92),
        ],
        "spreading": [
            ("bm12", "High4", 0.42, 0.61),
            ("bm12", "Mid", -0.48, -2.0),
            ("bm12", "Low4", -4.75, -7.42),
            ("bm12", "High4-Low4", 5.17, 5.6),
            ("basis", "High4-Low4", 0.27, 0.28),
            ("momentum", "High4-Low4", 0.36, 0.41),
        ],
    }
    rows = [
        {"metric": metric, "signal": signal, "portfolio": portfolio, "avg_ret": avg_ret,
         "t_stat": t_stat,
         "source": f"Boons and Prado (2017 manuscript) Table 1 Panel {'A' if metric == 'nearby' else 'B'}, "
                   "sample 1986-02 to 2014-02"}
        for metric, values in panels.items()
        for signal, portfolio, avg_ret, t_stat in values
    ]
    return pd.DataFrame(rows)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    signals = load(SIGNALS_FILE)
    returns = load(RETURNS_FILE)

    print("Loaded futures data.")

    monthly, memberships = portfolio_series(signals, returns)

    if monthly.empty:
        raise ValueError("No portfolios could be formed.")

    monthly = select_period(monthly, SAMPLE_START)
    memberships = select_period(memberships, SAMPLE_START)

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