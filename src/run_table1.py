"""Build Table 1: portfolio statistics and the Table 1 layout.

Reads the shared futures signals and returns, forms the basis-momentum, basis
and momentum sorts with ``table1``, and writes to ``TABLE1_DIR``: monthly
portfolio returns (which Figure 1 and the update read), memberships,
statistics by sample period, Table 1 (CSV, HTML, LaTeX) and the
High4-minus-Low4 factor returns.
"""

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