"""Replicate Table 1 and Figure 1 of Boons and Prado (2019).

Construct commodity portfolios sorted on basis-momentum,
basis, and momentum, and evaluate their performance
in historical and post-publication samples.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from part4_analysis import (
    maturity_signals,
    sort_members,
    portfolio_mean,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "_data" / "part4"
OUTPUT_DIR = ROOT / "_output" / "part2"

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
    """Construct monthly characteristic-sorted portfolios."""

    combined = signals_and_outcomes(returns, panel)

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
    """Reshape portfolio statistics into Table 1 format."""

    table = stats.pivot(
        index=["period", "metric", "signal"],
        columns="portfolio",
        values=["avg_ret", "t_stat", "sharpe"],
    )

    table.columns = [
        f"{stat}_{portfolio}"
        for stat, portfolio in table.columns
    ]

    table = table.reset_index()

    table["signal"] = table["signal"].replace(
        SIGNAL_LABELS
    )

    return table

def format_table1_paper(stats):
    """Format Table 1 using the original paper's layout."""

    columns = [
        ("bm12", "High4"),
        ("bm12", "Mid"),
        ("bm12", "Low4"),
        ("bm12", "High4-Low4"),
        ("basis", "High4-Low4"),
        ("momentum", "High4-Low4"),
    ]

    labels = pd.MultiIndex.from_tuples([
        (SIGNAL_LABELS[signal], portfolio)
        for signal, portfolio in columns
    ])

    rows = []
    index = []

    for metric in ["nearby", "spreading"]:

        panel_name = (
            "Panel A: Nearby returns"
            if metric == "nearby"
            else "Panel B: Spreading returns"
        )

        for period in PERIODS:

            sample = stats.loc[
                (stats["period"] == period)
                & (stats["metric"] == metric)
            ]

            if sample.empty:
                continue

            lookup = sample.set_index(
                ["signal", "portfolio"]
            ).reindex(columns)

            for stat, label in [
                ("avg_ret", "Avg. ret."),
                ("t_stat", "(t)"),
                ("sharpe", "Sharpe"),
            ]:

                values = lookup[stat].tolist()

                formatted = [
                    (
                        f"({v:.2f})"
                        if stat == "t_stat"
                        else f"{v:.2f}"
                    )
                    if pd.notna(v) else "--"
                    for v in values
                ]

                rows.append(formatted)
                index.append(
                    (panel_name, period, label)
                )

    return pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(
            index,
            names=["Panel", "Sample", "Statistic"],
        ),
        columns=labels,
    )


def cumulative_log_returns(monthly, metric, start, end=None):
    """Return observed-month cumulative log returns and missing calendar months.

    All three strategies use the same valid months. Missing observations stay
    missing and break the plotted lines. After a gap the cumulative sum resumes
    over observed months only; it is not an uninterrupted wealth history.
    """
    sample = select_period(monthly, start, end)
    subset = sample.loc[
        (sample["portfolio"] == "High4-Low4")
        & (sample["metric"] == metric)
    ]
    wide = subset.pivot(
        index="holding_month", columns="signal", values="value"
    ).reindex(columns=SIGNALS).sort_index()
    wide.index = pd.PeriodIndex(wide.index, freq="M")
    wide = wide.where(np.isfinite(wide))

    # Without an explicit end, stop at the last observed return, not the
    # final formation month whose next-month return is not yet available.
    if end is None:
        observed = wide.dropna(how="all")
        if observed.empty:
            return wide.iloc[:0], pd.PeriodIndex([], freq="M")
        end = observed.index.max()

    calendar = pd.period_range(start=start, end=end, freq="M")
    wide = wide.reindex(calendar)
    missing = wide.isna().any(axis=1)
    wide.loc[missing, :] = np.nan
    missing_months = wide.index[missing]

    # Reverse basis ONLY for this figure, never for the exported factors.
    wide["basis"] = -wide["basis"]
    if (wide <= -1).any().any():
        raise ValueError("Log returns undefined for returns <= -100%.")

    cumulative = np.log1p(wide).cumsum(skipna=True)
    return cumulative, missing_months


def plot_figure1(monthly, start, end, filename):
    """Plot cumulative log returns from zero, with calendar gaps visible."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    last_observed = []

    for ax, metric, panel_label in zip(
        axes, ["nearby", "spreading"], ["A", "B"]
    ):
        cumulative, missing_months = cumulative_log_returns(
            monthly, metric, start, end
        )
        ax.set_title(f"Panel {panel_label}: {metric.capitalize()} returns")
        ax.set_ylabel("Cumulative log return")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.7)
        ax.grid(alpha=0.2)

        if cumulative.dropna(how="all").empty:
            ax.text(0.5, 0.5, "No common valid returns",
                    transform=ax.transAxes, ha="center")
            continue

        last_observed.append(cumulative.dropna(how="all").index.max())
        cumulative.index = cumulative.index.to_timestamp(how="end")
        initial_date = (pd.Period(start, freq="M") - 1).to_timestamp(how="end")
        initial = pd.DataFrame(0.0, index=[initial_date], columns=SIGNALS)
        cumulative = pd.concat([initial, cumulative])

        for signal in SIGNALS:
            ax.plot(
                cumulative.index, cumulative[signal],
                label=("Basis (reversed)" if signal == "basis"
                       else SIGNAL_LABELS[signal]),
            )
        ax.legend(loc="best")

        if len(missing_months):
            print(f"Missing {metric} common months: "
                  f"{missing_months.astype(str).tolist()}")
            ax.text(
                0.02, 0.02,
                f"{len(missing_months)} missing common month(s); gaps shown.\n"
                "Cumulative sums use observed months only.",
                transform=ax.transAxes, va="bottom", fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )

    end_year = (pd.Period(end, freq="M").year if end is not None else
                max(last_observed).year if last_observed else pd.Period(start, freq="M").year)
    start_year = pd.Period(start, freq="M").year
    fig.suptitle(f"Cumulative returns on commodity strategies, {start_year}–{end_year}")
    axes[-1].set_xlabel("Date")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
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

    returns = pd.read_parquet(
        DATA_DIR / "returns.parquet"
    )

    panel = pd.read_parquet(
        DATA_DIR / "panel.parquet"
    )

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

    paper_table = format_table1_paper(stats)

    paper_table.to_html(
        OUTPUT_DIR / "table1_paper.html"
    )

    paper_table.to_latex(
        OUTPUT_DIR / "table1.tex",
        multicolumn=True,
        multirow=True,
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
