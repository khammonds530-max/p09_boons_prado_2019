"""Validate Datastream against Databento where both cover the CME commodities.

The course's validation for this project is to reconcile the two sources where
they overlap (June 2010 onward) before trusting either. Both report the
exchange's settlement prices, so they should agree almost exactly; where they
do not, one of them has a data problem. Two checks, per commodity:

1. **Prices.** Month-end settlements of the same contract (delivery month) on
   the same date, from each source's clean file, in Datastream's units: the
   sources quote rough rice in cents and dollars respectively, so Databento is
   multiplied by the power of ten ``unit_factor`` finds (reported per
   commodity). The tolerance below then applies to every commodity alike; a
   wrong factor would fail it.
2. **First-nearby returns.** Each source's clean file is run through the same
   panel and return code (``build_futures_dataset.panel_and_returns``) and the
   first-nearby monthly returns are compared month by month, together with
   whether both sources selected the same contract.

Tolerances were fixed before the comparison was first run (2026-12-05) and are
the module constants below; ``test_databento.py`` asserts them on the outputs.

Outputs in ``OUTPUT_DIR/validation``: ``databento_validation.csv`` (one row per
commodity), ``databento_exceptions.csv`` (every comparison outside tolerance),
``databento_validation.png`` and a generated ``results.md``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from build_futures_dataset import panel_and_returns
from combine_futures_sources import unit_factor
from datastream_config import (
    DATABENTO_CLEAN_DIR,
    DATASTREAM_CLEAN_DIR,
    clean_path,
    complete_month,
    load_series_map,
)
from pull_databento_futures import FIRST_MONTH, databento_roots
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "validation"

# Tolerances, fixed in advance.
PRICE_TOLERANCE = 5e-4         # relative difference in a month-end settlement
PRICE_SHARE_REQUIRED = 0.99    # share of matched contract-month-ends within it
RETURN_TOLERANCE = 0.001       # absolute difference in a monthly return (0.10 pp)
RETURN_SHARE_REQUIRED = 0.95   # share of matched first-nearby months within it
MIN_CORRELATION = 0.99         # correlation of first-nearby returns
SAME_CONTRACT_REQUIRED = 0.95  # share of months in which both pick the same contract
MIN_MONTHS = 60                # matched first-nearby months per commodity


def overlap_window(datastream, databento):
    """First and last month both sources cover: June 2010 to Datastream's end."""
    first = max(pd.Period(FIRST_MONTH, "M"), pd.to_datetime(databento.date_).min().to_period("M"))
    last = min(complete_month(pd.to_datetime(datastream.date_).max()),
               pd.to_datetime(databento.date_).max().to_period("M"))
    return first, last


def in_months(frame, first, last, column="date_"):
    """Rows whose month lies in [first, last]."""
    month = pd.to_datetime(frame[column]).dt.to_period("M")
    return frame.loc[(month >= first) & (month <= last)]


def price_comparison(datastream, databento, factor=1.0):
    """Matched month-end settlements: same delivery month and same date.

    Databento prices are multiplied by ``factor`` to put them in Datastream's units.
    """
    keys = ["delivery_month", "date_"]
    left = datastream[keys + ["settlement"]].assign(date_=lambda d: pd.to_datetime(d.date_))
    right = databento[keys + ["settlement"]].assign(date_=lambda d: pd.to_datetime(d.date_),
                                                     settlement=lambda d: d.settlement * factor)
    matched = left.merge(right, on=keys, suffixes=("_datastream", "_databento"))
    positive = matched.settlement_datastream > 0
    matched["relative_difference"] = (
        matched.settlement_databento / matched.settlement_datastream - 1
    ).where(positive)
    return matched


def return_comparison(datastream, databento, commodity, ticker):
    """First-nearby monthly returns of each source, side by side."""
    def first_nearby(raw):
        _, returns = panel_and_returns(raw, commodity, ticker)
        r = returns.loc[returns.nearby_rank.eq(1), ["month", "contract_month", "monthly_return"]]
        return r.assign(month=r.month.astype(str), contract_month=r.contract_month.astype(str))

    ds, db = first_nearby(datastream), first_nearby(databento)
    both = ds.merge(db, on="month", suffixes=("_datastream", "_databento"))
    both["same_contract"] = both.contract_month_datastream.eq(both.contract_month_databento)
    both["difference"] = both.monthly_return_databento - both.monthly_return_datastream
    return both


def summarize_commodity(prices, returns, commodity, factor=1.0):
    """One validation row: counts, agreement shares and pass/fail per check."""
    p = prices.dropna(subset=["relative_difference"])
    r = returns.loc[returns.same_contract].dropna(subset=["difference"])
    within_price = (p.relative_difference.abs() <= PRICE_TOLERANCE).mean() if len(p) else np.nan
    within_return = (r.difference.abs() <= RETURN_TOLERANCE).mean() if len(r) else np.nan
    corr = (r.monthly_return_datastream.corr(r.monthly_return_databento)
            if len(r) > 2 else np.nan)
    same = returns.same_contract.mean() if len(returns) else np.nan
    row = {
        "commodity": commodity,
        "databento_unit_factor": factor,
        "first_month": returns.month.min() if len(returns) else None,
        "last_month": returns.month.max() if len(returns) else None,
        "matched_prices": len(p),
        "share_prices_within": within_price,
        "median_abs_price_difference_pct": 100 * p.relative_difference.abs().median() if len(p) else np.nan,
        "matched_months": len(returns),
        "share_same_contract": same,
        "share_returns_within": within_return,
        "mean_abs_return_difference_pp": 100 * r.difference.abs().mean() if len(r) else np.nan,
        "return_correlation": corr,
    }
    row["passes"] = bool(
        row["matched_months"] >= MIN_MONTHS
        and within_price >= PRICE_SHARE_REQUIRED
        and within_return >= RETURN_SHARE_REQUIRED
        and corr >= MIN_CORRELATION
        and same >= SAME_CONTRACT_REQUIRED
    )
    return row


def exceptions(prices, returns, commodity):
    """Every comparison outside tolerance, for the audit trail."""
    bad_prices = prices.loc[prices.relative_difference.abs() > PRICE_TOLERANCE].assign(
        check="price", commodity=commodity)
    bad_returns = returns.loc[~returns.same_contract
                              | (returns.difference.abs() > RETURN_TOLERANCE)].assign(
        check="first_nearby_return", commodity=commodity)
    return pd.concat([bad_prices, bad_returns], ignore_index=True)


def plot_validation(all_returns, table, path):
    """Scatter of first-nearby returns from the two sources, plus a 45-degree line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    same = all_returns.loc[all_returns.same_contract].dropna(subset=["difference"])
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(100 * same.monthly_return_datastream, 100 * same.monthly_return_databento,
               s=8, alpha=0.5, color="#2a78d6", linewidths=0)
    lim = 100 * np.nanmax(np.abs(same[["monthly_return_datastream",
                                       "monthly_return_databento"]].to_numpy()))
    ax.plot([-lim, lim], [-lim, lim], color="#898781", linewidth=1)
    ax.set_xlabel("Datastream first-nearby return (%)")
    ax.set_ylabel("Databento first-nearby return (%)")
    passed = int(table.passes.sum())
    ax.set_title(f"First-nearby returns, {len(same):,} commodity-months\n"
                 f"{passed} of {len(table)} commodities within every tolerance",
                 loc="left", fontsize=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(color="#e1e0d9", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_text(table):
    """Generated findings for the README and report."""
    failed = table.loc[~table.passes, "commodity"].tolist()
    scaled = table.loc[table.databento_unit_factor.ne(1.0)]
    units = ("; ".join(f"{r.commodity} x{r.databento_unit_factor:g}" for r in scaled.itertuples())
             or "none")
    return "\n".join([
        "# Data validation: Datastream vs Databento",
        "",
        (f"Overlap {table.first_month.min()} to {table.last_month.max()}, "
        f"{len(table)} CME commodities, {int(table.matched_months.sum()):,} matched "
        f"first-nearby months and {int(table.matched_prices.sum()):,} matched settlements."),
        "",
        f"- Quoting units differ (Databento converted to Datastream's units): {units}.",
        (f"- Settlements within {100 * PRICE_TOLERANCE:.2f}%: "
        f"{table.share_prices_within.min():.1%} (worst commodity) to "
        f"{table.share_prices_within.max():.1%}."),
        (f"- First-nearby returns within {100 * RETURN_TOLERANCE:.2f} pp: worst commodity "
        f"{table.share_returns_within.min():.1%}; lowest correlation "
        f"{table.return_correlation.min():.4f}; same contract in at least "
        f"{table.share_same_contract.min():.1%} of months."),
        f"- {int(table.passes.sum())} of {len(table)} commodities pass every tolerance"
        + (f"; outside tolerance: {', '.join(failed)}." if failed else "."),
        "",
    ])


def main():
    """Compare the sources for every CME commodity and write the outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    roots = databento_roots(load_series_map()).drop_duplicates("ticker")
    rows, bad, all_returns = [], [], []
    for item in roots.itertuples(index=False):
        datastream = pd.read_parquet(clean_path(item.ticker, DATASTREAM_CLEAN_DIR))
        databento = pd.read_parquet(clean_path(item.ticker, DATABENTO_CLEAN_DIR))
        first, last = overlap_window(datastream, databento)
        # Both sources restricted to the overlap; a return labelled t needs the
        # price at t+1, so the last comparable return month is last - 1.
        ds = in_months(datastream, first, last)
        db = in_months(databento, first, last)
        factor = unit_factor(ds, db)
        prices = price_comparison(ds, db, factor)
        returns = return_comparison(ds, db, item.commodity, item.ticker)
        returns = returns.loc[returns.month.between(str(first), str(last - 1))]
        rows.append(summarize_commodity(prices, returns, item.commodity, factor))
        bad.append(exceptions(prices, returns, item.commodity))
        all_returns.append(returns.assign(commodity=item.commodity))
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "databento_validation.csv", index=False)
    pd.concat(bad, ignore_index=True).to_csv(OUTPUT_DIR / "databento_exceptions.csv", index=False)
    plot_validation(pd.concat(all_returns, ignore_index=True), table,
                    OUTPUT_DIR / "databento_validation.png")
    (OUTPUT_DIR / "results.md").write_text(summary_text(table))
    print(table.round(4).to_string(index=False))
    print((OUTPUT_DIR / "results.md").read_text())


if __name__ == "__main__":
    main()
