"""Extension: a basis-momentum monitor with trading costs and robustness checks.

The paper shows that basis-momentum sorts earned large gross returns through
February 2014. This module answers three questions a user of the signal would
ask next, using the exact Table 1 sorts from ``table1_figure1``:

* **Monitor.** Which commodities does the signal hold this month, and is the
  strategy still working after the paper's sample and after publication?
* **Trading costs.** How much does the strategy trade, counting contract rolls
  as trades, what is left after costs, and at what cost does it stop paying?
* **Robustness.** Does the result depend on one commodity, one sector, or the
  thinnest markets?

Every function here is pure: it takes data frames and returns data frames.
``run_extension.py`` reads the shared futures files and writes the outputs.
"""

import numpy as np
import pandas as pd

from analysis_config import PAPER_WINDOW as PAPER_SAMPLE

# Sample windows come from analysis_config, shared with Table 1 and the update.
from analysis_config import (  # noqa: F401 (re-exported to run_extension and the dashboard)
    POST_PUBLICATION_START,
    POST_SAMPLE_START,
    PUBLISHED,
)
from portfolio_sorts import summarize
from table1_figure1 import portfolios_from_combined

ROLLING_MONTHS = 60
COST_GRID_BPS = [0, 2, 5, 10, 20, 50]
N_THIN_MARKETS = 5

# Sector of each commodity in the 21-commodity sample. The seven sector names
# are the paper's (Table 10 sector portfolios); the paper does not list members,
# so the assignment, in particular cotton and lumber as industrial materials,
# is ours.
SECTORS = {
    "Energy": ["Crude Oil", "Heating Oil", "Gasoline"],
    "Grains": ["Corn", "Wheat", "Oats", "Rough Rice"],
    "Oilseeds": ["Soybeans", "Soybean Meal", "Soybean Oil"],
    "Meats": ["Feeder Cattle", "Live Cattle", "Lean Hogs"],
    "Metals": ["Gold", "Silver", "Copper"],
    "Softs": ["Coffee", "Cocoa", "Orange Juice"],
    "Industrial materials": ["Cotton", "Lumber"],
}

LEGS = {"High4": 1.0, "Low4": -1.0}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def portfolios(combined, exclude=(), start=None, end=None):
    """Table 1 sorts on ``combined`` without the ``exclude`` commodities.

    ``start``/``end`` restrict formation months, so a user-chosen window never
    uses signals from outside it. Returns Table 1's (monthly, memberships).
    """
    frame = combined.loc[~combined.commodity.isin(list(exclude))]
    month = pd.PeriodIndex(frame.month, freq="M")
    keep = np.ones(len(frame), dtype=bool)
    if start is not None:
        keep &= month >= pd.Period(start, freq="M")
    if end is not None:
        keep &= month <= pd.Period(end, freq="M")
    return portfolios_from_combined(frame.loc[keep])


def long_short(monthly, signal="bm12"):
    """High4-minus-Low4 returns of one signal, one row per holding month."""
    rows = monthly.loc[monthly.signal.eq(signal) & monthly.portfolio.eq("High4-Low4")]
    return rows.pivot(index="holding_month", columns="metric", values="value").sort_index()


def window(frame, start=None, end=None, column="holding_month"):
    """Rows whose ``column`` month lies in [start, end] (blank = open)."""
    month = pd.PeriodIndex(frame[column], freq="M")
    keep = np.ones(len(frame), dtype=bool)
    if start is not None:
        keep &= month >= pd.Period(start, freq="M")
    if end is not None:
        keep &= month <= pd.Period(end, freq="M")
    return frame.loc[keep]


def stats_by_period(monthly, periods, keys=("signal", "metric", "portfolio")):
    """the Table 4/5 annualized statistics for each named (start, end) window."""
    tables = []
    for name, (start, end) in periods.items():
        sample = window(monthly, start, end)
        if sample.value.notna().sum() < 2:
            continue
        table = summarize(sample, list(keys))
        table.insert(0, "period", name)
        table["window"] = f"{start} to {end or sample.holding_month.max()}"
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------


def current_positions(memberships):
    """Portfolios formed in the latest month: the positions to hold next month."""
    latest = memberships.month.max()
    current = memberships.loc[memberships.month.eq(latest)].copy()
    current["rank"] = (
        current.groupby("signal").signal_value.rank(ascending=False, method="first")
        .astype(int)
    )
    order = {"High4": 0, "Mid": 1, "Low4": 2}
    current["portfolio_order"] = current.portfolio.map(order)
    current = current.sort_values(["signal", "portfolio_order", "rank"])
    return current.drop(columns="portfolio_order").reset_index(drop=True)


def tracking_periods(last_holding_month):
    """Windows that show whether the strategy kept working out of sample."""
    last = pd.Period(last_holding_month, freq="M")
    return {
        "Paper sample": PAPER_SAMPLE,
        "Since paper sample": (POST_SAMPLE_START, str(last)),
        "Since publication": (POST_PUBLICATION_START, str(last)),
        "Last 36 months": (str(last - 35), str(last)),
        "Last 12 months": (str(last - 11), str(last)),
    }


def rolling_stats(series, months=ROLLING_MONTHS):
    """Rolling annualized mean (%) and iid t statistic on a full calendar.

    Missing months stay missing (no bridging), and a window needs at least
    90% of its months to report a value.
    """
    index = pd.period_range(series.index.min(), series.index.max(), freq="M")
    x = series.copy()
    x.index = pd.PeriodIndex(x.index, freq="M")
    x = x.reindex(index)
    need = int(np.ceil(0.9 * months))
    roll = x.rolling(months, min_periods=need)
    mean, std, n = roll.mean(), roll.std(), roll.count()
    out = pd.DataFrame({
        "avg_ret": 1200 * mean,
        "t_stat": mean / (std / np.sqrt(n)),
        "n_months": n,
    })
    out.index = out.index.astype(str)
    out.index.name = "holding_month"
    return out


def cumulative_log_return(series):
    """Cumulative log return; missing months add nothing but stay visible."""
    return np.log1p(series).fillna(0).cumsum().where(series.notna())


def drawdown_episode(series, after=None):
    """Worst peak-to-trough fall of a monthly return series.

    Wealth compounds the monthly returns (missing months add nothing). If
    ``after`` is given, the trough must fall on or after that holding month.
    Returns peak, trough and recovery months (recovery is None if wealth has
    not regained its peak), the depth as a fraction, and durations in months.
    """
    wealth = np.log1p(series.fillna(0)).cumsum()
    drawdown = wealth - wealth.cummax()
    candidates = drawdown if after is None else drawdown[drawdown.index >= after]
    trough = candidates.idxmin()
    peak = wealth[:trough].idxmax()
    later = wealth[(wealth.index > trough) & (wealth >= wealth[peak])]
    recovery = later.index.min() if len(later) else None
    peak_m, trough_m = pd.Period(peak, freq="M"), pd.Period(trough, freq="M")
    return {
        "peak": peak,
        "trough": trough,
        "recovery": recovery,
        "depth": float(np.expm1(candidates.min())),
        "months_down": (trough_m - peak_m).n,
        "months_to_recover": (pd.Period(recovery, freq="M") - trough_m).n if recovery else None,
    }


def episode_contributions(combined, memberships, start, end, signal="bm12", metric="nearby"):
    """Each commodity's contribution to High4-Low4 over holding months (start, end].

    A commodity held in High4 adds +1/n of its return each month and one held
    in Low4 adds -1/n. Contributions are summed over the months, so the legs
    add up to the summed (not compounded) long-short return.
    """
    held = memberships.loc[
        memberships.signal.eq(signal) & memberships.portfolio.isin(list(LEGS))
    ].copy()
    held["holding_month"] = (pd.PeriodIndex(held.month, freq="M") + 1).astype(str)
    held = held.loc[(held.holding_month > start) & (held.holding_month <= end)]
    outcomes = combined[["commodity", "month", metric]].assign(month=combined.month.astype(str))
    held = held.merge(outcomes, on=["commodity", "month"], how="left", validate="many_to_one")
    size = held.groupby(["month", "portfolio"]).commodity.transform("size")
    held["contribution"] = held.portfolio.map(LEGS) / size * held[metric]
    table = (
        held.groupby(["portfolio", "commodity"])
        .agg(months_held=("contribution", "size"), contribution=("contribution", "sum"))
        .reset_index()
        .sort_values("contribution")
    )
    return table.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Trading costs
# ---------------------------------------------------------------------------


def nearby_contracts(panel):
    """First- and second-nearby contract codes for each commodity-month."""
    frame = panel.loc[panel.nearby_rank.isin([1, 2]), ["commodity", "month", "nearby_rank", "futcode"]]
    wide = frame.pivot(index=["commodity", "month"], columns="nearby_rank", values="futcode")
    wide.columns = [f"futcode_{rank}" for rank in wide.columns]
    wide = wide.reset_index()
    wide["month"] = wide.month.astype(str)
    return wide


def contract_weights(memberships, contracts, signal="bm12", metric="nearby"):
    """Signed weight on each futures contract held after each formation month.

    Nearby strategy: +1/n on the first-nearby contract of each High4 commodity
    and -1/n for Low4. Spreading strategy: each commodity is long its first and
    short its second nearby (reversed for Low4), each leg 1/n. Keying weights by
    contract code means a roll is a trade, like any portfolio change.
    """
    legs = memberships.loc[
        memberships.signal.eq(signal) & memberships.portfolio.isin(list(LEGS))
    ].merge(contracts, on=["commodity", "month"], how="left", validate="many_to_one")
    size = legs.groupby(["month", "portfolio"]).commodity.transform("size")
    sign = legs.portfolio.map(LEGS) / size
    parts = [legs.assign(futcode=legs.futcode_1, weight=sign)]
    if metric == "spreading":
        parts.append(legs.assign(futcode=legs.futcode_2, weight=-sign))
    elif metric != "nearby":
        raise ValueError(f"Unknown metric: {metric}")
    weights = pd.concat(parts, ignore_index=True)
    if weights.futcode.isna().any():
        raise ValueError("A held commodity has no contract code in the panel")
    return weights[["month", "commodity", "portfolio", "futcode", "weight"]]


def turnover(weights):
    """Traded notional per formation month, split into rebalancing and rolls.

    Turnover in month t is sum |w_t - w_{t-1}| over contracts: the trades made
    at the end of month t to hold month t+1's positions. Weight drift within the
    month is ignored. After a month with no portfolio, positions are rebuilt
    from cash. A commodity held on the same side in both months only trades
    because its contract rolled; everything else is rebalancing.
    """
    months = pd.PeriodIndex(sorted(weights.month.unique()), freq="M")
    by_month = {str(m): g for m, g in weights.groupby("month")}
    rows, previous, previous_month, previous_sides = [], None, None, {}
    for month in months:
        now = by_month[str(month)]
        current = now.set_index(["commodity", "futcode"]).weight
        if previous is None or (month - previous_month).n != 1:
            before = pd.Series(0.0, index=current.index[:0])
            sides_before = {}
        else:
            before = previous
            sides_before = previous_sides
        both = current.index.union(before.index)
        change = (current.reindex(both, fill_value=0.0) - before.reindex(both, fill_value=0.0)).abs()
        sides_now = now.drop_duplicates("commodity").set_index("commodity").portfolio.to_dict()
        stayed = {c for c, side in sides_now.items() if sides_before.get(c) == side}
        by_commodity = change.groupby(level="commodity").sum()
        roll = by_commodity[by_commodity.index.isin(stayed)].sum()
        rows.append({
            "month": str(month),
            "holding_month": str(month + 1),
            "turnover": by_commodity.sum(),
            "roll_turnover": roll,
            "rebalance_turnover": by_commodity.sum() - roll,
        })
        previous, previous_month, previous_sides = current, month, sides_now
    return pd.DataFrame(rows)


def net_of_costs(gross, trades, cost_bps):
    """Monthly net returns: gross minus cost_bps per unit of notional traded.

    ``gross`` is indexed by holding month; ``trades`` has holding_month and
    turnover. Costs are charged in the month the new positions are held.
    """
    charge = trades.set_index("holding_month").turnover.reindex(gross.index)
    return gross - cost_bps / 1e4 * charge


def break_even_bps(gross, trades):
    """Cost per unit traded (bps) at which the average net return is zero."""
    charge = trades.set_index("holding_month").turnover.reindex(gross.index)
    valid = gross.notna() & charge.notna()
    mean_turnover = charge[valid].mean()
    return 1e4 * gross[valid].mean() / mean_turnover if mean_turnover else np.nan


def cost_grid(gross, trades, periods, grid=COST_GRID_BPS):
    """Net statistics for each cost level and period, plus the break-even cost."""
    rows = []
    for name, (start, end) in periods.items():
        g = window(gross.rename("value").reset_index(), start, end).set_index("holding_month").value
        if g.notna().sum() < 2:
            continue
        t = window(trades, start, end)
        for bps in grid:
            net = net_of_costs(g, t, bps).rename("value").reset_index()
            net["month"] = net.holding_month
            stats = summarize(net.assign(key="x"), ["key"]).iloc[0]
            rows.append({
                "period": name,
                "cost_bps": bps,
                "avg_ret": stats.avg_ret,
                "t_stat": stats.t_stat,
                "sharpe": stats.sharpe,
                "n_months": stats.n_months,
                "break_even_bps": break_even_bps(g, t),
                "avg_monthly_turnover": t.turnover.mean(),
                "avg_monthly_roll_turnover": t.roll_turnover.mean(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def median_total_open_interest(clean_frames, start=PAPER_SAMPLE[0], end=PAPER_SAMPLE[1]):
    """Median month-end open interest summed over all listed contracts.

    The panel's own contract is a poor liquidity measure: the paper's rule often
    selects an off-cycle month (silver's median is 44 contracts), so all listed
    contracts are summed. Contract sizes differ across commodities, so this
    ranks markets only roughly.
    """
    medians = {}
    for commodity, frame in clean_frames.items():
        frame = frame.assign(date_=pd.to_datetime(frame.date_))
        month = frame.date_.dt.to_period("M")
        month_end = frame.groupby(month).date_.transform("max")
        at_end = frame.loc[frame.date_.eq(month_end)]
        total = at_end.groupby(at_end.date_.dt.to_period("M")).openinterest.sum()
        total = total[(total.index >= pd.Period(start, "M")) & (total.index <= pd.Period(end, "M"))]
        medians[commodity] = total.median()
    return pd.Series(medians, name="median_total_open_interest").sort_values()


def exclusion_sets(commodities, thin_markets):
    """Named commodity sets to drop: none, each commodity, each sector, thin markets."""
    sets = {"Baseline (all commodities)": ("baseline", [])}
    for commodity in sorted(commodities):
        sets[f"Without {commodity}"] = ("leave_one_out", [commodity])
    for sector, members in SECTORS.items():
        sets[f"Without {sector}"] = ("sector", members)
    sets[f"Without {len(thin_markets)} thinnest markets"] = ("thin_markets", list(thin_markets))
    return sets


def robustness_table(combined, sets, periods, signal="bm12"):
    """BM High4-Low4 statistics after dropping each commodity set."""
    rows = []
    for label, (kind, dropped) in sets.items():
        monthly, _ = portfolios(combined, exclude=dropped)
        selected = monthly.loc[monthly.signal.eq(signal) & monthly.portfolio.eq("High4-Low4")]
        table = stats_by_period(selected, periods, keys=("metric",))
        table.insert(0, "excluded", ", ".join(dropped))
        table.insert(0, "kind", kind)
        table.insert(0, "label", label)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)
