
"""GSCI-style five-day roll using the paper's contract selections."""

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from pandas.tseries.holiday import USFederalHolidayCalendar

from build_futures_dataset import load, to_parquet
from clean_datastream_futures import fix_scale_errors
from data_config import PANEL_FILE, RETURNS_FILE
from pull_gsci_daily import GSCI_DIR, RAW_DIR, required_series


GSCI_RETURNS_FILE = GSCI_DIR / "gsci_monthly_returns.parquet"

FIRST_MONTH = pd.Period("2008-12", freq="M")
LAST_MONTH = pd.Period("2014-02", freq="M")

ROLL_START = 5
ROLL_END = 9

# Product-specific exchange calendars for historical coverage checks.
CALENDARS = {
    "C": "CMEGlobex_Grains",
    "W": "CMEGlobex_Grains",
    "O": "CMEGlobex_Grains",
    "RR": "CMEGlobex_Grains",
    "S": "CMEGlobex_Oilseeds",
    "SM": "CMEGlobex_Oilseeds",
    "BO": "CMEGlobex_Oilseeds",
    "CL": "CMEGlobex_CL",
    "HU": "CMEGlobex_RB",
    "HO": "CMEGlobex_HO",
    "FC": "CMEGlobex_Feeder_Cattle",
    "LC": "CMEGlobex_Live_Cattle",
    "LH": "CMEGlobex_Lean_Hog",
    "CT": "ICEUS",
    "LBS": "CME_Agriculture",
    "GC": "CMEGlobex_GC",
    "SI": "CMEGlobex_SI",
    "HG": "CMEGlobex_HG",
    "KC": "ICEUS",
    "CC": "ICEUS",
    "OJ": "ICEUS",
}

def validate_trading_dates(observed, ticker, start, end):
    """Identify unexplained gaps in observed settlement dates.

    Exchange sessions do not always have published settlements.
    Missing federal holidays are treated as possible settlement
    calendar exceptions. Other missing dates invalidate affected
    holding months rather than silently shifting roll weights.

    Observed dates outside the exchange calendar are retained
    and reported because historical calendar differences may exist.
    """
    observed = pd.DatetimeIndex(
        observed
    ).normalize().unique().sort_values()

    calendar = mcal.get_calendar(CALENDARS[ticker])

    expected = calendar.schedule(
        start_date=start,
        end_date=end,
    ).index.normalize()

    holidays = USFederalHolidayCalendar().holidays(
        start=start,
        end=end,
    )

    missing = expected.difference(observed)
    holiday_missing = missing.intersection(holidays)
    unexplained = missing.difference(holidays)
    unexpected = observed.difference(expected)

    print(
        f"{ticker} calendar validation: "
        f"{len(expected)} expected dates, "
        f"{len(observed)} observed dates, "
        f"{len(holiday_missing)} holiday exceptions, "
        f"{len(unexplained)} unexplained missing dates, "
        f"{len(unexpected)} unexpected dates"
    )

    if len(unexplained):
        print(
            "Unexplained missing dates:",
            unexplained.strftime("%Y-%m-%d").tolist(),
        )

    if len(unexpected):
        print(
            "Unexpected observed dates:",
            unexpected.strftime("%Y-%m-%d").tolist(),
        )

    return unexplained


def roll_weights(n_days):
    """Incoming contract weights established at each day's close."""
    days = np.arange(1, n_days + 1)

    return np.clip(
        (days - ROLL_START + 1)
        / (ROLL_END - ROLL_START + 1),
        0.0,
        1.0,
    )

def clean_daily_settlements(daily):
    """Apply existing Datastream price-cleaning rules to daily data.

    Preserve the original contract-date observations so that
    invalid prices cannot silently shift the rolling schedule.
    """
    daily = daily.copy()

    daily["settlement"] = daily["settlement"].where(
        np.isfinite(daily["settlement"])
        & daily["settlement"].gt(0)
    )

    invalid = daily["settlement"].isna().sum()

    cleaned, rescaled, off_curve = fix_scale_errors(daily)

    # Restore removed observations as missing settlements.
    daily["settlement"] = cleaned["settlement"].reindex(
        daily.index
    )

    print(
        f"Daily settlement cleaning: "
        f"{invalid} invalid prices, "
        f"{rescaled} rescaled prices, "
        f"{off_curve} off-curve prices removed"
    )

    return daily

def contract_returns(prices):
    """Same-contract daily returns, without filling missing prices."""
    prices = prices.where(
        np.isfinite(prices) & prices.gt(0)
    )

    return prices.div(prices.shift(1)) - 1


def rolled_month_return(prices, outgoing, incoming):
    """Compound daily returns under the five-day rolling schedule.

    The first row is the previous month's closing settlement.
    All subsequent rows are trading days in the holding month.
    """
    if len(prices) - 1 < ROLL_END:
        return np.nan

    if outgoing not in prices.columns:
        return np.nan

    if incoming not in prices.columns:
        return np.nan

    daily = contract_returns(prices).iloc[1:]

    # No roll is needed when the selected contract is unchanged.
    if outgoing == incoming:
        returns = daily[outgoing]

        if not np.isfinite(returns).all():
            return np.nan

        return float((1 + returns).prod() - 1)

    # Today's return uses weights from yesterday's close.
    close_weights = roll_weights(len(daily))

    incoming_weights = np.concatenate(
        [[0.0], close_weights[:-1]]
    )

    outgoing_weights = 1.0 - incoming_weights

    old_returns = daily[outgoing].to_numpy()
    new_returns = daily[incoming].to_numpy()

    # Missing prices matter only when the contract is held.
    old_required = outgoing_weights > 0
    new_required = incoming_weights > 0

    if not np.isfinite(old_returns[old_required]).all():
        return np.nan

    if not np.isfinite(new_returns[new_required]).all():
        return np.nan

    returns = (
        outgoing_weights
        * np.where(old_required, old_returns, 0.0)
        + incoming_weights
        * np.where(new_required, new_returns, 0.0)
    )

    return float(np.prod(1 + returns) - 1)


def build_commodity_returns(daily, panel, baseline, missing_dates):
    """Build alternative monthly returns for one commodity."""
    daily = daily.copy()
    daily["date_"] = pd.to_datetime(daily["date_"])
    daily["lasttrddate"] = pd.to_datetime(
        daily["lasttrddate"]
    )

    # Exclude observations recorded after contract expiration.
    daily = daily.loc[
        daily["lasttrddate"].isna()
        | daily["date_"].le(daily["lasttrddate"])
    ]

    daily = clean_daily_settlements(
        daily.reset_index(drop=True)
    )

    prices = daily.pivot(
        index="date_",
        columns="futcode",
        values="settlement",
    ).sort_index()

    # Validate daily settlements against the canonical monthly panel.
    endpoints = panel[
        ["futcode", "date_", "settlement"]
    ].merge(
        daily[["futcode", "date_", "settlement"]],
        on=["futcode", "date_"],
        how="left",
        suffixes=("_monthly", "_daily"),
        validate="many_to_one",
    )

    matches = np.isclose(
        endpoints["settlement_monthly"],
        endpoints["settlement_daily"],
        rtol=1e-8,
        atol=1e-8,
    )

    if not matches.all():
        raise ValueError(
            f"Daily/monthly settlement validation failed: "
            f"{(~matches).sum()} mismatches"
        )

    selections = panel.set_index(
        ["month", "nearby_rank"]
    )

    results = baseline.copy()
    results["paper_return"] = results["monthly_return"]
    results["monthly_return"] = np.nan
    results["contract_changed"] = False

    for idx, row in results.iterrows():
        month = row["month"]
        rank = row["nearby_rank"]

        previous_key = (month - 1, rank)
        current_key = (month, rank)

        if previous_key not in selections.index:
            continue

        if current_key not in selections.index:
            continue

        previous = selections.loc[previous_key]
        current = selections.loc[current_key]

        outgoing = previous["futcode"]
        incoming = current["futcode"]

        results.at[idx, "contract_changed"] = (
            outgoing != incoming
        )

        # Use the formation-month close and all subsequent
        # trading days through the holding-month close.
        start = pd.Timestamp(current["date_"])

        holding = month + 1

        end_rows = panel.loc[
            panel["month"].eq(holding), "date_"
        ]

        if end_rows.empty:
            continue

        end = pd.Timestamp(end_rows.max())

        # Reject holding months with unexplained missing
        # settlement dates instead of shifting the roll schedule.
        missing_in_month = missing_dates.to_period("M") == holding

        if missing_in_month.any():
            continue

        window = prices.loc[start:end]

        if window.empty:
            continue

        if window.index[0] != start:
            continue

        if window.index[-1] != end:
            continue

        results.at[idx, "monthly_return"] = (
            rolled_month_return(
                window, outgoing, incoming
            )
        )

    return results


def main():
    """Build GSCI-style monthly returns for all commodities."""
    panel = load(PANEL_FILE)
    baseline = load(RETURNS_FILE)

    panel = panel.loc[
        panel["month"].between(FIRST_MONTH, LAST_MONTH)
    ].copy()

    baseline = baseline.loc[
        baseline["month"].between(
            FIRST_MONTH + 1,
            LAST_MONTH - 1,
        )
    ].copy()

    frames = []

    for row in required_series().itertuples(index=False):
        daily = pd.read_parquet(
            RAW_DIR / f"{row.series_id}.parquet"
        )

        daily["date_"] = pd.to_datetime(daily["date_"])
        daily["lasttrddate"] = pd.to_datetime(
            daily["lasttrddate"]
        )

        active = daily.loc[
            daily["lasttrddate"].isna()
            | daily["date_"].le(daily["lasttrddate"])
        ]

        missing_dates = validate_trading_dates(
            observed=active["date_"],
            ticker=row.ticker,
            start=FIRST_MONTH.start_time,
            end=LAST_MONTH.end_time.normalize(),
        )

        commodity_panel = panel.loc[
            panel["ticker"].eq(row.ticker)
        ].copy()

        commodity_baseline = baseline.loc[
            baseline["ticker"].eq(row.ticker)
        ].copy()

        result = build_commodity_returns(
            daily,
            commodity_panel,
            commodity_baseline,
            missing_dates,
        )

        frames.append(result)

        valid = result["monthly_return"].notna().sum()
        changed = result["contract_changed"].sum()

        print(
            f"{row.commodity}: "
            f"{valid}/{len(result)} valid returns, "
            f"{changed} contract changes",
            flush=True,
        )

    returns = pd.concat(frames, ignore_index=True)

    # Without a contract change, both return conventions must agree.
    unchanged = returns.loc[
        ~returns["contract_changed"]
        & returns["monthly_return"].notna()
        & returns["paper_return"].notna()
    ]

    if unchanged.empty:
        raise ValueError(
            "No unchanged-contract returns available for validation."
        )

    np.testing.assert_allclose(
        unchanged["monthly_return"],
        unchanged["paper_return"],
        rtol=0,
        atol=1e-10,
    )

    print(
        f"Validated {len(unchanged):,} unchanged-contract returns."
    )

    to_parquet(returns, GSCI_RETURNS_FILE)

    print(f"\nSaved {len(returns):,} rows")
    print(
        "Valid alternative returns:",
        returns["monthly_return"].notna().sum(),
    )
    print(f"Output: {GSCI_RETURNS_FILE}")


if __name__ == "__main__":
    main()
