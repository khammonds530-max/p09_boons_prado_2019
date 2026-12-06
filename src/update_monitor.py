
"""Update the soft commodities monitor using the latest WRDS data.

Reuses the replication's cleaning, contract selection, return and signal
calculations without modifying the fixed historical replication datasets.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
from filelock import FileLock, Timeout

from settings import config
from data_config import SERIES_FILE
from pull_datastream_futures import (
    build_query,
    tidy_types,
    connect,
)
from clean_datastream_futures import clean_commodity
from build_futures_dataset import (
    panel_and_returns,
    signals_from_returns,
    to_parquet,
)


MONITOR_DIR = Path(config("DATA_DIR")) / "monitor"

MONITOR_TICKERS = ["CT", "KC", "CC", "OJ"]

LOOKBACK_MONTHS = 24
RAW_CACHE_DIR = MONITOR_DIR / "raw"
OVERLAP_DAYS = 7
UPDATE_HOURS = (18,)
DAILY_LOOKBACK_DAYS = 90
DAILY_CACHE_DIR = MONITOR_DIR / "daily_raw"


def monitor_window():
    """Return a rolling data window independent of replication dates."""
    today = pd.Timestamp.now(tz="America/Chicago").date()

    current_month = pd.Period(today, freq="M")
    start = (current_month - LOOKBACK_MONTHS).start_time

    return start.strftime("%Y-%m-%d"), str(today), current_month

def merge_monitor_data(cached, incoming, start_date):
    """Merge cached and incoming monthly contract observations."""

    combined = pd.concat(
        [cached, incoming],
        ignore_index=True,
    )

    combined["date_"] = pd.to_datetime(combined["date_"])

    # Keep observations within the rolling historical window
    combined = combined[
        combined["date_"] >= pd.Timestamp(start_date)
    ].copy()

    # Preserve the replication's monthly sampling methodology
    combined["_month"] = combined["date_"].dt.to_period("M")

    # Keep the latest observation per contract per month.
    # Stable sorting gives incoming data priority on matching dates.
    combined = (
        combined
        .sort_values("date_", kind="stable")
        .drop_duplicates(
            subset=["futcode", "_month"],
            keep="last",
        )
        .drop(columns="_month")
    )

    return tidy_types(combined)

def merge_daily_data(cached, incoming, start_date):
    """Merge daily settlements while retaining contract-date history."""

    combined = pd.concat(
        [cached, incoming],
        ignore_index=True,
    )

    combined["date_"] = pd.to_datetime(combined["date_"])

    # Retain only observations within the rolling daily window.
    combined = combined[
        combined["date_"] >= pd.Timestamp(start_date)
    ].copy()

    # Preserve each daily observation and prioritize incoming revisions.
    combined = (
        combined
        .sort_values("date_", kind="stable")
        .drop_duplicates(
            subset=["futcode", "date_"],
            keep="last",
        )
    )

    return tidy_types(combined)

def pull_daily_data(db, row, end_date):
    """Incrementally retrieve daily settlements for one commodity."""

    start_date = (
        pd.Timestamp(end_date)
        - pd.Timedelta(days=DAILY_LOOKBACK_DAYS - 1)
    ).strftime("%Y-%m-%d")

    DAILY_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    ticker = row.series_id
    cache_path = DAILY_CACHE_DIR / f"{ticker}.parquet"

    cached = None

    if cache_path.exists():
        cached = tidy_types(pd.read_parquet(cache_path))

    if cached is not None and not cached.empty:

        latest_date = cached["date_"].max()

        query_start = max(
            pd.Timestamp(start_date),
            latest_date - pd.Timedelta(days=OVERLAP_DAYS),
        ).strftime("%Y-%m-%d")

        print(
            f"Incremental daily update: {row.commodity} "
            f"({query_start} to {end_date})",
            flush=True,
        )

    else:

        query_start = start_date

        print(
            f"Initial daily download: {row.commodity} "
            f"({query_start} to {end_date})",
            flush=True,
        )

    sql, params = build_query(
        row.contrname,
        row.exchtickersymb,
        query_start,
        end_date,
        frequency="daily",
    )

    frame = db.raw_sql(sql, params=params)

    if cached is None or cached.empty:

        if frame.empty:
            raise RuntimeError(
                f"No daily WRDS data for {ticker}"
            )

        combined = tidy_types(frame)

    else:

        combined = merge_daily_data(
            cached,
            tidy_types(frame) if not frame.empty
            else cached.iloc[:0],
            start_date,
        )

    temporary = cache_path.with_suffix(".tmp.parquet")

    to_parquet(combined, temporary)
    temporary.replace(cache_path)

    print(
        f"  Daily retrieved: {len(frame):,} rows | "
        f"Daily cached: {len(combined):,} rows",
        flush=True,
    )

    return combined

def pull_monitor_data(start_date, end_date):
    """Incrementally retrieve and cache recent contract settlements."""

    series = pd.read_csv(SERIES_FILE, keep_default_na=False)

    selected = series[
        series["series_id"].isin(MONITOR_TICKERS)
    ].copy()

    if set(selected.series_id) != set(MONITOR_TICKERS):
        raise ValueError("Missing monitor series mappings")

    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    raws = {}
    daily_raws = {}

    db = connect(wrds_username=config("WRDS_USERNAME"))

    try:
        for row in selected.itertuples(index=False):

            ticker = row.series_id
            cache_path = RAW_CACHE_DIR / f"{ticker}.parquet"

            cached = None

            if cache_path.exists():
                cached = tidy_types(pd.read_parquet(cache_path))

            if cached is not None and not cached.empty:

                latest_date = cached["date_"].max()

                query_start = max(
                    pd.Timestamp(start_date),
                    latest_date - pd.Timedelta(days=OVERLAP_DAYS),
                ).strftime("%Y-%m-%d")

                print(
                    f"Incremental update: {row.commodity} "
                    f"({query_start} to {end_date})",
                    flush=True,
                )

            else:

                query_start = start_date

                print(
                    f"Initial download: {row.commodity} "
                    f"({query_start} to {end_date})",
                    flush=True,
                )

            sql, params = build_query(
                row.contrname,
                row.exchtickersymb,
                query_start,
                end_date,
            )

            frame = db.raw_sql(sql, params=params)

            if cached is None or cached.empty:

                if frame.empty:
                    raise RuntimeError(
                        f"No WRDS data for {ticker}"
                    )

                combined = tidy_types(frame)

            else:

                combined = merge_monitor_data(
                    cached,
                    tidy_types(frame) if not frame.empty
                    else cached.iloc[:0],
                    start_date,
                )

            # Save the updated raw cache atomically
            temporary = cache_path.with_suffix(".tmp.parquet")

            to_parquet(combined, temporary)
            temporary.replace(cache_path)

            raws[ticker] = combined

            print(
                f"  Retrieved: {len(frame):,} rows | "
                f"Cached: {len(combined):,} rows",
                flush=True,
            )
            daily_raws[ticker] = pull_daily_data(
                db,
                row,
                end_date,
            )

    finally:
        db.close()

    return raws, daily_raws, selected

def completed_month_data(clean, current_month):
    """Exclude months that have not passed the publication safeguard."""

    observation_months = clean["date_"].dt.to_period("M")

    latest_observed_month = observation_months.max()

    cutoff = min(current_month, latest_observed_month)

    return clean[
        observation_months < cutoff
    ].copy()

def build_monitor_dataset(raws, selected, current_month):
    """Build current curves and completed-month signals."""

    panels = []
    returns = []
    curves = []
    coverage = []

    for ticker in MONITOR_TICKERS:

        rows = selected[
            selected["series_id"] == ticker
        ]

        commodity = rows.iloc[0]["commodity"]

        clean, logs = clean_commodity(raws, rows)

        if clean.empty:
            raise ValueError(f"No clean data for {ticker}")

        # Exclude observations after the contract's last trading day.
        eligible = clean[
            clean["date_"] <= clean["lasttrddate"]
        ].copy()

        if eligible.empty:
            raise ValueError(f"No eligible curve data for {ticker}")

        latest_date = eligible["date_"].max()

        # Latest available curve, including the incomplete month.
        latest_curve = eligible[
            eligible["date_"] == latest_date
        ].copy()

        latest_curve["commodity"] = commodity
        latest_curve["ticker"] = ticker

        curves.append(latest_curve)

        # Exclude months that have not passed the publication safeguard.
        completed = completed_month_data(
            clean,
            current_month,
        )

        panel, ret = panel_and_returns(
            completed,
            commodity,
            ticker,
        )

        panels.append(panel)
        returns.append(ret)

        coverage.append({
            "commodity": commodity,
            "ticker": ticker,
            "latest_date": str(latest_date.date()),
            "latest_completed_month": str(panel.month.max()),
            "n_contracts": len(latest_curve),
        })

    panel = pd.concat(panels, ignore_index=True)
    returns = pd.concat(returns, ignore_index=True)
    curves = pd.concat(curves, ignore_index=True)

    signals = signals_from_returns(returns)

    return panel, returns, signals, curves, pd.DataFrame(coverage)

def build_daily_curves(daily_raws, selected):
    """Clean daily settlements for weekly futures curve comparisons."""

    curves = []

    for ticker in MONITOR_TICKERS:

        rows = selected[
            selected["series_id"] == ticker
        ]

        commodity = rows.iloc[0]["commodity"]

        clean, logs = clean_commodity(daily_raws, rows)

        # Exclude observations after the contract's last trading day.
        clean = clean[
            clean["date_"] <= clean["lasttrddate"]
        ].copy()

        if clean.empty:
            raise ValueError(
                f"No clean daily data for {ticker}"
            )

        clean["commodity"] = commodity
        clean["ticker"] = ticker

        curves.append(clean)

        print(
            f"Clean daily data: {commodity} | "
            f"{len(clean):,} rows | "
            f"{clean['date_'].nunique()} observation dates",
            flush=True,
        )

    return pd.concat(curves, ignore_index=True)

def weekly_curve_comparison(daily_curves, ticker):
    """Compare identical contracts across consecutive observation weeks."""

    data = daily_curves[
        daily_curves["ticker"] == ticker
    ].copy()

    if data.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    data["date_"] = pd.to_datetime(data["date_"])

    # Calendar weeks run Monday through Sunday.
    data["week"] = data["date_"].dt.to_period("W-SUN")

    latest_week = data["week"].max()
    previous_week = latest_week - 1

    current = data[data["week"] == latest_week].copy()
    previous = data[data["week"] == previous_week].copy()

    # Use the latest available settlement date in each week.
    current = current[
        current["date_"] == current["date_"].max()
    ].copy()

    previous = previous[
        previous["date_"] == previous["date_"].max()
    ].copy()

    # Compare identical contracts rather than nearby ranks.
    comparison = previous[
        ["futcode", "delivery_month", "settlement"]
    ].merge(
        current[
            ["futcode", "delivery_month", "settlement"]
        ],
        on=["futcode", "delivery_month"],
        how="inner",
        suffixes=("_previous", "_current"),
        validate="one_to_one",
    )

    comparison["price_change"] = (
        comparison["settlement_current"]
        - comparison["settlement_previous"]
    )

    comparison["pct_change"] = (
        comparison["settlement_current"]
        / comparison["settlement_previous"]
        - 1
    )

    return (
        previous.sort_values("delivery_month"),
        current.sort_values("delivery_month"),
        comparison.sort_values("delivery_month"),
    )

def current_snapshot_dir():
    """Resolve the currently published monitor snapshot."""

    pointer = MONITOR_DIR / "current.json"

    # Support existing monitor data before the first snapshot update.
    if not pointer.exists():
        return MONITOR_DIR

    snapshot = json.loads(pointer.read_text())["snapshot"]

    return MONITOR_DIR / "snapshots" / snapshot


def publish_snapshot(datasets, metadata):
    """Publish a complete monitor snapshot only after all writes succeed."""

    snapshots_dir = MONITOR_DIR / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    snapshot_name = f"snapshot_{uuid4().hex}"
    snapshot_dir = snapshots_dir / snapshot_name
    snapshot_dir.mkdir()

    pointer = MONITOR_DIR / "current.json"
    temporary = MONITOR_DIR / "current.tmp.json"

    try:
        # Write all datasets into an unpublished directory.
        for name, frame in datasets.items():
            to_parquet(
                frame,
                snapshot_dir / f"{name}.parquet",
            )

            print(f"Saved {name}: {len(frame):,} rows")

        # Save metadata alongside the corresponding datasets.
        (snapshot_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        # Publish the complete snapshot with one atomic replacement.
        temporary.write_text(
            json.dumps({"snapshot": snapshot_name})
        )

        temporary.replace(pointer)

    except Exception:
        # Preserve the previous published snapshot on failure.
        shutil.rmtree(snapshot_dir, ignore_errors=True)
        temporary.unlink(missing_ok=True)
        raise

    return snapshot_dir

def monitor_update_due(now=None):
    """Check whether a scheduled weekday acquisition is due."""

    if now is None:
        now = pd.Timestamp.now(tz="America/Chicago")

    required_files = [
        "metadata.json",
        "panel.parquet",
        "returns.parquet",
        "signals.parquet",
        "latest_curves.parquet",
        "daily_curves.parquet",
        "coverage.parquet",
    ]

    try:
        snapshot_dir = current_snapshot_dir()
    except (ValueError, KeyError, OSError, TypeError):
        return True

    if any(
        not (snapshot_dir / name).exists()
        for name in required_files
    ):
        return True

    if now.weekday() >= 5:
        return False

    try:
        metadata = json.loads(
            (snapshot_dir / "metadata.json").read_text()
        )

        last_update = pd.Timestamp(
            metadata["updated_utc"]
        ).tz_convert("America/Chicago")

    except (ValueError, KeyError, OSError, TypeError):
        return True

    scheduled_updates = []

    for days_ago in range(8):

        day = now.normalize() - pd.DateOffset(days=days_ago)

        if day.weekday() >= 5:
            continue

        for hour in UPDATE_HOURS:

            scheduled = day.replace(hour=hour)

            if scheduled <= now:
                scheduled_updates.append(scheduled)

    latest_scheduled = max(scheduled_updates)

    return last_update < latest_scheduled

def main():
    """Refresh monitor data and record update information."""

    start_date, end_date, current_month = monitor_window()

    print(f"Monitor window: {start_date} to {end_date}")

    raws, daily_raws, selected = pull_monitor_data(
        start_date,
        end_date,
    )

    panel, returns, signals, curves, coverage = (
        build_monitor_dataset(
            raws,
            selected,
            current_month,
        )
    )

    daily_curves = build_daily_curves(
        daily_raws,
        selected,
    )

    MONITOR_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "panel": panel,
        "returns": returns,
        "signals": signals,
        "latest_curves": curves,
        "daily_curves": daily_curves,
        "coverage": coverage,
    }

    metadata = {
        "source": "WRDS Datastream",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "start_date": start_date,
        "end_date": end_date,
        "tickers": MONITOR_TICKERS,
        "latest_signal_month": str(signals.month.max()),
    }

    snapshot_dir = publish_snapshot(datasets, metadata)

    print(f"Published snapshot: {snapshot_dir.name}")

    print("\nData coverage:")
    print(coverage.to_string(index=False))

    latest = signals[
        signals["month"] == signals["month"].max()
    ]

    print("\nLatest monthly signals:")
    print(
        latest.sort_values(
            "basis_momentum",
            ascending=False,
        ).to_string(index=False)
    )


if __name__ == "__main__":
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)

    lock = FileLock(
        str(MONITOR_DIR / "update.lock"),
        timeout=0,
    )

    try:
        with lock:
            main()

    except Timeout:
        print("Another monitor update is already running.")
        raise SystemExit(2)