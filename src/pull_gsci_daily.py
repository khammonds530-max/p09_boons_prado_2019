
"""Acquire daily WRDS settlements for the GSCI-style roll comparison."""

import hashlib
import json
from datetime import UTC, datetime

import pandas as pd

from data_config import FUTURES_DIR, load_series_map
from pull_datastream_futures import (
    QUERY,
    build_query,
    connect,
    file_sha256,
    is_cached,
    tidy_types,
)

START_DATE = "2008-12-01"
END_DATE = "2014-02-28"

GSCI_DIR = FUTURES_DIR / "gsci"
RAW_DIR = GSCI_DIR / "raw"
MANIFEST_FILE = GSCI_DIR / "manifest.json"

FORMAT_VERSION = 1

# Retain the existing WRDS filters but retrieve daily settlements
# instead of selecting only the last settlement of each month.
DAILY_QUERY = QUERY.replace(
    "SELECT DISTINCT ON (p.futcode, date_trunc('month', p.date_))",
    "SELECT",
).replace(
    "ORDER BY p.futcode, date_trunc('month', p.date_), p.date_ DESC",
    "ORDER BY p.futcode, p.date_",
)


def required_series():
    """Select series relevant to the historical comparison window."""
    series = load_series_map()
    series = series.loc[series.role.eq("use")].copy()

    start = pd.Period(START_DATE, freq="M")

    # Include contracts delivered after the comparison window because
    # the paper selects contracts expiring more than two months ahead.
    end = pd.Period(END_DATE, freq="M") + 24

    keep = (
        series["last_delivery"].eq("")
        | series["last_delivery"].ge(str(start))
    ) & (
        series["first_delivery"].eq("")
        | series["first_delivery"].le(str(end))
    )

    return series.loc[keep].reset_index(drop=True)


def write_manifest(records):
    """Save daily data provenance and cache metadata."""
    temporary = MANIFEST_FILE.with_suffix(".tmp.json")

    temporary.write_text(
        json.dumps(
            {
                "source": "WRDS Datastream futures (tr_ds_fut)",
                "frequency": "daily settlements",
                "files": records,
            },
            indent=2,
        )
    )

    temporary.replace(MANIFEST_FILE)


def pull():
    """Download missing daily series and reuse verified cached files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    manifest = (
        json.loads(MANIFEST_FILE.read_text())
        if MANIFEST_FILE.exists()
        else {}
    )

    records = manifest.get("files", {})
    series = required_series()
    db = None

    try:
        for row in series.itertuples(index=False):
            path = RAW_DIR / f"{row.series_id}.parquet"

            spec = {
                "series_id": row.series_id,
                "contrname": row.contrname,
                "exchtickersymb": row.exchtickersymb,
                "start": START_DATE,
                "end": END_DATE,
                "query_sha256": hashlib.sha256(
                    DAILY_QUERY.encode()
                ).hexdigest(),
                "format_version": FORMAT_VERSION,
            }

            if is_cached(
                path, spec, records.get(row.series_id, {})
            ):
                print(
                    f"Cached: {row.series_id} ({row.commodity})",
                    flush=True,
                )
                continue

            if db is None:
                db = connect()

            _, params = build_query(
                row.contrname,
                row.exchtickersymb,
                START_DATE,
                END_DATE,
            )

            frame = db.raw_sql(DAILY_QUERY, params=params)

            if frame.empty:
                raise RuntimeError(
                    f"No daily settlements for {row.series_id}"
                )

            frame = tidy_types(frame)

            duplicates = frame.loc[
                frame.duplicated(["futcode", "date_"], keep=False)
            ]

            if not duplicates.empty:
                conflicts = (
                    duplicates.groupby(["futcode", "date_"])[
                        ["settlement", "lasttrddate"]
                    ].nunique(dropna=False)
                )

                if (conflicts > 1).any().any():
                    raise ValueError(
                        f"Conflicting duplicate observations: {row.series_id}"
                    )

                before = len(frame)

                frame = frame.drop_duplicates(
                    subset=["futcode", "date_"],
                    keep="first",
                ).reset_index(drop=True)

                print(
                    f"Removed {before - len(frame):,} duplicate "
                    f"observations from {row.series_id}",
                    flush=True,
                )

            temporary = path.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)

            records[row.series_id] = {
                **spec,
                "rows": len(frame),
                "contracts": int(frame.futcode.nunique()),
                "first_date": str(frame.date_.min().date()),
                "last_date": str(frame.date_.max().date()),
                "downloaded_utc": datetime.now(UTC).isoformat(
                    timespec="seconds"
                ),
                "sha256": file_sha256(path),
            }

            write_manifest(records)

            print(
                f"Downloaded: {row.series_id} ({row.commodity}): "
                f"{len(frame):,} daily observations, "
                f"{records[row.series_id]['first_date']} to "
                f"{records[row.series_id]['last_date']}",
                flush=True,
            )

    finally:
        if db is not None:
            db.close()

    print(f"\nDaily data saved to {RAW_DIR}")


if __name__ == "__main__":
    pull()
