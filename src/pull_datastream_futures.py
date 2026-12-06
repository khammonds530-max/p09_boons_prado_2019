"""Pull commodity futures settlements from WRDS Datastream (``tr_ds_fut``).

Boons and Prado (2019) use month-end settlement prices of every listed
contract, so that they can rank contracts by expiration each month, keep those
expiring after t+2, and compute same-contract returns (their Equation (1)).
This script downloads, for every series in ``data_manual/datastream_series.csv``,
the last available settlement of each contract in each month between the
committed ``START_DATE`` and ``END_DATE`` of ``settings.py``. That is all the
month-end panel and the same-contract returns need, and it is about twenty
times smaller than the daily history.

Two WRDS tables are joined on ``futcode``:

- ``tr_ds_fut.wrds_contract_info``: one row per contract (name, exchange
  ticker, currency, contract month ``contrdate`` as ``MMYY``, last trading day).
- ``tr_ds_fut.wrds_fut_contract``: daily settlement, volume, open interest.

A series is identified by its contract name *and* exchange ticker, in US
dollars, because Datastream reuses names across exchanges. The files are saved
as pulled; cleaning and splicing are in ``clean_datastream_futures.py``.

Caching: a series is downloaded again only when its row of the series map, the
window, the query, or the saved format (``FORMAT_VERSION``) changes, or when the file on disk no longer matches the
SHA-256 in the manifest. ``doit`` reruns this script when ``settings.py``
(the window), the series map, or this file changes; the manifest then decides
which series actually need a new download.

Credentials: ``WRDS_USERNAME`` in ``.env``; the password is read by the
``wrds`` package from ``~/.pgpass`` and is never stored in the project.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime

import pandas as pd

from datastream_config import MANIFEST_FILE, RAW_DIR, load_series_map, raw_path
from settings import END_DATE, START_DATE, config

WRDS_USERNAME = config("WRDS_USERNAME", default="")

# Bump when the saved format changes (columns or types), so cached files made
# by an older version of this script are pulled again.
FORMAT_VERSION = 2

COLUMNS = [
    "futcode", "contrname", "dsmnem", "contrdate", "lasttrddate",
    "date_", "settlement", "volume", "openinterest",
]

QUERY = """
SELECT DISTINCT ON (p.futcode, date_trunc('month', p.date_))
    p.futcode, c.contrname, c.dsmnem, c.contrdate, c.lasttrddate,
    p.date_, p.settlement, p.volume, p.openinterest
FROM tr_ds_fut.wrds_fut_contract AS p
JOIN tr_ds_fut.wrds_contract_info AS c ON p.futcode = c.futcode
WHERE c.contrname = %(contrname)s
  AND c.exchtickersymb = %(exchtickersymb)s
  AND c.isocurrcode = 'USD'
  AND p.date_ BETWEEN %(start_date)s AND %(end_date)s
  AND p.settlement IS NOT NULL
ORDER BY p.futcode, date_trunc('month', p.date_), p.date_ DESC
"""

DAILY_QUERY = """
SELECT DISTINCT ON (p.futcode, p.date_)
    p.futcode, c.contrname, c.dsmnem, c.contrdate, c.lasttrddate,
    p.date_, p.settlement, p.volume, p.openinterest
FROM tr_ds_fut.wrds_fut_contract AS p
JOIN tr_ds_fut.wrds_contract_info AS c ON p.futcode = c.futcode
WHERE c.contrname = %(contrname)s
  AND c.exchtickersymb = %(exchtickersymb)s
  AND c.isocurrcode = 'USD'
  AND p.date_ BETWEEN %(start_date)s AND %(end_date)s
  AND p.settlement IS NOT NULL
ORDER BY p.futcode, p.date_
"""

def window():
    """The committed pull window as ``YYYY-MM-DD`` strings."""
    return START_DATE.strftime("%Y-%m-%d"), END_DATE.strftime("%Y-%m-%d")


def build_query(
    contrname,
    exchtickersymb,
    start_date,
    end_date,
    frequency="monthly",
):
    """SQL and bind parameters for monthly or daily settlements.

    Monthly sampling retains the latest non-missing settlement
    per contract per calendar month.

    Daily sampling retains one settlement per contract per
    observation date for the live monitor.
    """

    queries = {
        "monthly": QUERY,
        "daily": DAILY_QUERY,
    }

    if frequency not in queries:
        raise ValueError(
            f"Unsupported sampling frequency: {frequency}"
        )

    params = {
        "contrname": contrname,
        "exchtickersymb": exchtickersymb,
        "start_date": start_date,
        "end_date": end_date,
    }

    return queries[frequency], params

def series_spec(row, start_date, end_date):
    """What a cached file must have been pulled with to be reused."""
    return {
        "series_id": row.series_id,
        "contrname": row.contrname,
        "exchtickersymb": row.exchtickersymb,
        "start": start_date,
        "end": end_date,
        "query_sha256": hashlib.sha256(QUERY.encode()).hexdigest(),
        "format_version": FORMAT_VERSION,
    }


def file_sha256(path):
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_cached(path, spec, record):
    """True when ``path`` exists, was pulled with ``spec`` and is unchanged."""
    return (
        path.exists()
        and all(record.get(key) == value for key, value in spec.items())
        and file_sha256(path) == record.get("sha256")
    )


def tidy_types(frame):
    """Give the pulled columns stable NumPy types, whatever the driver returned.

    The ``wrds`` package can return pandas nullable dtypes (``Float64`` with
    ``pd.NA``). Downstream code tests completeness with ``np.isfinite``, which
    does not see ``pd.NA`` as missing, so numbers are cast to plain
    ``float64`` (missing = NaN) and text to ``object``.
    """
    frame = frame.reindex(columns=COLUMNS).copy()
    frame["futcode"] = pd.to_numeric(frame["futcode"]).astype("int64")
    for column in ["contrname", "dsmnem", "contrdate"]:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), None)
    for column in ["lasttrddate", "date_"]:
        frame[column] = pd.to_datetime(frame[column])
    for column in ["settlement", "volume", "openinterest"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame.sort_values(["date_", "futcode"]).reset_index(drop=True)


def connect(wrds_username=WRDS_USERNAME):
    """Open a WRDS connection (the password comes from ``~/.pgpass``)."""
    import wrds

    if not wrds_username:
        raise RuntimeError(
            "WRDS_USERNAME is not set. Copy .env.example to .env and set it."
        )
    return wrds.Connection(wrds_username=wrds_username)


def write_manifest(records, manifest_file=MANIFEST_FILE):
    """Write the provenance manifest for the raw files."""
    manifest_file.write_text(
        json.dumps(
            {
                "source": "WRDS Datastream futures (tr_ds_fut)",
                "frequency": "last settlement per contract per month",
                "files": dict(sorted(records.items())),
            },
            indent=2,
        )
    )


def pull(force=False, series_map=None, raw_dir=RAW_DIR, manifest_file=MANIFEST_FILE,
         connect=connect):
    """Download every series that is not cached, and update the manifest.

    One WRDS connection is opened, only if something needs downloading, and
    closed at the end. A series that returns no rows raises an error rather
    than silently dropping a commodity from the cross-section.
    """
    series_map = load_series_map() if series_map is None else series_map
    start_date, end_date = window()
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    records = manifest.get("files", {})
    db = None
    try:
        for row in series_map.itertuples(index=False):
            path = raw_path(row.series_id, raw_dir)
            spec = series_spec(row, start_date, end_date)
            if not force and is_cached(path, spec, records.get(row.series_id, {})):
                print(f"Cached: {row.series_id} ({row.commodity})", flush=True)
                continue
            if db is None:
                db = connect()
            sql, params = build_query(row.contrname, row.exchtickersymb, start_date, end_date)
            frame = db.raw_sql(sql, params=params)
            if frame.empty:
                raise RuntimeError(
                    f"No WRDS rows for {row.series_id} ({row.commodity}): "
                    "review data_manual/datastream_series.csv."
                )
            frame = tidy_types(frame)
            temporary = path.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)
            records[row.series_id] = dict(
                **spec,
                rows=len(frame),
                contracts=int(frame.futcode.nunique()),
                first_date=str(frame.date_.min().date()),
                last_date=str(frame.date_.max().date()),
                downloaded_utc=datetime.now(UTC).isoformat(timespec="seconds"),
                sha256=file_sha256(path),
            )
            write_manifest(records, manifest_file)
            print(
                f"Downloaded: {row.series_id} ({row.commodity}): {len(frame):,} "
                f"contract-months, {records[row.series_id]['first_date']} to "
                f"{records[row.series_id]['last_date']}",
                flush=True,
            )
    finally:
        if db is not None:
            db.close()
    # Rewrite once more so that entries for series no longer in the map go.
    keep = set(series_map.series_id)
    write_manifest({k: v for k, v in records.items() if k in keep}, manifest_file)


def load_raw(series_id, raw_dir=RAW_DIR):
    """Read one pulled series."""
    return pd.read_parquet(raw_path(series_id, raw_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download every series")
    pull(force=parser.parse_args().force)
