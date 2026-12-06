"""Pull month-end settlements of the CME Group commodities from Databento.

Databento's CME Globex feed (``GLBX.MDP3``, from June 2010) covers 17 of the 21
commodities; the ICE softs are not on it. Like the WRDS pull, this keeps one
settlement per contract per month-end. Databento has no server-side filter for
that, so each request asks only for a short window at a month-end:

- **Contracts:** ``symbology.resolve`` (free, no data) lists every contract under
  each root's parent symbol (``ZC.FUT``); calendar spreads and strips are
  dropped, so only outright contracts are requested, by instrument id (raw
  symbols such as ``ZCN0`` repeat every decade).
- **Settlements:** the ``statistics`` schema from 00:00 UTC on the month's last
  weekday to 36 hours later. That holds the final settlement of that day
  (published just after midnight UTC) and of the day before (a fallback when
  the last weekday is an exchange holiday). Only settlements
  (``stat_type`` 3) and open interest (9) are kept, final values preferred.
- **Definitions:** the ``definition`` schema, once per contract, at the
  month-end of its first settlement (retried at later month-ends if missing),
  for its expiration and maturity. CME reuses a few instrument ids for a
  different contract years later, so settlements are matched to definitions by
  id and expiry (``assign_contracts``), not by id alone.

Requests wait mostly on Databento's servers, so ``WORKERS`` run at once.

Every request is priced first with ``metadata.get_cost`` and the pull stops if
any costs more than ``MAX_COST_USD``. Months already pulled are listed in
``DATA_DIR/futures/databento/manifest.json`` and never requested again, so a
rerun downloads only new month-ends; with nothing new it makes no API call.
The API key is read from ``DATABENTO_API_KEY`` in ``.env``.

Outputs (git-ignored): ``settlements.parquet``, ``definitions.parquet`` and
``manifest.json`` in ``DATA_DIR/futures/databento``.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import pandas as pd

from datastream_config import (
    DATABENTO_DEFINITIONS_FILE,
    DATABENTO_DIR,
    DATABENTO_MANIFEST_FILE,
    DATABENTO_SETTLEMENTS_FILE,
    load_series_map,
)
from settings import END_DATE, config

DATASET = "GLBX.MDP3"
FIRST_MONTH = "2010-06"  # Databento's GLBX.MDP3 history starts on 2010-06-06
FORMAT_VERSION = 1
MAX_COST_USD = 0.0  # the course subscription makes these queries free
WINDOW_HOURS = 36
WORKERS = 6  # concurrent requests
CHECKPOINT_MONTHS = 10
DEFINITION_ATTEMPTS = 4  # month-ends tried per contract for its definition
POST_EXPIRY_DAYS = 31
SETTLEMENT, OPEN_INTEREST = 3, 9  # databento StatType codes
FINAL_FLAG = 1  # stat_flags bit set on CME final (not preliminary) settlements

# Series in the map that are not on CME Globex: the ICE softs, and two legacy
# series that ended before Databento starts (pit rough rice, heating-oil-based
# unleaded gasoline).
NOT_ON_GLOBEX = {"CT", "KC", "CC", "OJ", "RR", "HU"}
MONTH_CODES = "FGHJKMNQUVXZ"

DEFINITION_COLUMNS = ["instrument_id", "raw_symbol", "root", "expiration",
                      "maturity_year", "maturity_month"]
SETTLEMENT_COLUMNS = ["instrument_id", "date", "settlement", "open_interest"]


def databento_roots(series_map):
    """In-use series available on CME Globex, with their delivery windows."""
    use = series_map.loc[series_map.role.eq("use") & ~series_map.exchtickersymb.isin(NOT_ON_GLOBEX)]
    return use[["commodity", "ticker", "exchtickersymb", "first_delivery", "last_delivery"]].rename(
        columns={"exchtickersymb": "root"}
    ).reset_index(drop=True)


def month_window(month):
    """(start, end) UTC timestamps of the request window for one month-end."""
    month = pd.Period(month, freq="M")
    last_weekday = pd.offsets.BMonthEnd().rollforward(month.to_timestamp())
    start = pd.Timestamp(last_weekday).tz_localize("UTC")
    return start, start + pd.Timedelta(hours=WINDOW_HOURS)


def months_to_pull(first_month, last_month, done):
    """Month labels in [first_month, last_month] not already in ``done``."""
    months = pd.period_range(first_month, last_month, freq="M").astype(str)
    return [m for m in months if m not in done]


def outright_rows(root, mapping):
    """Outright contracts in a ``symbology.resolve`` result for one root."""
    pattern = re.compile(rf"^{re.escape(root)}[{MONTH_CODES}]\d$")
    rows = []
    for symbol, intervals in mapping.items():
        if pattern.match(symbol):
            for interval in intervals:
                rows.append({
                    "root": root,
                    "raw_symbol": symbol,
                    "instrument_id": int(interval["s"]),
                    "d0": pd.Timestamp(interval["d0"], tz="UTC"),
                    "d1": pd.Timestamp(interval["d1"], tz="UTC") + pd.Timedelta(days=1),
                })
    return rows


def active_ids(instruments, start, end):
    """Instrument ids whose symbol interval overlaps [start, end)."""
    live = instruments.loc[(instruments.d0 < end) & (instruments.d1 > start)]
    return sorted(live.instrument_id.unique().tolist())


def final_statistics(records):
    """One settlement and one open interest per contract and trading date.

    ``records`` is a statistics frame (``ts_recv``, ``ts_ref``, ``instrument_id``,
    ``stat_type``, ``price``, ``quantity``, ``stat_flags``, ``update_action``).
    A final settlement is preferred to a preliminary one; otherwise the last
    received value wins. Deleted records (``update_action`` 2) and records with
    no reference date (Databento's undefined timestamp) are ignored.
    """
    keep = records.loc[records.stat_type.isin([SETTLEMENT, OPEN_INTEREST])
                       & records.update_action.eq(1) & records.ts_ref.notna()].copy()
    if keep.empty:
        return pd.DataFrame(columns=SETTLEMENT_COLUMNS)
    keep["date"] = pd.to_datetime(keep.ts_ref).dt.tz_localize(None).dt.normalize()
    keep["final"] = (keep.stat_flags.astype(int) & FINAL_FLAG).astype(bool)
    keep = keep.sort_values(["final", "ts_recv"]).drop_duplicates(
        ["instrument_id", "date", "stat_type"], keep="last"
    )
    keep["value"] = keep.price.where(keep.stat_type.eq(SETTLEMENT), keep.quantity)
    wide = keep.pivot(index=["instrument_id", "date"], columns="stat_type", values="value")
    wide = wide.rename(columns={SETTLEMENT: "settlement", OPEN_INTEREST: "open_interest"})
    wide = wide.reindex(columns=["settlement", "open_interest"]).reset_index()
    wide.columns.name = None
    return wide.loc[wide.settlement.notna(), SETTLEMENT_COLUMNS]


def definition_rows(records):
    """Expiration and maturity of each contract in a definition frame.

    The root is read from the raw symbol (``LBSF9`` -> ``LBS``), which stays
    right when CME reuses an instrument id for another commodity's contract.
    """
    if records.empty:
        return pd.DataFrame(columns=DEFINITION_COLUMNS)
    latest = records.sort_values("ts_recv").drop_duplicates(["instrument_id", "raw_symbol"],
                                                            keep="last")
    out = latest.assign(
        root=latest.raw_symbol.str[:-2],
        expiration=pd.to_datetime(latest.expiration).dt.tz_localize(None),
    )
    return out[DEFINITION_COLUMNS].reset_index(drop=True)


def assign_contracts(settlements, definitions):
    """Attach each settlement to its contract's definition.

    CME reuses a few instrument ids for a different contract years later, so an
    id alone does not identify a contract. Each settlement goes to the
    definition with that id whose expiration is the first on or after the
    settlement date. Settlements with no such definition get missing fields.
    """
    left = settlements.assign(
        instrument_id=settlements.instrument_id.astype("int64"),
        date=pd.to_datetime(settlements.date),
    ).sort_values("date")

    right = definitions.assign(
        instrument_id=definitions.instrument_id.astype("int64"),
        expiry_day=pd.to_datetime(definitions.expiration).dt.normalize(),
    ).sort_values("expiry_day")
    merged = pd.merge_asof(left, right, left_on="date", right_on="expiry_day",
                           by="instrument_id", direction="forward")
    return merged.drop(columns="expiry_day")


def needing_definition(settlements, definitions):
    """Settlements with no matching definition that a lookup could still fix.

    A settlement dated up to ``POST_EXPIRY_DAYS`` after the expiry of a contract
    with the same id is a post-expiry print (feeder cattle, for example, is
    cash-settled the day after its last trading day). It is not a tradable
    month-end price, so it is left unmatched rather than looked up again.
    """
    assigned = assign_contracts(settlements, definitions)
    open_rows = assigned.loc[assigned.raw_symbol.isna(), ["instrument_id", "date"]]
    if open_rows.empty or definitions.empty:
        return open_rows
    expiries = definitions.assign(
        instrument_id=definitions.instrument_id.astype("int64"),
        expiry_day=pd.to_datetime(definitions.expiration).dt.normalize(),
    ).sort_values("expiry_day")
    previous = pd.merge_asof(open_rows.sort_values("date"), expiries[["instrument_id", "expiry_day"]],
                             left_on="date", right_on="expiry_day", by="instrument_id",
                             direction="backward")
    post_expiry = (previous.date - previous.expiry_day).dt.days.le(POST_EXPIRY_DAYS)
    return previous.loc[~post_expiry, ["instrument_id", "date"]]


def write_atomic(frame, path):
    """Write parquet through a temporary file so a crash never leaves half a file."""
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def load_store(path, columns):
    """An existing parquet store, or an empty frame with ``columns``."""
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=columns)


def client_from_env():
    """A Databento historical client, keyed from DATABENTO_API_KEY."""
    import databento as db

    key = config("DATABENTO_API_KEY", default="")
    if not key:
        raise RuntimeError("DATABENTO_API_KEY is not set. Copy .env.example to .env and set it.")
    return db.Historical(key=key)


def with_retries(call, *args, attempts=3, **kwargs):
    """Run a Databento request, retrying dropped connections and server errors.

    Client errors (a bad query, a missing key) are raised at once; transient
    failures are retried with a growing pause.
    """
    import databento as db
    import requests

    transient = (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                 requests.exceptions.Timeout, db.BentoServerError)
    for attempt in range(1, attempts + 1):
        try:
            return call(*args, **kwargs)
        except transient as error:
            if attempt == attempts:
                raise
            print(f"Databento: retrying after {type(error).__name__} ({attempt}/{attempts})",
                  flush=True)
            time.sleep(5 * attempt)


def priced_range(client, **query):
    """``get_range`` after checking the query's cost (the course rule)."""
    cost = with_retries(client.metadata.get_cost, **query)
    if cost > MAX_COST_USD:
        raise RuntimeError(f"Databento query would cost ${cost:.4f} (limit ${MAX_COST_USD}): {query}")
    return with_retries(client.timeseries.get_range, **query).to_df().reset_index()


def pull(last_month=None, client=None):
    """Download every missing month-end from FIRST_MONTH to ``last_month``."""
    last_month = str(pd.Period(END_DATE, freq="M")) if last_month is None else last_month
    DATABENTO_DIR.mkdir(parents=True, exist_ok=True)
    manifest = (json.loads(DATABENTO_MANIFEST_FILE.read_text())
                if DATABENTO_MANIFEST_FILE.exists() else {})
    if manifest.get("format_version") != FORMAT_VERSION:
        manifest = {"format_version": FORMAT_VERSION, "dataset": DATASET, "months": {}}
    missing = months_to_pull(FIRST_MONTH, last_month, manifest["months"])
    settlements = load_store(DATABENTO_SETTLEMENTS_FILE, SETTLEMENT_COLUMNS)
    settlements = settlements.loc[settlements.date.notna()]
    definitions = load_store(DATABENTO_DEFINITIONS_FILE, DEFINITION_COLUMNS)
    if len(definitions):
        definitions["root"] = definitions.raw_symbol.str[:-2]
    given_up = {tuple(x) for x in manifest.get("no_definition", [])}

    def still_open():
        """Settlements needing a definition, minus lookups that already failed."""
        rows = needing_definition(settlements, definitions)
        keys = list(zip(rows.instrument_id.astype(int), rows.date.dt.strftime("%Y-%m-%d")))
        return rows.loc[[k not in given_up for k in keys]]

    undefined = len(settlements) > 0 and not still_open().empty
    if not missing and not undefined:
        print(f"Databento: all month-ends {FIRST_MONTH} to {last_month} cached.", flush=True)
        return
    client = client or client_from_env()
    available = pd.Timestamp(with_retries(client.metadata.get_dataset_range, dataset=DATASET)["end"])
    roots = databento_roots(load_series_map())
    start = month_window(FIRST_MONTH)[0]
    instruments = pd.DataFrame([
        row
        for root in roots.root.unique()
        for row in outright_rows(root, with_retries(
            client.symbology.resolve, dataset=DATASET, symbols=[f"{root}.FUT"], stype_in="parent",
            stype_out="instrument_id", start_date=start.date().isoformat(),
            end_date=available.date().isoformat())["result"])
    ])
    months = [m for m in missing if month_window(m)[1] <= available]
    if len(months) < len(missing):
        print(f"Databento: {len(missing) - len(months)} month-end(s) not yet available.", flush=True)

    def fetch_month(month):
        """Final settlements and open interest of every live contract at one month-end."""
        window_start, window_end = month_window(month)
        ids = active_ids(instruments, window_start, window_end)
        stats = priced_range(client, schema="statistics", dataset=DATASET, symbols=ids,
                             stype_in="instrument_id", start=window_start.isoformat(),
                             end=window_end.isoformat())
        return month, ids, final_statistics(stats)

    def save():
        """Write both stores, then the manifest that vouches for them."""
        write_atomic(settlements, DATABENTO_SETTLEMENTS_FILE)
        if not definitions.empty:
            write_atomic(definitions.drop_duplicates(["instrument_id", "raw_symbol"], keep="last"),
                         DATABENTO_DEFINITIONS_FILE)
        DATABENTO_MANIFEST_FILE.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    # Requests wait mostly on Databento's servers, so a few run at once. Results
    # are merged one at a time and saved every few months, so an interrupted
    # pull resumes where it stopped.
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for count, future in enumerate(
                as_completed([pool.submit(fetch_month, m) for m in months]), start=1
            ):
                month, ids, month_stats = future.result()
                settlements = (month_stats if settlements.empty
                               else pd.concat([settlements, month_stats], ignore_index=True))
                settlements = settlements.drop_duplicates(["instrument_id", "date"], keep="last")
                manifest["months"][month] = {
                    "contracts_requested": len(ids),
                    "settlements": len(month_stats),
                    "pulled_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                print(f"Databento {month}: {len(ids)} contracts, {len(month_stats)} settlements "
                      f"({count}/{len(months)})", flush=True)
                if count % CHECKPOINT_MONTHS == 0:
                    save()
    finally:
        settlements = settlements.sort_values(["date", "instrument_id"]).reset_index(drop=True)
        save()

    # Definitions, once per contract, from the month-end of the contract's first
    # settlement that has none (symbology dates are rounded to the month, so a
    # contract can look live before it is listed). A contract whose definition
    # is not in that window is retried at its next month-ends. Definitions go
    # out when the session opens (about 23:00 UTC the evening before), so each
    # request starts a day before the settlement window.
    def fetch_definitions(month, ids):
        """Definitions of ``ids`` around one month-end."""
        window_start, window_end = month_window(month)
        return definition_rows(priced_range(
            client, schema="definition", dataset=DATASET, symbols=sorted(ids),
            stype_in="instrument_id", start=(window_start - pd.Timedelta(days=1)).isoformat(),
            end=window_end.isoformat()))

    for attempt in range(DEFINITION_ATTEMPTS):
        open_rows = still_open()
        if open_rows.empty:
            break
        open_rows = open_rows.assign(month=open_rows.date.dt.to_period("M").astype(str))
        months_by_id = open_rows.groupby("instrument_id").month.apply(lambda m: sorted(set(m)))
        groups = {}
        for instrument, id_months in months_by_id.items():
            month = id_months[min(attempt, len(id_months) - 1)]
            groups.setdefault(month, set()).add(int(instrument))
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            new = [f.result() for f in as_completed(
                [pool.submit(fetch_definitions, m, ids) for m, ids in groups.items()])]
        definitions = pd.concat([d for d in [definitions, *new] if not d.empty], ignore_index=True)
        definitions = definitions.drop_duplicates(["instrument_id", "raw_symbol"], keep="last")
        definitions = definitions.sort_values(["instrument_id", "expiration"]).reset_index(drop=True)
        save()
        print(f"Databento definitions, pass {attempt + 1}: {len(months_by_id)} contracts looked up",
              flush=True)
    # Lookups that failed every attempt are recorded so later runs skip them.
    failed = still_open()
    manifest["no_definition"] = sorted(given_up | set(zip(
        failed.instrument_id.astype(int).tolist(), failed.date.dt.strftime("%Y-%m-%d").tolist())))
    save()
    unmatched = assign_contracts(settlements, definitions).raw_symbol.isna().sum()
    missing_defs = len(needing_definition(settlements, definitions))
    print(f"Databento: {len(definitions)} contract definitions; {unmatched} settlements unmatched "
          f"({unmatched - missing_defs} post-expiry prints, {missing_defs} without a definition)",
          flush=True)

if __name__ == "__main__":
    pull()
