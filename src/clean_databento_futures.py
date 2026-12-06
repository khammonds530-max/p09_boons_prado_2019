"""Clean the Databento month-end settlements into the Datastream contract-month schema.

``pull_databento_futures.py`` stores, for every outright CME contract, its final
settlement and open interest on the last one or two weekdays of each month, and
each contract's definition. This script writes one file per commodity in the
schema ``clean_datastream_futures.py`` uses, so the same panel and return code
reads either source:

1. **Contracts.** Each settlement is joined to its contract's definition
   (delivery month from ``maturity_year``/``maturity_month``, last trading day
   from ``expiration``). Settlements of contracts without a definition are
   counted and reported; they cannot be assigned to a commodity.
2. **Delivery windows.** A commodity whose contract was replaced (lumber: LBS
   then LBR) keeps each root only for the delivery months the series map gives
   it, exactly as the Datastream splice does.
3. **Month-end.** The last settlement of each contract in each month is kept.
4. **Zero settlements** are dropped (no price); negative prices are kept.
5. **Contracts, not ids.** CME reuses a few instrument ids for another contract
   years later, and re-issues the id of a few contracts during their life (the
   same RBG9 was two ids). So settlements are matched to definitions by id and
   expiry (``assign_contracts``, against all definitions before filtering to one
   commodity), and a contract is identified by its delivery month: its code is
   ``ID_OFFSET + 100 * year + month``, never equal to a Datastream code. If two
   ids of one contract settle on the same date, the id with more observations
   is kept (as Datastream rule 6 does). ``combine_futures_sources.py`` maps
   contracts that exist in both sources to the Datastream code.

Outputs: ``DATA_DIR/futures/databento/clean/{ticker}_futures.parquet``.
"""

import pandas as pd

from clean_datastream_futures import CLEAN_COLUMNS
from datastream_config import (
    DATABENTO_CLEAN_DIR,
    DATABENTO_DEFINITIONS_FILE,
    DATABENTO_SETTLEMENTS_FILE,
    clean_path,
    load_series_map,
)
from pull_databento_futures import assign_contracts, databento_roots

ID_OFFSET = 10**10


def contract_months(definitions):
    """Definitions with delivery month, MMYY code and last trading day."""
    defs = definitions.copy()
    defs["delivery_month"] = pd.PeriodIndex.from_fields(
        year=defs.maturity_year.astype(int), month=defs.maturity_month.astype(int), freq="M"
    )
    defs["contrdate"] = (defs.maturity_month.astype(int).map("{:02d}".format)
                         + (defs.maturity_year.astype(int) % 100).map("{:02d}".format))
    defs["lasttrddate"] = pd.to_datetime(defs.expiration).dt.normalize()
    return defs


def in_window(delivery_month, first_delivery, last_delivery):
    """Mask of delivery months inside [first, last] (blank = open)."""
    mask = pd.Series(True, index=delivery_month.index)
    if isinstance(first_delivery, str) and first_delivery:
        mask &= delivery_month >= pd.Period(first_delivery, freq="M")
    if isinstance(last_delivery, str) and last_delivery:
        mask &= delivery_month <= pd.Period(last_delivery, freq="M")
    return mask


def clean_commodity(settlements, definitions, roots):
    """One commodity's clean contract-month table, and a log of what was dropped.

    ``definitions`` holds every contract's definition (all commodities), so a
    reused instrument id is resolved before filtering; ``roots`` holds this
    commodity's rows of ``databento_roots`` (root and delivery window).
    """
    assigned = assign_contracts(settlements, definitions)
    data = assigned.loc[assigned.raw_symbol.notna() & assigned.root.isin(roots.root)]
    data = contract_months(data)
    keep = pd.Series(False, index=data.index)
    for row in roots.itertuples(index=False):
        keep |= data.root.eq(row.root) & in_window(data.delivery_month, row.first_delivery,
                                                    row.last_delivery)
    data = data.loc[keep]
    zeros = data.settlement.eq(0)
    data = data.loc[~zeros].copy()
    data["month"] = data.date.dt.to_period("M")
    data["futcode"] = (ID_OFFSET + 100 * data.maturity_year.astype("int64")
                       + data.maturity_month.astype("int64"))
    observations = data.groupby("instrument_id").date.transform("size")
    data = data.assign(observations=observations).sort_values(["date", "observations"])
    reissued = int(data.duplicated(["futcode", "date"]).sum())
    data = data.drop_duplicates(["futcode", "date"], keep="last")
    data = data.drop_duplicates(["futcode", "month"], keep="last")
    clean = pd.DataFrame({
        "futcode": data.futcode,
        "contrname": data.root,
        "dsmnem": data.raw_symbol,
        "contrdate": data.contrdate,
        "lasttrddate": data.lasttrddate,
        "date_": data.date,
        "settlement": data.settlement.astype(float),
        "volume": float("nan"),
        "openinterest": data.open_interest.astype(float),
        "series_id": "DB_" + data.root,
        "delivery_month": data.delivery_month.astype(str),
        "lasttrddate_filled": False,
    })
    if clean.duplicated(["futcode", "date_"]).any():
        raise ValueError("Duplicate contract-date in Databento data")
    if clean.drop_duplicates("futcode").delivery_month.duplicated().any():
        raise ValueError("Two Databento contracts for one delivery month")
    clean = clean.sort_values(["date_", "lasttrddate", "futcode"]).reset_index(drop=True)
    log = {"zero_settlements_dropped": int(zeros.sum()), "reissued_id_duplicates": reissued}
    return clean[CLEAN_COLUMNS], log


def main(clean_dir=DATABENTO_CLEAN_DIR):
    """Write one clean Databento file per CME commodity."""
    settlements = pd.read_parquet(DATABENTO_SETTLEMENTS_FILE)
    settlements["date"] = pd.to_datetime(settlements.date)
    definitions = pd.read_parquet(DATABENTO_DEFINITIONS_FILE)
    roots = databento_roots(load_series_map())
    undefined = assign_contracts(settlements, definitions).raw_symbol.isna()
    print(f"Settlements without a contract definition: {int(undefined.sum())}", flush=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    for ticker, rows in roots.groupby("ticker"):
        clean, log = clean_commodity(settlements, definitions, rows)
        clean.to_parquet(clean_path(ticker, clean_dir), index=False)
        months = pd.to_datetime(clean.date_).dt.to_period("M")
        print(f"{rows.commodity.iloc[0]}: {months.min()} to {months.max()}, "
              f"{len(clean):,} contract-months, {clean.futcode.nunique()} contracts, {log}",
              flush=True)


if __name__ == "__main__":
    main()
