"""Combine Datastream and Databento into the clean files every analysis reads.

For each commodity, Datastream is used through its last complete month
(``complete_month`` of its last settlement). For the CME commodities, Databento
supplies the months after that; the ICE softs stay on Datastream throughout.
The replication sample (1986-2014) is therefore pure Datastream, and Databento
extends the CME commodities to the present.

**Units.** The sources quote rough rice differently (Datastream in cents per
hundredweight, Databento in dollars), so Databento prices are first converted to
Datastream's units by ``unit_factor``: the power of ten that matches the two
sources' settlements of the same contract on the same date in the overlap.

Contracts are matched across sources by delivery month: a Databento contract
that Datastream also lists takes its Datastream code, so a position held over
the switch keeps its identity and its return is still computed on one contract
(a Datastream price at the switch month-end and a Databento price a month
later). The overlap is checked in ``validate_databento.py``.

Outputs: ``DATA_DIR/futures/clean/{ticker}_futures.parquet`` and
``DATA_DIR/futures/sources.csv`` (switch month and row counts per commodity).
"""

import math

import pandas as pd

from datastream_config import (
    CLEAN_DIR,
    DATABENTO_CLEAN_DIR,
    DATASTREAM_CLEAN_DIR,
    SOURCES_FILE,
    UNIVERSE_FILE,
    clean_path,
    complete_month,
)


def unit_factor(datastream, databento):
    """Power of ten converting Databento prices to Datastream's units.

    Taken from the median ratio of settlements of the same contract on the same
    date. Raises if the sources share no prices, or if the ratio is not within
    1% of a power of ten (a unit difference is exact; anything else is a data
    problem the validation must explain).
    """
    keys = ["delivery_month", "date_"]
    left = datastream[keys + ["settlement"]].assign(date_=lambda d: pd.to_datetime(d.date_))
    right = databento[keys + ["settlement"]].assign(date_=lambda d: pd.to_datetime(d.date_))
    matched = left.merge(right, on=keys, suffixes=("_ds", "_db"))
    matched = matched.loc[(matched.settlement_ds > 0) & (matched.settlement_db > 0)]
    if matched.empty:
        raise ValueError("No common settlements to infer the unit factor from")
    ratio = (matched.settlement_ds / matched.settlement_db).median()
    factor = 10.0 ** round(math.log10(ratio))
    if abs(ratio / factor - 1) > 0.01:
        raise ValueError(f"Price ratio {ratio:.4f} is not a power of ten")
    return factor


def splice(datastream, databento):
    """Datastream through its last complete month, then Databento.

    Returns the combined frame and a summary dict. With no Databento rows after
    the switch month the result is the Datastream frame unchanged.
    """
    ds_months = pd.to_datetime(datastream.date_).dt.to_period("M")
    switch = complete_month(pd.to_datetime(datastream.date_).max())
    summary = {"datastream_through": str(switch), "databento_unit_factor": None,
               "databento_from": None,
               "databento_through": None, "rows_databento": 0, "contracts_mapped": 0,
               "contracts_new": 0}
    kept = datastream.loc[ds_months <= switch]
    summary["rows_datastream"] = len(kept)
    if databento is None or databento.empty:
        return kept.reset_index(drop=True), summary
    db_months = pd.to_datetime(databento.date_).dt.to_period("M")
    later = databento.loc[db_months > switch].copy()
    if later.empty:
        return kept.reset_index(drop=True), summary
    factor = unit_factor(datastream, databento)
    later["settlement"] = later.settlement * factor
    summary["databento_unit_factor"] = factor
    codes = datastream.drop_duplicates("futcode").set_index("delivery_month").futcode
    mapped = later.delivery_month.map(codes)
    summary["contracts_mapped"] = int(later.loc[mapped.notna(), "futcode"].nunique())
    summary["contracts_new"] = int(later.loc[mapped.isna(), "futcode"].nunique())
    later["futcode"] = mapped.fillna(later.futcode).astype("int64")
    combined = pd.concat([kept, later], ignore_index=True)
    if combined.duplicated(["futcode", "date_"]).any():
        raise ValueError("Duplicate contract-date after combining sources")
    if combined.drop_duplicates(["futcode", "delivery_month"]).futcode.duplicated().any():
        raise ValueError("A contract code maps to two delivery months")
    later_months = pd.to_datetime(later.date_).dt.to_period("M")
    summary.update(databento_from=str(later_months.min()), databento_through=str(later_months.max()),
                   rows_databento=len(later))
    combined = combined.sort_values(["date_", "lasttrddate", "futcode"]).reset_index(drop=True)
    return combined, summary


def main():
    """Write the combined clean file of every commodity and the sources table."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for commodity in pd.read_csv(UNIVERSE_FILE).itertuples(index=False):
        datastream = pd.read_parquet(clean_path(commodity.ticker, DATASTREAM_CLEAN_DIR))
        db_file = clean_path(commodity.ticker, DATABENTO_CLEAN_DIR)
        databento = pd.read_parquet(db_file) if db_file.exists() else None
        combined, summary = splice(datastream, databento)
        combined.to_parquet(clean_path(commodity.ticker, CLEAN_DIR), index=False)
        rows.append({"commodity": commodity.commodity, "ticker": commodity.ticker, **summary})
    table = pd.DataFrame(rows)
    table.to_csv(SOURCES_FILE, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
