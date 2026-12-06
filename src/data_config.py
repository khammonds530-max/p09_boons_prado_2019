"""Data paths and the committed series map, for both futures sources.

One place for the locations that the pulls (``pull_datastream_futures.py``,
``pull_databento_futures.py``), the cleaning and combining steps, ``dodo.py``
and the analysis scripts share. Locations come from ``settings.config("DATA_DIR")``, so
``DATA_DIR`` in ``.env`` moves them; the data window comes from the committed
constants in ``settings.py``.

Layout under ``DATA_DIR/futures``:

- ``raw/{series_id}.parquet``: one file per Datastream series, exactly as
  pulled (the last observation of each contract in each month).
- ``source_manifest.json``: what each raw file was pulled with, its size, dates
  and SHA-256, so a stale or edited cache is detected.
- ``clean_datastream/{ticker}_futures.parquet``: Datastream only, one tidy
  contract-month file per commodity, spliced across series.
- ``coverage.csv``: one row per commodity summarizing the Datastream data.
- ``databento/settlements.parquet``, ``databento/definitions.parquet``,
  ``databento/manifest.json``: month-end settlements and contract definitions
  of the CME Group commodities from Databento (``pull_databento_futures.py``).
- ``databento/clean/{ticker}_futures.parquet``: Databento only, same schema.
- ``clean/{ticker}_futures.parquet``: the input every analysis reads:
  Datastream through its last complete month, then Databento for the CME
  commodities (``combine_futures_sources.py``); ``sources.csv`` records the
  switch month of each commodity.
- ``futures_monthly_panel.parquet``, ``futures_monthly_returns.parquet``,
  ``futures_signals.parquet``: the four-nearby panel, same-contract
  returns and signals for every commodity and month of the clean data, built
  by ``build_futures_dataset.py`` (read by the dashboard and the overview).
"""

from pathlib import Path

import pandas as pd

from settings import config

BASE_DIR = Path(config("BASE_DIR"))
MANUAL_DATA_DIR = Path(config("MANUAL_DATA_DIR"))
FUTURES_DIR = Path(config("DATA_DIR")) / "futures"
RAW_DIR = FUTURES_DIR / "raw"
CLEAN_DIR = FUTURES_DIR / "clean"
DATASTREAM_CLEAN_DIR = FUTURES_DIR / "clean_datastream"
DATABENTO_DIR = FUTURES_DIR / "databento"
DATABENTO_SETTLEMENTS_FILE = DATABENTO_DIR / "settlements.parquet"
DATABENTO_DEFINITIONS_FILE = DATABENTO_DIR / "definitions.parquet"
DATABENTO_MANIFEST_FILE = DATABENTO_DIR / "manifest.json"
DATABENTO_CLEAN_DIR = DATABENTO_DIR / "clean"
SOURCES_FILE = FUTURES_DIR / "sources.csv"
MANIFEST_FILE = FUTURES_DIR / "source_manifest.json"
COVERAGE_FILE = FUTURES_DIR / "coverage.csv"
PANEL_FILE = FUTURES_DIR / "futures_monthly_panel.parquet"
RETURNS_FILE = FUTURES_DIR / "futures_monthly_returns.parquet"
SIGNALS_FILE = FUTURES_DIR / "futures_signals.parquet"

SERIES_FILE = MANUAL_DATA_DIR / "datastream_series.csv"


def load_series_map(path=SERIES_FILE):
    """Read the committed Datastream series map, one row per series.

    ``role`` is ``use`` for series that enter the clean data and ``check`` for
    series pulled only to reconcile against (``reconcile_with``).
    ``first_delivery``/``last_delivery`` (``YYYY-MM``, inclusive, blank = open)
    bound the delivery months a ``use`` series supplies, which is how a
    commodity is spliced from a delisted contract to its successor.
    """
    series = pd.read_csv(path, dtype=str, keep_default_na=False)
    if series.series_id.duplicated().any():
        raise ValueError(f"Duplicate series_id in {path}")
    if not series.role.isin(["use", "check"]).all():
        raise ValueError(f"role must be 'use' or 'check' in {path}")
    return series


def load_universe(path=SERIES_FILE):
    """The 21 commodities and their tickers, in series-map order.

    Every commodity with a ``use`` series in the series map is in the universe,
    so the map is the single list of what the project covers.
    """
    series = load_series_map(path)
    universe = series.loc[series.role.eq("use"), ["commodity", "ticker"]]
    return universe.drop_duplicates().reset_index(drop=True)


def raw_path(series_id, raw_dir=RAW_DIR):
    """Location of one pulled series."""
    return Path(raw_dir) / f"{series_id}.parquet"


def clean_path(ticker, clean_dir=CLEAN_DIR):
    """Location of one commodity's clean contract-month file."""
    return Path(clean_dir) / f"{ticker}_futures.parquet"


def complete_month(last_date):
    """Last calendar month fully covered by data ending on ``last_date``.

    The month of ``last_date`` counts only if the data reach its last business
    day (Monday to Friday). An exchange holiday on that day makes the rule wait
    one more month, which is the safe direction.
    """
    last_date = pd.Timestamp(last_date).normalize()
    month = last_date.to_period("M")
    last_business_day = pd.offsets.BMonthEnd().rollforward(month.to_timestamp())
    return month if last_date >= last_business_day else month - 1
