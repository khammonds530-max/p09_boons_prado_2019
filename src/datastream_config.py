"""Paths and the committed series map for the WRDS Datastream futures data.

One place for the locations that the pull (``pull_datastream_futures.py``),
the cleaning step (``clean_datastream_futures.py``), ``dodo.py`` and the
analysis scripts share. Locations come from ``settings.config("DATA_DIR")``, so
``DATA_DIR`` in ``.env`` moves them; the data window comes from the committed
constants in ``settings.py``.

Layout under ``DATA_DIR/futures``:

- ``raw/{series_id}.parquet``: one file per Datastream series, exactly as
  pulled (the last observation of each contract in each month).
- ``source_manifest.json``: what each raw file was pulled with, its size, dates
  and SHA-256, so a stale or edited cache is detected.
- ``clean/{ticker}_futures.parquet``: one tidy contract-month file per
  commodity, spliced across series, in the schema the panel builders read.
- ``coverage.csv``: one row per commodity summarizing the clean data.
- ``futures_monthly_panel.parquet``, ``futures_monthly_returns.parquet``,
  ``futures_signals.parquet``: Kayla's four-nearby panel, same-contract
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
MANIFEST_FILE = FUTURES_DIR / "source_manifest.json"
COVERAGE_FILE = FUTURES_DIR / "coverage.csv"
PANEL_FILE = FUTURES_DIR / "futures_monthly_panel.parquet"
RETURNS_FILE = FUTURES_DIR / "futures_monthly_returns.parquet"
SIGNALS_FILE = FUTURES_DIR / "futures_signals.parquet"

SERIES_FILE = MANUAL_DATA_DIR / "datastream_series.csv"
UNIVERSE_FILE = MANUAL_DATA_DIR / "part4_commodities.csv"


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


def raw_path(series_id, raw_dir=RAW_DIR):
    """Location of one pulled series."""
    return Path(raw_dir) / f"{series_id}.parquet"


def clean_path(ticker, clean_dir=CLEAN_DIR):
    """Location of one commodity's clean contract-month file."""
    return Path(clean_dir) / f"{ticker}_futures.parquet"
