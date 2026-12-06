"""Tests for the shared futures dataset and the overview built on it.

Unit tests use small hand-built frames and run in CI. The validation tests
read the files written by ``doit futures_dataset`` and ``doit table2_table9``
and skip, with a message saying what to run, when those files are missing.
"""

import numpy as np
import pandas as pd
import pytest

from analysis_config import TABLE2_TABLE9_DATA_DIR as T29_DATA_DIR
from build_commodity_overview import build_overview
from build_futures_dataset import (
    SIGNAL_COLUMNS,
    panel_and_returns,
    signals_from_returns,
)
from data_config import PANEL_FILE, RETURNS_FILE, SIGNALS_FILE

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def contracts(prices):
    """Five contracts (April to August 2021) quoted at the January and
    February 2021 month-ends; ``prices`` maps month to the five settlements."""
    rows = []
    for month, quotes in prices.items():
        date = pd.Period(month, freq="M").to_timestamp(how="end").normalize()
        for k, price in enumerate(quotes):
            expiry = pd.Period("2021-04", freq="M") + k
            rows.append({
                "futcode": int(expiry.strftime("%Y%m")),
                "contrdate": expiry.strftime("%m%y"),
                "lasttrddate": expiry.start_time + pd.Timedelta(days=14),
                "date_": date, "settlement": price,
            })
    return pd.DataFrame(rows)


def test_nonpositive_price_gives_missing_return():
    """A contract quoted at or below zero has no simple return."""
    # April 2021 is January's first eligible contract, quoted at -1 in January
    # and 5 in February; without the rule its return would be 5 / -1 - 1 = -6.
    raw = contracts({"2021-01": [-1.0, 10, 10, 10, 10], "2021-02": [5.0, 11, 11, 11, 11]})
    _, returns = panel_and_returns(raw, "X", "X")
    january = returns[returns.month.astype(str).eq("2021-01")].set_index("nearby_rank")
    assert np.isnan(january.loc[1, "monthly_return"])
    assert january.loc[2, "monthly_return"] == pytest.approx(0.10)
    assert {"month_matched", "month_date"}.isdisjoint(returns.columns)


def test_signals_keep_months_without_momentum():
    """Basis exists from the first month; momentum needs 12 months of returns."""
    months = pd.period_range("2020-01", periods=14, freq="M").astype(str)
    returns = pd.DataFrame([
        {"commodity": "X", "month": m, "nearby_rank": r, "settlement": 100.0 + r,
         "monthly_return": 0.01}
        for m in months for r in [1, 2, 3, 4]
    ])
    signals = signals_from_returns(returns)
    assert len(signals) == len(months)
    assert signals.basis.notna().all()
    assert signals.momentum.isna().sum() >= 11


def test_basis_momentum_does_not_bridge_a_missing_row():
    """A missing second-nearby row leaves BM missing for the next 12 months.

    Rough Rice has no second-nearby row in 1986-11; counting rows instead of
    calendar months used to fill the window with an older return.
    """
    months = pd.period_range("2019-01", periods=38, freq="M").astype(str)
    returns = pd.DataFrame([
        {"commodity": "X", "month": m, "nearby_rank": r, "settlement": 100.0 + r,
         "monthly_return": 0.01 * r}
        for m in months for r in [1, 2] if not (m == "2020-06" and r == 2)
    ])
    signals = signals_from_returns(returns).set_index("month")
    window = [str(p) for p in pd.period_range("2020-07", "2021-06", freq="M")]
    assert signals.loc[window, "basis_momentum"].isna().all()
    assert signals.loc[window, "momentum"].notna().all()
    assert signals.loc["2021-07", "basis_momentum"] == pytest.approx(1.01**12 - 1.02**12)


def test_overview_stops_at_sample_end():
    """Months after the sample end do not enter the overview."""
    returns = pd.DataFrame([
        {"commodity": "Corn", "month": m, "nearby_rank": r, "monthly_return": ret}
        for m, ret in [("2014-01", 0.01), ("2014-02", 0.03), ("2014-03", 0.50)]
        for r in [1, 2]
    ])
    row = build_overview(returns, sample_end=pd.Period("2014-02", freq="M")).iloc[0]
    assert row["Months"] == 2
    assert row["Mean Nearby Return (%)"] == pytest.approx(2.0)
    assert row["Exchange"] == "CBOT"


# ---------------------------------------------------------------------------
# Validation tests (need the built data)
# ---------------------------------------------------------------------------

HAVE_DATASET = all(path.exists() for path in [PANEL_FILE, RETURNS_FILE, SIGNALS_FILE])
needs_dataset = pytest.mark.skipif(
    not HAVE_DATASET, reason="needs the futures dataset: run `doit futures_dataset`")
CHARACTERISTICS = T29_DATA_DIR / "characteristics.parquet"


@needs_dataset
def test_dataset_keys_are_unique_and_cover_21_commodities():
    """One row per commodity-month(-rank), for the whole committed universe."""
    panel, returns = pd.read_parquet(PANEL_FILE), pd.read_parquet(RETURNS_FILE)
    signals = pd.read_parquet(SIGNALS_FILE)
    assert not panel.duplicated(["commodity", "month", "nearby_rank"]).any()
    assert not returns.duplicated(["commodity", "month", "nearby_rank"]).any()
    assert not signals.duplicated(["commodity", "month"]).any()
    assert panel.commodity.nunique() == signals.commodity.nunique() == 21


@needs_dataset
@pytest.mark.skipif(not CHARACTERISTICS.exists(), reason="run `doit table2_table9`")
def test_dataset_signals_equal_regression_characteristics():
    """The dashboard's signals are the ones the regressions use.

    Tolerance (fixed in advance): identical to 1e-12 on every commodity-month
    where both files have a value, and no month missing from the dataset.
    """
    ours = pd.read_parquet(SIGNALS_FILE).set_index(["commodity", "month"])
    theirs = pd.read_parquet(CHARACTERISTICS).set_index(["commodity", "month"])
    assert theirs.index.difference(ours.index).empty
    both = ours[SIGNAL_COLUMNS].join(theirs[SIGNAL_COLUMNS], rsuffix="_reg", how="inner")
    for column in SIGNAL_COLUMNS:
        pair = both[[column, f"{column}_reg"]].dropna()
        assert len(pair) > 0
        np.testing.assert_allclose(pair[column], pair[f"{column}_reg"], rtol=0, atol=1e-12)
        assert both[column].isna().equals(both[f"{column}_reg"].isna())
