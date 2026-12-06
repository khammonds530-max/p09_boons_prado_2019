"""Tests for Table 1 portfolio construction and consistency."""

import numpy as np
import pandas as pd
import pytest

import table1_figure1
from analysis_config import TABLE1_FIGURE1_DIR, TABLE4_TABLE5_DIR
from table1_figure1 import portfolio_series


def test_portfolio_sorting(monkeypatch):
    """Verify sorting, equal weighting, and long-short returns."""

    combined = pd.DataFrame({
        "commodity": [f"C{i}" for i in range(10)],
        "month": [pd.Period("2000-01", freq="M")] * 10,
        "bm12": np.arange(10, dtype=float),
        "basis": np.arange(10, dtype=float),
        "momentum": np.arange(10, dtype=float),
        "nearby": np.arange(10) / 100,
        "spreading": np.arange(10) / 200,
    })

    monkeypatch.setattr(
        table1_figure1,
        "signals_and_outcomes",
        lambda returns, panel: combined.copy(),
    )

    monthly, memberships = portfolio_series(None, None)

    bm = monthly.loc[
        (monthly["signal"] == "bm12")
        & (monthly["metric"] == "nearby")
    ].set_index("portfolio")["value"]

    assert bm["Low4"] == pytest.approx(0.015)
    assert bm["Mid"] == pytest.approx(0.045)
    assert bm["High4"] == pytest.approx(0.075)
    assert bm["High4-Low4"] == pytest.approx(0.060)

    high = memberships.loc[
        (memberships["signal"] == "bm12")
        & (memberships["portfolio"] == "High4"),
        "commodity",
    ]

    assert set(high) == {"C6", "C7", "C8", "C9"}
    assert set(monthly["holding_month"]) == {"2000-02"}


def test_table1_table5_consistency():
    """Compare nearby returns on identical valid holding months."""

    table1_file = TABLE1_FIGURE1_DIR / "monthly_portfolio_returns.csv"
    t45_file = TABLE4_TABLE5_DIR / "table5_monthly.csv"

    if not table1_file.exists() or not t45_file.exists():
        pytest.skip("Run the replication pipeline first.")

    t1 = pd.read_csv(table1_file)
    t45 = pd.read_csv(t45_file)

    keys = ["holding_month", "signal", "portfolio"]

    t1 = t1.loc[
        (t1["metric"] == "nearby")
        & t1["holding_month"].between("1986-01", "2014-02"),
        keys + ["value"],
    ]

    t45 = t45.loc[
        (t45["metric"] == "futures")
        & t45["holding_month"].between("1986-01", "2014-02"),
        keys + ["value"],
    ]

    matched = t45.merge(
        t1,
        on=keys,
        how="left",
        suffixes=("_t45", "_table1"),
        indicator=True,
        validate="one_to_one",
    )

    assert not matched.empty
    assert matched["_merge"].eq("both").all()

    # Table 5 requires complete decomposition components.
    # Compare only months where Table 5 reports valid returns.
    valid = matched.dropna(subset=["value_t45"])

    assert not valid.empty
    assert valid["value_table1"].notna().all()

    np.testing.assert_allclose(
        valid["value_table1"],
        valid["value_t45"],
        atol=1e-12,
        rtol=0,
    )