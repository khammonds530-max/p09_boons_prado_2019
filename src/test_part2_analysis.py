"""Tests for Table 1 portfolio construction and consistency."""

import numpy as np
import pandas as pd
import pytest

import part2_analysis
from part2_analysis import portfolio_series, OUTPUT_DIR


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
        part2_analysis,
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

    part2_file = OUTPUT_DIR / "monthly_portfolio_returns.csv"
    part4_file = OUTPUT_DIR.parent / "part4" / "table5_monthly.csv"

    if not part2_file.exists() or not part4_file.exists():
        pytest.skip("Run the replication pipeline first.")

    p2 = pd.read_csv(part2_file)
    p4 = pd.read_csv(part4_file)

    keys = ["holding_month", "signal", "portfolio"]

    p2 = p2.loc[
        (p2["metric"] == "nearby")
        & p2["holding_month"].between("1986-01", "2014-02"),
        keys + ["value"],
    ]

    p4 = p4.loc[
        (p4["metric"] == "futures")
        & p4["holding_month"].between("1986-01", "2014-02"),
        keys + ["value"],
    ]

    matched = p4.merge(
        p2,
        on=keys,
        how="left",
        suffixes=("_part4", "_part2"),
        indicator=True,
        validate="one_to_one",
    )

    assert not matched.empty
    assert matched["_merge"].eq("both").all()

    # Table 5 requires complete decomposition components.
    # Compare only months where Table 5 reports valid returns.
    valid = matched.dropna(subset=["value_part4"])

    assert not valid.empty
    assert valid["value_part2"].notna().all()

    np.testing.assert_allclose(
        valid["value_part2"],
        valid["value_part4"],
        atol=1e-12,
        rtol=0,
    )