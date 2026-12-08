"""Tests for Table 1 portfolio construction and consistency."""

import numpy as np
import pandas as pd
import pytest
import table1

import table1
from analysis_config import TABLE1_DIR, TABLE5_DIR
from table1 import portfolio_series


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
        table1,
        "signals_and_outcomes",
        lambda signals, returns: combined.copy(),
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

    table1_file = TABLE1_DIR / "monthly_portfolio_returns.csv"
    t45_file = TABLE5_DIR / "table5_monthly.csv"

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
    
def _regression_cross_section():
    """Ten eligible commodities and one excluded for missing momentum."""
    data = pd.DataFrame({
        "commodity": [f"C{i}" for i in range(11)],
        "month": pd.Period("2010-01", freq="M"),
        "bm12": np.arange(11) / 100,
        "basis": np.arange(11) / 100,
        "momentum": np.arange(11) / 100,
        "nearby": np.arange(11) / 100,
        "spreading": np.arange(11) / 200,
    })

    data.loc[10, "momentum"] = np.nan
    return data


def test_hand_built_sort():
    """Check all three sorts, their common universe and both return measures."""
    monthly, members = table1.portfolios_from_combined(
        _regression_cross_section()
    )

    for signal in table1.SIGNALS:
        rows = monthly.loc[monthly.signal.eq(signal)]

        nearby = rows.loc[
            rows.metric.eq("nearby")
        ].set_index("portfolio")["value"]

        assert nearby["High4"] == pytest.approx(0.075)
        assert nearby["Low4"] == pytest.approx(0.015)
        assert nearby["Mid"] == pytest.approx(0.045)
        assert nearby["High4-Low4"] == pytest.approx(0.06)

        spread = rows.loc[
            rows.metric.eq("spreading")
        ].set_index("portfolio")["value"]

        assert spread["High4-Low4"] == pytest.approx(0.03)

        high = members.loc[
            members.signal.eq(signal)
            & members.portfolio.eq("High4"),
            "commodity",
        ]

        assert set(high) == {"C6", "C7", "C8", "C9"}

    assert "C10" not in members.commodity.values
    assert monthly.holding_month.eq("2010-02").all()


def test_consistency_with_table5():
    """Check Table 1 and Table 5 across changing synthetic rankings."""
    from table5 import table5_series

    data = _regression_cross_section()

    # Second formation month with reversed BM rankings
    # and a different return profile.
    second = data.copy()
    second["month"] += 1
    second["bm12"] = -second["bm12"]
    second["nearby"] *= 2

    data = pd.concat([data, second], ignore_index=True)

    monthly, _ = table1.portfolios_from_combined(data)

    signals = data[
        ["commodity", "month", "bm12", "basis", "momentum"]
    ]

    components = data[
        ["commodity", "month", "nearby"]
    ].rename(columns={"nearby": "monthly_return"})

    components["spot_return"] = components["monthly_return"]
    components["roll_return"] = 0.0
    components["cross_term"] = 0.0

    table5_monthly, _ = table5_series(signals, components)

    a = monthly.loc[
        monthly.signal.eq("bm12")
        & monthly.metric.eq("nearby")
        & monthly.portfolio.eq("High4-Low4")
    ].set_index("holding_month")["value"].sort_index()

    b = table5_monthly.loc[
        table5_monthly.signal.eq("bm12")
        & table5_monthly.metric.eq("futures")
        & table5_monthly.portfolio.eq("High4-Low4")
    ].set_index("holding_month")["value"].sort_index()

    assert list(a.index) == ["2010-02", "2010-03"]

    np.testing.assert_allclose(
        a.to_numpy(),
        [0.06, -0.12],
        atol=1e-12,
        rtol=0,
    )

    pd.testing.assert_series_equal(
        a, b, atol=1e-12, rtol=0
    )