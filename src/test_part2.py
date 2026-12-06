"""Regression tests for the Table 1 sorts and Figure 1 gap handling."""

import numpy as np
import pandas as pd
import pytest

import part2_analysis as p2
from part4_analysis import table5_series


def synthetic_data():
    """Ten eligible commodities, plus one missing momentum observation."""
    frame = pd.DataFrame({
        "commodity": [f"C{i}" for i in range(11)],
        "month": pd.Period("2010-01", freq="M"),
        "bm12": np.arange(11) / 100,
        "basis": np.arange(11) / 100,
        "momentum": np.arange(11) / 100,
        "nearby": np.arange(11) / 100,
        "spreading": np.arange(11) / 200,
    })
    frame.loc[10, "momentum"] = np.nan
    return frame


def test_hand_built_sort(monkeypatch):
    data = synthetic_data()
    monkeypatch.setattr(p2, "signals_and_outcomes",
                        lambda returns, panel: data.copy())
    monthly, members = p2.portfolio_series(None, None)
    for signal in p2.SIGNALS:
        series = monthly.loc[
            (monthly["signal"] == signal) & (monthly["metric"] == "nearby")
        ].set_index("portfolio")["value"]
        assert series["High4"] == pytest.approx(0.075)
        assert series["Low4"] == pytest.approx(0.015)
        assert series["Mid"] == pytest.approx(0.045)
        assert series["High4-Low4"] == pytest.approx(0.06)
        spread = monthly.loc[
            (monthly["signal"] == signal)
            & (monthly["metric"] == "spreading")
            & (monthly["portfolio"] == "High4-Low4"), "value"
        ].iloc[0]
        assert spread == pytest.approx(0.03)
        high = members.loc[
            (members["signal"] == signal) & (members["portfolio"] == "High4"),
            "commodity"
        ]
        assert set(high) == {"C6", "C7", "C8", "C9"}
    assert "C10" not in members["commodity"].values
    assert monthly["holding_month"].eq("2010-02").all()


def test_consistency_with_table5(monkeypatch):
    data = synthetic_data()
    # A second formation month with a different ranking and return profile.
    second = data.copy()
    second["month"] += 1
    second["bm12"] = -second["bm12"]
    second["nearby"] *= 2
    data = pd.concat([data, second], ignore_index=True)
    monkeypatch.setattr(p2, "signals_and_outcomes",
                        lambda returns, panel: data.copy())
    monthly, _ = p2.portfolio_series(None, None)
    signals = data[["commodity", "month", "bm12", "basis", "momentum"]]
    components = data[["commodity", "month", "nearby"]].rename(
        columns={"nearby": "monthly_return"}
    )
    components["spot_return"] = components["monthly_return"]
    components["roll_return"] = 0.0
    components["cross_term"] = 0.0
    table5, _ = table5_series(signals, components)
    a = monthly.loc[
        (monthly["signal"] == "bm12") & (monthly["metric"] == "nearby")
        & (monthly["portfolio"] == "High4-Low4")
    ].set_index("holding_month")["value"].sort_index()
    b = table5.loc[
        (table5["signal"] == "bm12") & (table5["metric"] == "futures")
        & (table5["portfolio"] == "High4-Low4")
    ].set_index("holding_month")["value"].sort_index()
    assert len(a) == len(b) == 2
    pd.testing.assert_series_equal(a, b, atol=1e-12, rtol=0)


def test_cumulative_log_returns_preserve_gaps_and_basis_sign():
    monthly = pd.DataFrame([
        {"holding_month": month, "signal": signal, "metric": "nearby",
         "portfolio": "High4-Low4", "value": value}
        for month, values in [
            ("2010-01", [0.10, -0.05, 0.02]),
            ("2010-02", [0.20, np.nan, 0.03]),
            # March is missing altogether.
            ("2010-04", [0.30, -0.10, -0.01]),
        ]
        for signal, value in zip(p2.SIGNALS, values)
    ])
    original = monthly.copy(deep=True)
    cumulative, missing = p2.cumulative_log_returns(
        monthly, "nearby", "2010-01", "2010-04"
    )
    assert list(missing.astype(str)) == ["2010-02", "2010-03"]
    assert cumulative.loc["2010-02":"2010-03"].isna().all().all()
    np.testing.assert_allclose(
        cumulative.loc["2010-04"].to_numpy(),
        np.log1p([0.10, 0.05, 0.02]) + np.log1p([0.30, 0.10, -0.01]),
    )
    pd.testing.assert_frame_equal(monthly, original)
