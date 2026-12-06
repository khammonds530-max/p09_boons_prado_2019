"""Tests for the portfolio rules every exhibit shares (``portfolio_sorts``)."""

import numpy as np
import pandas as pd
import pytest

from portfolio_sorts import portfolio_mean, sort_members, summary_stats


def cross_section(n=12):
    month = pd.Period("2020-01")
    signals = pd.DataFrame(
        [
            {
                "commodity": f"C{i:02}",
                "month": month,
                "bm12": i,
                "bm23": i,
                "bm34": -i,
                "basis": i,
                "momentum": i,
            }
            for i in range(n)
        ]
    )
    returns = pd.DataFrame(
        [
            {
                "commodity": f"C{i:02}",
                "month": month,
                "nearby_rank": rank,
                "monthly_return": i * 0.01 / rank,
            }
            for i in range(n)
            for rank in range(1, 5)
        ]
    )
    return signals, returns


def test_sort_is_across_commodities_and_has_four_each():
    signals, _ = cross_section()
    result = sort_members(signals, "bm12")
    assert result["High4"] == ["C08", "C09", "C10", "C11"]
    assert result["Low4"] == ["C00", "C01", "C02", "C03"]
    assert not set(result["High4"]) & set(result["Low4"])


def test_summary_units_and_iid_t():
    x = pd.Series([0.01, 0.02, 0.03])
    result = summary_stats(x)
    assert result["avg_ret"] == pytest.approx(24.0)
    assert result["t_stat"] == pytest.approx(0.02 / (0.01 / np.sqrt(3)))
    assert result["sharpe"] == pytest.approx(np.sqrt(12) * 2)


def test_missing_selected_member_does_not_reweight_remaining_assets():
    assert pd.isna(portfolio_mean(pd.Series({"A": 0.01, "B": np.nan}), ["A", "B"]))

