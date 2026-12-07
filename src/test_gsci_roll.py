
"""Tests for the GSCI-style roll and matched-sample comparison."""

import numpy as np
import pandas as pd
import pytest

from gsci_roll import roll_weights, rolled_month_return
from run_gsci_comparison import (
    common_universe,
    compare_portfolios,
    comparison_stats,
)


def test_roll_weights():
    """The incoming weight increases by 20% on days 5–9."""
    expected = [
        0, 0, 0, 0,
        0.2, 0.4, 0.6, 0.8, 1.0,
        1.0, 1.0, 1.0,
    ]

    np.testing.assert_allclose(
        roll_weights(12), expected
    )


def test_unchanged_contract():
    """Without a contract change, returns telescope to endpoints."""
    prices = pd.DataFrame({
        1: np.linspace(100, 110, 13)
    })

    result = rolled_month_return(prices, 1, 1)

    assert result == pytest.approx(0.10)


def test_roll_uses_previous_close_weights():
    """Day-five returns precede the first 20% roll."""
    prices = pd.DataFrame({
        1: np.full(13, 100.0),
        2: np.full(13, 100.0),
    })

    # Incoming contract rises 10% on day five.
    prices.loc[5:, 2] = 110.0

    # No incoming exposure until after day five's close.
    result = rolled_month_return(prices, 1, 2)

    assert result == pytest.approx(0.0)


def test_weighted_roll_return():
    """Check a manually calculated return during the roll."""
    prices = pd.DataFrame({
        1: np.full(13, 100.0),
        2: np.full(13, 100.0),
    })

    # On day six, incoming exposure is 20%.
    prices.loc[6:, 2] = 110.0

    # Portfolio return = 0.20 * 0.10 = 0.02.
    result = rolled_month_return(prices, 1, 2)

    assert result == pytest.approx(0.02)


def test_missing_required_price():
    """Missing prices for held contracts invalidate the return."""
    prices = pd.DataFrame({
        1: np.full(13, 100.0),
        2: np.full(13, 100.0),
    })

    prices.loc[6, 1] = np.nan

    assert np.isnan(
        rolled_month_return(prices, 1, 2)
    )


def test_missing_unheld_price():
    """Missing prices outside the exposure window are harmless."""
    prices = pd.DataFrame({
        1: np.full(13, 100.0),
        2: np.full(13, 100.0),
    })

    prices.loc[:3, 2] = np.nan
    prices.loc[10:, 1] = np.nan

    assert rolled_month_return(
        prices, 1, 2
    ) == pytest.approx(0.0)


def test_common_universe():
    """Both rules use the same observable formation-month signals."""
    paper = pd.DataFrame({
        "commodity": ["A", "B", "C"],
        "month": [pd.Period("2010-02")] * 3,
        "bm12": [0.1, 0.2, 0.3],
        "basis": [0.1, 0.1, 0.1],
        "momentum": [0.2, 0.2, 0.2],
        "nearby": [np.nan, 0.1, 0.1],
    })

    gsci = paper.copy()
    gsci.loc[2, "bm12"] = np.nan

    paper_common, gsci_common = common_universe(
        paper, gsci
    )

    assert set(paper_common.commodity) == {"A", "B"}
    assert set(gsci_common.commodity) == {"A", "B"}

    # Future missing returns must not affect formation eligibility.
    assert paper_common.loc[
        paper_common.commodity.eq("A"), "nearby"
    ].isna().all()


def test_matched_holding_months():
    """Exclude a month from both rules if either metric is missing."""
    paper = pd.DataFrame({
        "holding_month": [
            "2010-03", "2010-03",
            "2010-04", "2010-04",
            "2010-05", "2010-05",
        ],
        "metric": [
            "nearby", "spreading",
            "nearby", "spreading",
            "nearby", "spreading",
        ],
        "value": [0.02, 0.01, 0.03, 0.02, 0.04, 0.03],
    })

    gsci = paper.copy()
    gsci.loc[3, "value"] = np.nan

    matched = compare_portfolios(paper, gsci)

    assert set(matched.holding_month) == {
        "2010-03", "2010-05"
    }

    assert len(matched) == 4

    stats = comparison_stats(matched)

    counts = stats.loc[
        stats.Statistic.eq("Holding months")
    ]

    assert counts["Paper roll"].eq(2).all()
    assert counts["GSCI-style roll"].eq(2).all()
