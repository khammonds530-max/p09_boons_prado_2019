
"""Tests for the GSCI-style roll and matched-sample comparison."""

import numpy as np
import pandas as pd
import pytest

from gsci_roll import (
    roll_weights,
    rolled_month_return,
    validate_trading_dates,
    clean_daily_settlements,
    build_commodity_returns,
)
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

def test_calendar_missing_trading_day():
    """An unexplained missing trading date must be detected."""
    observed = pd.to_datetime([
        "2010-03-01",
        "2010-03-02",
        "2010-03-04",
        "2010-03-05",
    ])

    missing = validate_trading_dates(
        observed,
        ticker="C",
        start="2010-03-01",
        end="2010-03-05",
    )

    assert missing.tolist() == [
        pd.Timestamp("2010-03-03")
    ]


def test_calendar_holiday_exception():
    """A missing federal holiday is an allowed exception."""
    observed = pd.to_datetime([
        "2010-01-19",
        "2010-01-20",
        "2010-01-21",
        "2010-01-22",
    ])

    missing = validate_trading_dates(
        observed,
        ticker="CL",
        start="2010-01-18",
        end="2010-01-22",
    )

    assert missing.empty


def test_daily_settlement_cleaning():
    """Clean invalid and anomalous prices without dropping dates."""
    daily = pd.DataFrame({
        "date_": pd.date_range(
            "2010-03-01", periods=10
        ),
        "futcode": [1] * 10,
        "settlement": [
            100.0, 100.0, 100.0, 100.0,
            100.0, 100.0,
            0.0, 1.0, 10000.0, 1000.0,
        ],
    })

    cleaned = clean_daily_settlements(daily)

    # Cleaning must preserve every observation date.
    assert len(cleaned) == len(daily)

    pd.testing.assert_series_equal(
        cleaned["date_"], daily["date_"]
    )

    # Zero settlement becomes missing.
    assert np.isnan(cleaned.loc[6, "settlement"])

    # Factor-of-100 errors are corrected.
    assert cleaned.loc[7, "settlement"] == pytest.approx(100)
    assert cleaned.loc[8, "settlement"] == pytest.approx(100)

    # Other off-curve prices become missing.
    assert np.isnan(cleaned.loc[9, "settlement"])


@pytest.fixture
def synthetic_commodity():
    """Three month-end selections and one holding month."""
    dates = pd.DatetimeIndex([
        pd.Timestamp("2010-01-29"),
        pd.Timestamp("2010-02-26"),
        *pd.bdate_range("2010-03-01", "2010-03-31"),
    ])

    daily = pd.DataFrame([
        {
            "date_": date,
            "futcode": code,
            "settlement": 100.0,
            "lasttrddate": pd.Timestamp("2010-12-31"),
        }
        for date in dates
        for code in [1, 2, 3]
    ])

    # Incoming contract rises 10% on the sixth holding day.
    daily.loc[
        daily["futcode"].eq(2)
        & daily["date_"].ge("2010-03-08"),
        "settlement",
    ] = 110.0

    # The next month's selected contract is a distractor.
    daily.loc[
        daily["futcode"].eq(3)
        & daily["date_"].ge("2010-03-08"),
        "settlement",
    ] = 150.0

    panel = pd.DataFrame({
        "month": pd.PeriodIndex(
            ["2010-01", "2010-02", "2010-03"],
            freq="M",
        ),
        "nearby_rank": [1, 1, 1],
        "futcode": [1, 2, 3],
        "date_": pd.to_datetime([
            "2010-01-29",
            "2010-02-26",
            "2010-03-31",
        ]),
        "settlement": [100.0, 100.0, 150.0],
    })

    baseline = pd.DataFrame({
        "month": [pd.Period("2010-02", freq="M")],
        "nearby_rank": [1],
        "monthly_return": [0.10],
    })

    return daily, panel, baseline


def test_build_commodity_returns(synthetic_commodity):
    """Verify contract selection and holding-month alignment."""
    daily, panel, baseline = synthetic_commodity

    result = build_commodity_returns(
        daily,
        panel,
        baseline,
        missing_dates=pd.DatetimeIndex([]),
    )

    assert len(result) == 1
    assert result.iloc[0]["month"] == pd.Period("2010-02")
    assert bool(result.iloc[0]["contract_changed"])

    # Original return is preserved.
    assert result.iloc[0]["paper_return"] == pytest.approx(
        0.10
    )

    # Day six uses 20% incoming exposure:
    # 0.20 * 10% = 2%.
    assert result.iloc[0]["monthly_return"] == pytest.approx(
        0.02
    )


def test_missing_date_invalidates_month(synthetic_commodity):
    """A missing trading day must not shift the roll schedule."""
    daily, panel, baseline = synthetic_commodity

    missing_date = pd.Timestamp("2010-03-03")

    # Remove the entire trading day from the daily data.
    daily = daily.loc[
        daily["date_"].ne(missing_date)
    ].copy()

    missing = validate_trading_dates(
        daily.loc[
            daily["date_"].dt.month.eq(3), "date_"
        ],
        ticker="C",
        start="2010-03-01",
        end="2010-03-31",
    )

    assert missing_date in missing

    result = build_commodity_returns(
        daily,
        panel,
        baseline,
        missing_dates=missing,
    )

    assert np.isnan(result.iloc[0]["monthly_return"])

    # The original paper-rule return remains unchanged.
    assert result.iloc[0]["paper_return"] == pytest.approx(
        0.10
    )