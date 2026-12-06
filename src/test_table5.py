"""Tests for Table 5 (spot/roll decomposition), on hand-built data.

The real-data identity check reads the components written by ``doit table5``
and skips when they are missing.
"""

import numpy as np
import pandas as pd
import pytest

from analysis_config import TABLE5_DATA_DIR as DATA_DIR
from table5 import decomposition, table5_series
from test_portfolio_sorts import cross_section


def roll_fixture(same=False):
    jan, feb = pd.Period("2020-01"), pd.Period("2020-02")
    panel = pd.DataFrame(
        {
            "commodity": ["A", "A"],
            "month": [jan, feb],
            "nearby_rank": [1, 1],
            "futcode": ["OLD", "OLD" if same else "NEW"],
            "contract_month": [
                pd.Period("2020-05" if same else "2020-04"),
                pd.Period("2020-05"),
            ],
            "lasttrddate": pd.to_datetime(
                ["2020-05-20" if same else "2020-04-20", "2020-05-20"]
            ),
            "date_": pd.to_datetime(["2020-01-31", "2020-02-28"]),
            "settlement": [100.0, 100.0],
        }
    )
    raw = pd.DataFrame(
        {
            "futcode": ["OLD", "OLD", "NEW"],
            "date_": pd.to_datetime(["2020-01-31", "2020-02-28", "2020-02-28"]),
            "settlement": [100.0, 102.0, 100.0],
        }
    )
    returns = panel[["month", "nearby_rank"]].assign(monthly_return=[0.02, 0.03])
    return raw, panel, returns


def test_roll_prices_old_and_new_on_same_day():
    result = decomposition(*roll_fixture()).iloc[-1]
    assert result.roll_return == pytest.approx(0.02)
    assert result.spot_return == pytest.approx(1.03 / 1.02 - 1)
    assert result.monthly_return == pytest.approx(
        result.spot_return + result.roll_return + result.cross_term
    )


def test_nonroll_month_is_zero():
    result = decomposition(*roll_fixture(same=True)).iloc[-1]
    assert result.roll_return == 0
    assert result.spot_return == pytest.approx(0.03)


def test_missing_old_quote_is_not_zero_roll():
    raw, panel, ret = roll_fixture()
    result = decomposition(raw.iloc[[0, 2]], panel, ret).iloc[-1]
    assert pd.isna(result.roll_return)
    assert result.roll_status == "missing_old_price"


def test_unexpected_change_is_flagged_not_treated_as_paper_roll():
    raw, panel, ret = roll_fixture()
    panel.loc[0, "contract_month"] = pd.Period("2020-06")
    panel.loc[0, "lasttrddate"] = pd.Timestamp("2020-06-20")
    result = decomposition(raw, panel, ret).iloc[-1]
    assert result.roll_status == "unexpected_contract_change"
    assert pd.isna(result.roll_return)


def test_energy_roll_on_expiry_month_is_a_paper_roll():
    """An energy contract delivers in t+3 but expires in t+2: a regular roll."""
    raw, panel, ret = roll_fixture()
    panel.loc[0, "contract_month"] = pd.Period("2020-05")
    panel.loc[0, "lasttrddate"] = pd.Timestamp("2020-04-21")
    result = decomposition(raw, panel, ret).iloc[-1]
    assert result.roll_status == "ok"
    assert result.roll_return == pytest.approx(0.02)


def test_table5_decomposes_before_averaging_and_preserves_product():
    signals, _ = cross_section()
    components = signals[["commodity", "month"]].copy()
    components["monthly_return"] = np.linspace(-0.02, 0.05, len(signals))
    components["roll_return"] = np.linspace(-0.01, 0.03, len(signals))
    components["spot_return"] = (1 + components.monthly_return) / (
        1 + components.roll_return
    ) - 1
    components["cross_term"] = components.spot_return * components.roll_return
    series, _ = table5_series(signals, components)
    hl = (
        series.query("signal=='bm12' and portfolio=='High4-Low4'")
        .set_index("metric")
        .value
    )
    assert hl.futures == pytest.approx(hl.spot + hl.roll + hl.cross_term, abs=1e-12)
    expected_spot = (
        components.spot_return.iloc[-4:].mean() - components.spot_return.iloc[:4].mean()
    )
    assert hl.spot == pytest.approx(expected_spot)
    assert hl.spot != pytest.approx((1 + hl.futures) / (1 + hl.roll) - 1, abs=1e-7)
    # Missing outcomes invalidate the whole signal-month; they do not change sorting.
    components.loc[0, "spot_return"] = np.nan
    incomplete, _ = table5_series(signals, components)
    assert incomplete.value.isna().all()



def test_local_real_data_identities_when_cache_exists():
    """Real-data validation skips clean CI; synthetic economic tests always run."""
    path = DATA_DIR / "components.parquet"
    if not path.exists():
        pytest.skip("WRDS local cache unavailable")
    comp = pd.read_parquet(path).dropna(
        subset=["monthly_return", "spot_return", "roll_return"]
    )
    assert len(comp) > 0
    np.testing.assert_allclose(
        comp.monthly_return,
        comp.spot_return + comp.roll_return + comp.cross_term,
        atol=1e-12,
        rtol=0,
    )
    assert comp.loc[~comp.is_roll, "roll_return"].eq(0).all()
