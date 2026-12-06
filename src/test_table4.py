"""Tests for Table 4 (farther-maturity basis-momentum sorts), on hand-built data."""

import numpy as np
import pandas as pd
import pytest

from table4 import overlap_count, table4_series
from test_portfolio_sorts import cross_section


def test_table4_two_layers_of_long_short():
    signals, ret = cross_section()
    series, _ = table4_series(signals, ret)
    selected = series.query("block=='bm12' and metric=='R2-R3'").iloc[0]
    assert selected.value == pytest.approx((9.5 - 1.5) * (0.01 / 2 - 0.01 / 3))


def test_no_reranking_when_selected_future_return_is_missing():
    signals, ret = cross_section()
    ret.loc[(ret.commodity == "C11") & (ret.nearby_rank == 2), "monthly_return"] = (
        np.nan
    )
    series, members = table4_series(signals, ret)
    assert pd.isna(series.query("block=='bm12' and metric=='R2'").iloc[0].value)
    assert "C11" in members.query("signal=='bm12' and side=='High4'").commodity.tolist()


def test_overlap_distinguishes_side_and_unsigned_membership():
    a = {"High4": [1, 2, 3, 4], "Low4": [5, 6, 7, 8]}
    b = {"High4": [5, 6, 7, 8], "Low4": [1, 2, 3, 4]}
    assert overlap_count(a, b, "same_side") == 0
    assert overlap_count(a, b, "union") == 8

