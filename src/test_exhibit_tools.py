"""Tests for the helpers every exhibit's run script shares (``exhibit_tools``)."""

import numpy as np
import pandas as pd

from exhibit_tools import num, pclause, pval, stars, within_sample


def test_sample_filter_uses_realized_holding_month():
    frame = pd.DataFrame({"holding_month": pd.PeriodIndex(["1985-12", "1986-01", "2014-02", "2014-03"], freq="M")})
    assert within_sample(frame).holding_month.astype(str).tolist() == ["1986-01", "2014-02"]


def test_sample_filter_uses_realized_not_formation_month():
    data = pd.DataFrame(
        {
            "month": ["1985-12", "2014-02"],
            "holding_month": ["1986-01", "2014-03"],
            "value": [1, 2],
        }
    )
    assert within_sample(data).value.tolist() == [1]


def test_latex_number_formatting_is_mode_safe():
    """Minus signs and inequalities must render in text and math mode alike."""
    assert num(-0.394) == r"\ensuremath{-}0.39" and num(2.0) == "2.00" and num(np.nan) == ""
    assert pval(0.0001) == r"\ensuremath{<}0.001" and pval(0.0278) == "0.028"
    assert pclause(1e-7) == r"\ensuremath{p<0.001}" and pclause(0.979) == r"\ensuremath{p=0.979}"
    assert stars(1.0) == "" and stars(-2.0) == "$^{**}$" and stars(3.0) == "$^{***}$"
