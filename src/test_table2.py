"""Tests for Table 2 (characteristic panel and pooled regressions).

Synthetic tests run in CI without WRDS. Each guards a specific way the
replication could silently go wrong: look-ahead in signals, bridged gaps,
wrong fixed-effect R^2 or wrong clustered standard errors.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from build_futures_dataset import signals_from_returns
from build_futures_returns import next_month_returns
from run_table2 import paper_targets
from table2 import (
    build_characteristics,
    curvature_and_slope_change,
    pooled_regression,
    second_slope,
)


def characteristics(returns):
    """The Table 2 panel built from a returns frame, as ``run_table2`` does."""
    return build_characteristics(signals_from_returns(returns), returns)


def synthetic_returns(n_commodities=10, n_months=40, seed=0):
    """Shared-schema returns frame: one row per commodity-month-rank with prices."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2000-01", periods=n_months, freq="M")
    rows = []
    for i in range(n_commodities):
        for month in months:
            base = 50 + i + rng.normal()
            for rank in [1, 2, 3, 4]:
                rows.append({
                    "commodity": f"C{i:02d}", "month": month, "nearby_rank": rank,
                    "settlement": base * (1 + 0.01 * rank * (i - 4) / 4),
                    "monthly_return": rng.normal(0.005, 0.05),
                })
    return pd.DataFrame(rows)


def test_second_nearby_momentum_identity_matches_direct_compounding():
    """M^T2 = M - BM must equal prod(1+R2)-1 over the same 12 realized months."""
    returns = synthetic_returns(n_commodities=1, n_months=20)
    chars = characteristics(returns).set_index("month")
    r2 = returns.loc[returns.nearby_rank.eq(2)].set_index("month").monthly_return
    t = pd.Period("2001-03", freq="M")
    # Realized at t: returns stored at t-12 ... t-1 (each is the s -> s+1 return).
    direct = np.prod(1 + r2.loc[t - 12:t - 1]) - 1
    assert chars.loc[t, "momentum_t2"] == pytest.approx(direct, abs=1e-12)


def test_signals_do_not_use_the_return_they_predict():
    """Changing the t -> t+1 return must not change any signal dated t."""
    returns = synthetic_returns(n_commodities=1, n_months=20)
    t = pd.Period("2001-04", freq="M")
    shocked = returns.copy()
    shocked.loc[shocked.month.eq(t), "monthly_return"] += 0.5
    a = characteristics(returns).set_index("month").loc[t]
    b = characteristics(shocked).set_index("month").loc[t]
    for col in ["momentum", "basis_momentum", "momentum_t2", "curv", "dslope"]:
        assert a[col] == pytest.approx(b[col], abs=1e-12)
    assert b.ret_nb == pytest.approx(a.ret_nb + 0.5)


def test_second_slope_uses_third_over_second_price():
    returns = synthetic_returns(n_commodities=1, n_months=2)
    out = second_slope(returns).iloc[0]
    p = returns.loc[returns.month.eq(out.month)].set_index("nearby_rank").settlement
    assert out.basis_t2 == pytest.approx(p[3] / p[2] - 1)


def test_curvature_and_slope_change_follow_equations_6_and_7():
    months = pd.period_range("2000-01", periods=14, freq="M")
    slopes = pd.DataFrame({"commodity": "X", "month": months,
                           "basis": np.arange(14) * 0.01, "basis_t2": np.arange(14) * 0.03})
    out = curvature_and_slope_change(slopes).set_index("month")
    t = months[12]
    s = slice(t - 11, t - 1)
    expected_curv = (slopes.set_index("month").loc[s, "basis_t2"]
                     - slopes.set_index("month").loc[s, "basis"]).sum()
    assert out.loc[t, "curv"] == pytest.approx(expected_curv)
    assert out.loc[t, "dslope"] == pytest.approx(0.03 * 0 - 0.01 * 12)


def test_curvature_never_bridges_a_missing_month():
    months = pd.period_range("2000-01", periods=20, freq="M").delete(5)
    slopes = pd.DataFrame({"commodity": "X", "month": months,
                           "basis": 0.01, "basis_t2": 0.02})
    out = curvature_and_slope_change(slopes).set_index("month")
    # 2000-06 is missing: it sits inside Curv's 11-month window at 2001-02...
    assert np.isnan(out.loc[pd.Period("2001-02", freq="M"), "curv"])
    # ...while dSlope at 2001-02 only needs 2000-02 and 2001-02, which exist.
    assert out.loc[pd.Period("2001-02", freq="M"), "dslope"] == pytest.approx(0.01)
    # dSlope needs the lagged month itself, so t = 2001-06 (t-12 = 2000-06) is missing.
    assert np.isnan(out.loc[pd.Period("2001-06", freq="M"), "dslope"])


def test_spreading_return_is_first_minus_second_at_formation_month():
    returns = synthetic_returns(n_commodities=1, n_months=3)
    out = next_month_returns(returns).set_index("month")
    wide = returns.pivot(index="month", columns="nearby_rank", values="monthly_return")
    assert np.allclose(out.ret_spr, wide[1] - wide[2])
    assert np.allclose(out.ret_nb, wide[1])


def test_pooled_regression_recovers_slope_with_two_way_fixed_effects():
    """Large month and commodity effects correlated with X must be absorbed."""
    rng = np.random.default_rng(1)
    months = pd.period_range("1990-01", periods=120, freq="M")
    frame = pd.MultiIndex.from_product([[f"C{i}" for i in range(15)], months],
                                       names=["commodity", "month"]).to_frame(index=False)
    time_effect = frame.month.map(dict(zip(months, rng.normal(0, 0.05, len(months)))))
    unit_effect = frame.commodity.map({f"C{i}": 0.01 * i for i in range(15)})
    frame["basis_momentum"] = rng.normal(0, 0.1, len(frame)) + 2 * time_effect + unit_effect
    frame["ret_nb"] = 0.09 * frame.basis_momentum + time_effect + unit_effect \
        + rng.normal(0, 0.005, len(frame))  # slope SE ~0.12 in percent units
    frame["holding_month"] = frame.month + 1
    fit = pooled_regression(frame, "ret_nb", ["basis_momentum"], True, True)
    assert fit["coef_basis_momentum"] == pytest.approx(9.0, abs=0.3)  # percent scale
    pooled = pooled_regression(frame, "ret_nb", ["basis_momentum"], False, False)
    assert abs(pooled["coef_basis_momentum"] - 9.0) > 1.0  # omitted FE bias is real
    assert fit["r2"] > pooled["r2"]  # LSDV R^2 includes the dummies, as in the paper


def test_clustered_t_matches_statsmodels_reference():
    rng = np.random.default_rng(2)
    months = pd.period_range("1990-01", periods=60, freq="M")
    frame = pd.MultiIndex.from_product([["A", "B", "C", "D"], months],
                                       names=["commodity", "month"]).to_frame(index=False)
    shock = frame.month.map(dict(zip(months, rng.normal(0, 0.05, 60))))
    frame["basis"] = rng.normal(size=len(frame))
    frame["ret_nb"] = 0.01 * frame.basis + shock + rng.normal(0, 0.01, len(frame))
    frame["holding_month"] = frame.month + 1
    fit = pooled_regression(frame, "ret_nb", ["basis"], False, False)
    ref = sm.OLS(frame.ret_nb * 100, sm.add_constant(frame[["basis"]])).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(frame.month)[0]})
    assert fit["t_basis"] == pytest.approx(ref.tvalues["basis"])



def test_paper_targets_are_unique():
    targets = paper_targets()
    assert not targets.duplicated(["table", "paper_sample", "key", "statistic"]).any()
