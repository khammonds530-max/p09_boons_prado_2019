"""Tests for Table 9 (factors and spanning tests).

Synthetic tests run in CI without WRDS: wrong factor construction, look-ahead
in memberships, reweighting after a missing outcome, or a mis-specified joint
test.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from run_table9 import paper_targets
from table9 import factor_returns, grs_test, robust_wald_test, spanning_tests


def characteristics_for_factors(n=10, months=24, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [[f"C{i:02d}" for i in range(n)], pd.period_range("2000-01", periods=months, freq="M")],
        names=["commodity", "month"]).to_frame(index=False)
    for col in ["basis_momentum", "basis", "momentum", "ret_nb", "ret_spr"]:
        idx[col] = rng.normal(size=len(idx))
    idx["holding_month"] = idx.month + 1
    return idx


def test_factor_is_high4_minus_low4_on_formation_signal():
    chars = characteristics_for_factors()
    factors, _ = factor_returns(chars)
    month = chars.month.iloc[0]
    g = chars.loc[chars.month.eq(month)].sort_values(["basis_momentum", "commodity"])
    expected = g.tail(4).ret_nb.mean() - g.head(4).ret_nb.mean()
    expected_spr = g.tail(4).ret_spr.mean() - g.head(4).ret_spr.mean()
    row = factors.set_index("month").loc[month]
    assert row.bm_nb == pytest.approx(expected)
    assert row.bm_spr == pytest.approx(expected_spr)
    assert row.avg_nb == pytest.approx(chars.loc[chars.month.eq(month)].ret_nb.mean())
    gb = chars.loc[chars.month.eq(month)].sort_values(["basis", "commodity"])
    assert row.basis_spr_high4 == pytest.approx(gb.tail(4).ret_spr.mean())
    assert row.basis_spr_low4 == pytest.approx(gb.head(4).ret_spr.mean())


def test_factor_memberships_ignore_outcomes():
    chars = characteristics_for_factors()
    shocked = chars.assign(ret_nb=chars.ret_nb * -10)
    _, a = factor_returns(chars)
    _, b = factor_returns(shocked)
    pd.testing.assert_frame_equal(a, b)


def test_missing_selected_outcome_invalidates_factor_month():
    chars = characteristics_for_factors()
    month = chars.month.iloc[0]
    top = chars.loc[chars.month.eq(month)].sort_values("basis_momentum").commodity.iloc[-1]
    chars.loc[chars.month.eq(month) & chars.commodity.eq(top), "ret_nb"] = np.nan
    factors, _ = factor_returns(chars)
    assert np.isnan(factors.set_index("month").loc[month, "bm_nb"])


def test_grs_with_one_asset_equals_classical_alpha_t_squared():
    rng = np.random.default_rng(4)
    T = 200
    X = rng.normal(0.01, 0.04, size=(T, 3))
    y = 0.003 + X @ [0.5, -0.2, 0.1] + rng.normal(0, 0.02, T)
    fit = sm.OLS(y, sm.add_constant(X)).fit()
    f_stat, _ = grs_test(np.array([fit.params[0]]), fit.resid[:, None], X)
    assert f_stat == pytest.approx(fit.tvalues[0] ** 2, rel=1e-10)


def test_robust_wald_with_one_asset_equals_hac_t_squared():
    rng = np.random.default_rng(5)
    T = 300
    X = rng.normal(size=(T, 2))
    y = 0.1 + X @ [1.0, 0.5] + rng.normal(size=T) * (1 + np.abs(X[:, 0]))
    wald, _ = robust_wald_test(y[:, None], X, lags=1)
    ref = sm.OLS(y, sm.add_constant(X)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 1, "use_correction": False})
    assert wald == pytest.approx(ref.tvalues[0] ** 2, rel=1e-8)


def test_spanning_recovers_planted_alpha_and_rejects_jointly():
    rng = np.random.default_rng(6)
    T = 400
    f = pd.DataFrame(rng.normal(0, 0.04, size=(T, 5)),
                     columns=["basis_nb", "basis_spr_high4", "basis_spr_low4", "avg_nb", "mom_nb"])
    f["bm_nb"] = 0.01 - 0.4 * f.basis_nb + rng.normal(0, 0.02, T)
    f["bm_spr"] = 0.003 + 0.3 * f.basis_spr_low4 + rng.normal(0, 0.005, T)
    f["holding_month"] = pd.period_range("1980-01", periods=T, freq="M")
    rows, joint = spanning_tests(f)
    nb = rows.loc[rows.test_asset.eq("bm_nb")]
    assert np.allclose(nb.alpha, 12.0, atol=2.0)  # 1% monthly = 12% annualized
    assert (joint.grs_p < 1e-6).all() and (joint.hac_wald_p < 1e-6).all()



def test_paper_targets_are_unique():
    targets = paper_targets()
    assert not targets.duplicated(["table", "paper_sample", "key", "statistic"]).any()
