"""Tests for the Table 2 / Table 9 pipeline.

Synthetic tests run in CI without WRDS. Each guards a specific way the
replication could silently go wrong: look-ahead in signals, bridged gaps,
wrong fixed-effect R^2, wrong factor construction, or a mis-specified joint
test, or a report that cites a statistic the code never produced. The
real-data tests check cached data and outputs when they exist locally.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from analysis_config import SAMPLE_END, SAMPLE_START
from analysis_config import TABLE2_TABLE9_DIR as OUTPUT_DIR
from analysis_config import TABLE4_TABLE5_DATA_DIR as TABLE45_DATA_DIR
from data_config import CLEAN_DIR
from run_table2_table9 import paper_targets, within_sample
from table2_regressions import pooled_regression
from table2_table9_data import (
    build_characteristics,
    curvature_and_slope_change,
    next_month_returns,
    second_slope,
)
from table2_table9_latex import num, pclause, pval, stars
from table9_factors import factor_returns
from table9_spanning import grs_test, robust_wald_test, spanning_tests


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
    chars = build_characteristics(returns).set_index("month")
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
    a = build_characteristics(returns).set_index("month").loc[t]
    b = build_characteristics(shocked).set_index("month").loc[t]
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


def test_sample_filter_uses_realized_holding_month():
    frame = pd.DataFrame({"holding_month": pd.PeriodIndex(["1985-12", "1986-01", "2014-02", "2014-03"], freq="M")})
    assert within_sample(frame).holding_month.astype(str).tolist() == ["1986-01", "2014-02"]


def test_paper_targets_are_unique():
    targets = paper_targets()
    assert not targets.duplicated(["table", "paper_sample", "key", "statistic"]).any()


def test_real_data_shared_signals_match_table4_table5():
    """On real WRDS data, the shared signals equal the Table 4/5 except documented gap rows."""
    if not (TABLE45_DATA_DIR / "signals.parquet").exists() or not CLEAN_DIR.exists():
        pytest.skip("WRDS cache not present (credentials required)")
    from table2_table9_data import load_futures_returns

    mine = build_characteristics(load_futures_returns())
    t45 = pd.read_parquet(TABLE45_DATA_DIR / "signals.parquet")
    t45["month"] = pd.PeriodIndex(t45.month, freq="M")
    merged = mine.merge(t45, on=["commodity", "month"], suffixes=("", "_t45"))
    # The gap-row allowance is for the evaluated months. The pull now starts in
    # 1973, and the two implementations treat a hole in the 12-month window
    # differently; pre-1985 months enter no exhibit.
    window = pd.period_range(pd.Period(SAMPLE_START, "M") - 13, SAMPLE_END, freq="M")
    merged = merged[merged.month.isin(window)]
    both = merged.basis_momentum.notna() & merged.bm12.notna()
    assert np.allclose(merged.loc[both, "basis_momentum"], merged.loc[both, "bm12"], atol=1e-12, rtol=0)
    assert (merged.basis_momentum.isna() != merged.bm12.isna()).sum() <= 2


SECTION = Path(__file__).resolve().parents[1] / "reports" / "table2_table9_section.tex"
MACRO_USE = re.compile(r"\\((?:TabTwo|TabNine|Paper|Comp)[A-Za-z]+)")


def test_latex_number_formatting_is_mode_safe():
    """Minus signs and inequalities must render in text and math mode alike."""
    assert num(-0.394) == r"\ensuremath{-}0.39" and num(2.0) == "2.00" and num(np.nan) == ""
    assert pval(0.0001) == r"\ensuremath{<}0.001" and pval(0.0278) == "0.028"
    assert pclause(1e-7) == r"\ensuremath{p<0.001}" and pclause(0.979) == r"\ensuremath{p=0.979}"
    assert stars(1.0) == "" and stars(-2.0) == "$^{**}$" and stars(3.0) == "$^{***}$"


def test_report_only_cites_macros_the_code_generates():
    """Every statistic in the LaTeX section must come from findings_macros, not by hand."""
    used = set(MACRO_USE.findall(SECTION.read_text()))
    source = (Path(__file__).parent / "table2_table9_latex.py").read_text()
    generated = set(re.findall(r'"((?:TabTwo|TabNine|Paper|Comp)[A-Za-z]+)":', source))
    assert used, "section cites no generated macros"
    assert used <= generated, f"undefined in code: {sorted(used - generated)}"


def test_generated_macros_are_complete_when_outputs_exist():
    """After doit table2_table9, every cited macro is defined and none is empty or NaN."""
    path = OUTPUT_DIR / "results_macros.tex"
    if not path.exists():
        pytest.skip("run doit table2_table9 to create results_macros.tex")
    defined = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", path.read_text()))
    used = set(MACRO_USE.findall(SECTION.read_text()))
    assert used <= set(defined), f"missing: {sorted(used - set(defined))}"
    assert not [k for k, v in defined.items() if not v or "nan" in v.lower()]
