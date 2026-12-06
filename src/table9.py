"""Table 9 (2017 manuscript Table 9; JF Table III): BM factors vs benchmark models.

Factors (all equal-weighted, rebalanced monthly; labelled by holding month):

* ``bm_nb`` / ``bm_spr``: nearby / spreading High4-minus-Low4 return, BM sort
* ``basis_nb``:           nearby High4-minus-Low4 return, basis sort
* ``basis_spr_high4``:    spreading return of the High4 basis portfolio
* ``basis_spr_low4``:     spreading return of the Low4 basis portfolio
* ``mom_nb``:             nearby High4-minus-Low4 return, momentum sort
* ``avg_nb``:             equal-weighted nearby return of all commodities

The portfolio rules are the shared ones (``portfolio_sorts``): fixed High4/Mid/Low4
sorts on information at t, alphabetical tie-breaks, a common signal universe, and a
portfolio-month is missing if any preselected member's outcome is missing (no
reweighting after observing outcomes). With the shared signals, the BM, basis and
momentum factors equal the Table 5 High4-Low4 series in every month
(``replication/cross_checks.csv``).

Panel A: annualized summary statistics and correlations of the factors.
Panel B: time-series spanning regressions of the basis-momentum nearby and
spreading factors on the factors of

* Szymanowska et al. (2014): basis_nb, basis_spr_high4, basis_spr_low4
* Bakshi, Gao and Rossi (2017): basis_nb, avg_nb, mom_nb

with Newey-West(1) t statistics, plus a joint test that both alphas are zero:
the classic Gibbons-Ross-Shanken F test and a heteroskedasticity- and
autocorrelation-robust Wald test (the JF version states its GRS inference is
robust to conditional heteroskedasticity).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from analysis_config import N_EXTREME, NW_LAGS
from build_futures_returns import next_month_returns
from portfolio_sorts import portfolio_mean, sort_members

# ---------------------------------------------------------------------------
# Factors
# ---------------------------------------------------------------------------

SIGNALS = {"basis_momentum": "bm", "basis": "basis", "momentum": "mom"}
FACTORS = ["bm_nb", "bm_spr", "basis_nb", "basis_spr_high4", "basis_spr_low4",
           "mom_nb", "avg_nb"]


def factor_returns(characteristics, n=N_EXTREME):
    """Return (monthly factor frame, membership frame) from the characteristic panel."""
    records, memberships = [], []
    for month, group in characteristics.groupby("month"):
        universe = group.dropna(subset=list(SIGNALS))
        values = group.set_index("commodity")
        row = {"month": month, "holding_month": month + 1,
               "n_sort_universe": len(universe)}
        # Market factor: every commodity with an observable next-month return.
        row["avg_nb"] = values.ret_nb.mean() if values.ret_nb.notna().any() else np.nan
        sorts = {signal: sort_members(universe, signal, n) for signal in SIGNALS}
        if any(members is None for members in sorts.values()):
            continue
        for signal, prefix in SIGNALS.items():
            members = sorts[signal]
            for side in ["High4", "Low4"]:
                memberships.extend(
                    {"month": month, "signal": signal, "side": side, "commodity": c}
                    for c in members[side]
                )
            hi_nb = portfolio_mean(values.ret_nb, members["High4"])
            lo_nb = portfolio_mean(values.ret_nb, members["Low4"])
            hi_spr = portfolio_mean(values.ret_spr, members["High4"])
            lo_spr = portfolio_mean(values.ret_spr, members["Low4"])
            row[f"{prefix}_nb"] = hi_nb - lo_nb
            if prefix == "bm":
                row["bm_spr"] = hi_spr - lo_spr
            if prefix == "basis":
                row["basis_spr_high4"] = hi_spr
                row["basis_spr_low4"] = lo_spr
        records.append(row)
    factors = pd.DataFrame(records)
    columns = ["month", "holding_month", "n_sort_universe", *FACTORS]
    return factors.reindex(columns=columns), pd.DataFrame(memberships)


def factor_inputs(signals, returns):
    """Signals at t beside next-month nearby and spreading returns, by commodity-month."""
    frame = signals[["commodity", "month", "basis", "momentum", "basis_momentum"]].merge(
        next_month_returns(returns), on=["commodity", "month"], how="left", validate="one_to_one")
    frame["holding_month"] = frame.month + 1
    return frame


# ---------------------------------------------------------------------------
# Spanning tests
# ---------------------------------------------------------------------------

MODELS = {
    "Szymanowska et al. (2014)": ["basis_nb", "basis_spr_high4", "basis_spr_low4"],
    "Bakshi, Gao and Rossi (2017)": ["basis_nb", "avg_nb", "mom_nb"],
}
TEST_ASSETS = ["bm_nb", "bm_spr"]
SUMMARY_ORDER = ["bm_nb", "basis_nb", "avg_nb", "mom_nb", "bm_spr",
                 "basis_spr_high4", "basis_spr_low4"]


def summary_statistics(factors, columns=SUMMARY_ORDER):
    """Panel A: annualized mean and SD (%), skewness, raw kurtosis, AR(1), correlations."""
    rows = []
    for name in columns:
        x = factors[name].dropna()
        rows.append({
            "factor": name,
            "n_months": len(x),
            "avg_ret": 1200 * x.mean(),
            "std": 100 * np.sqrt(12) * x.std(ddof=1),
            "skew": stats.skew(x, bias=False),
            "kurt": stats.kurtosis(x, fisher=False, bias=False),
            "ar1": x.autocorr(1),
        })
    summary = pd.DataFrame(rows).set_index("factor")
    correlations = factors[columns].corr()
    return summary, correlations


def newey_west_ols(y, X, lags=NW_LAGS):
    """OLS with a constant and Newey-West (Bartlett) HAC covariance."""
    fit = sm.OLS(y, sm.add_constant(X)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    return fit


def grs_test(alphas, residuals, factors):
    """Gibbons, Ross and Shanken (1989) F test of H0: all alphas = 0.

    alphas: (N,), residuals: (T, N), factors: (T, K). Uses MLE covariances.
    """
    T, N = residuals.shape
    K = factors.shape[1]
    sigma = residuals.T @ residuals / T
    mu = factors.mean(axis=0)
    omega = np.cov(factors, rowvar=False, bias=True).reshape(K, K)
    quad = alphas @ np.linalg.solve(sigma, alphas)
    sharpe = mu @ np.linalg.solve(omega, mu)
    f_stat = (T - N - K) / N * quad / (1 + sharpe)
    return float(f_stat), float(stats.f.sf(f_stat, N, T - N - K))


def robust_wald_test(y, X, lags=NW_LAGS):
    """Joint HAC Wald test that all intercepts are zero across N equations.

    The N equations share regressors Z = [1, X]. Stack moments g_t = e_t (x) z_t,
    estimate their long-run covariance with Bartlett weights, and form the
    sandwich covariance of the stacked OLS coefficients. W ~ chi2(N) under H0.
    """
    T, N = y.shape
    Z = np.column_stack([np.ones(T), X])
    p = Z.shape[1]
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]  # (p, N)
    errors = y - Z @ beta
    moments = np.einsum("tn,tp->tnp", errors, Z).reshape(T, N * p)
    S = moments.T @ moments / T
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = moments[lag:].T @ moments[:-lag] / T
        S += weight * (gamma + gamma.T)
    bread = np.kron(np.eye(N), np.linalg.inv(Z.T @ Z / T))
    covariance = bread @ S @ bread / T
    index = [n * p for n in range(N)]  # intercept position in each equation
    alpha = beta[0]
    wald = float(alpha @ np.linalg.solve(covariance[np.ix_(index, index)], alpha))
    return wald, float(stats.chi2.sf(wald, N))


def spanning_tests(factors):
    """Panel B: one row per (benchmark model, BM factor), plus joint-test statistics."""
    rows, joint = [], []
    for model, regressors in MODELS.items():
        sample = factors.dropna(subset=[*TEST_ASSETS, *regressors])
        X = sample[regressors].to_numpy(dtype=float)
        Y = sample[TEST_ASSETS].to_numpy(dtype=float)
        alphas, residuals = [], []
        for j, asset in enumerate(TEST_ASSETS):
            fit = newey_west_ols(Y[:, j], X)
            alphas.append(fit.params[0])
            residuals.append(fit.resid)
            row = {
                "model": model,
                "test_asset": asset,
                "alpha": 1200 * fit.params[0],  # annualized, percent
                "t_alpha": fit.tvalues[0],
                "r2": fit.rsquared,
                "n_months": int(fit.nobs),
                "first_holding_month": str(sample.holding_month.min()),
                "last_holding_month": str(sample.holding_month.max()),
            }
            for k, name in enumerate(regressors, start=1):
                row[f"beta_{name}"] = fit.params[k]
                row[f"t_{name}"] = fit.tvalues[k]
            rows.append(row)
        grs_f, grs_p = grs_test(np.array(alphas), np.column_stack(residuals), X)
        wald, wald_p = robust_wald_test(Y, X)
        joint.append({"model": model, "grs_f": grs_f, "grs_p": grs_p,
                      "hac_wald": wald, "hac_wald_p": wald_p, "n_months": len(sample)})
    return pd.DataFrame(rows), pd.DataFrame(joint)


def stars(t):
    """Two-sided normal significance stars at 10/5/1 percent, as in the paper's betas."""
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def display_panel_b(spanning, joint):
    """Paper layout: alpha (t), starred betas, R2; GRS beside each model block."""
    rows = []
    for model, regressors in MODELS.items():
        block = spanning.loc[spanning.model.eq(model)]
        j = joint.loc[joint.model.eq(model)].iloc[0]
        for i, r in enumerate(block.itertuples()):
            row = {"Benchmark": model if i == 0 else "", "Factor": r.test_asset,
                   "alpha (% ann.)": f"{r.alpha:.2f}", "(t)": f"({r.t_alpha:.2f})"}
            for name in regressors:
                row[f"beta {name}"] = f"{getattr(r, f'beta_{name}'):.2f}{stars(getattr(r, f't_{name}'))}"
            row["R2"] = f"{r.r2:.2f}"
            row["Joint test"] = (f"GRS F={j.grs_f:.2f}" if i == 0
                                 else f"p={j.grs_p:.2e}; HAC Wald p={j.hac_wald_p:.2e}")
            rows.append(row)
    return pd.DataFrame(rows).fillna("")
