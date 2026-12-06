"""Table 2 (JF Table II; 2017 manuscript Table 3): pooled predictive regressions.

    R_{i,t+1} = lambda' C_{i,t} + a_{t+1} + mu_i + e_{i,t+1}         (Equation 5)

estimated by OLS with explicit time and commodity dummies, so the reported R^2
is the LSDV R^2 the paper reports (about 0.18 once time dummies enter).
Standard errors are clustered by month, as in the paper (footnote 10).
Returns are in percent per month and characteristics in decimals.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from table2_table9_config import RETURN_SCALE

# (model label, regressors, time FE, commodity FE) -- the paper's columns (1)-(7).
MODELS = [
    ("(1)", ["basis_momentum"], False, False),
    ("(2)", ["basis_momentum"], True, False),
    ("(3)", ["basis_momentum"], False, True),
    ("(4)", ["basis_momentum"], True, True),
    ("(5)", ["basis"], True, True),
    ("(6)", ["momentum"], True, True),
    ("(7)", ["basis_momentum", "basis", "momentum"], True, True),
]
# Panel C decompositions, both with time and commodity fixed effects.
DECOMPOSITIONS = [
    ("momentum split", ["momentum", "momentum_t2"]),
    ("curvature split", ["curv", "dslope"]),
]
OUTCOMES = {"nearby": "ret_nb", "spreading": "ret_spr"}


def pooled_regression(data, outcome, regressors, time_fe, commodity_fe):
    """OLS of percent returns on characteristics with optional FE; SEs clustered by month.

    Returns a dict of coefficient, t statistic and the estimation metadata.
    """
    sample = data.dropna(subset=[outcome, *regressors]).copy()
    if sample.empty:
        raise ValueError(f"No complete observations for {outcome} on {regressors}")
    y = sample[outcome].to_numpy(dtype=float) * RETURN_SCALE
    parts = [sample[regressors].astype(float)]
    if time_fe:
        parts.append(pd.get_dummies(sample.month.astype(str), prefix="t",
                                    drop_first=False, dtype=float))
    if commodity_fe:
        parts.append(pd.get_dummies(sample.commodity, prefix="c",
                                    drop_first=time_fe, dtype=float))
    X = pd.concat(parts, axis=1)
    if not time_fe and not commodity_fe:
        X = sm.add_constant(X)
    elif not time_fe:
        pass  # full set of commodity dummies spans the intercept
    groups = pd.factorize(sample.month.astype(str))[0]
    fit = sm.OLS(y, X.to_numpy()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    names = list(X.columns)
    result = {
        "n_obs": int(fit.nobs),
        "n_months": int(sample.month.nunique()),
        "n_commodities": int(sample.commodity.nunique()),
        "r2": float(fit.rsquared),
        "first_holding_month": str(sample.holding_month.min()),
        "last_holding_month": str(sample.holding_month.max()),
    }
    for name in regressors:
        k = names.index(name)
        result[f"coef_{name}"] = float(fit.params[k])
        result[f"t_{name}"] = float(fit.tvalues[k])
        result[f"sd_{name}"] = float(sample[name].std())
    return result


def run_table2(data):
    """Estimate every Panel A/B model and the Panel C decompositions (long format)."""
    rows = []
    for outcome_label, outcome in OUTCOMES.items():
        specs = [(label, regs, t_fe, c_fe, "A" if outcome_label == "nearby" else "B")
                 for label, regs, t_fe, c_fe in MODELS]
        specs += [(label, regs, True, True, "C") for label, regs in DECOMPOSITIONS]
        for label, regressors, time_fe, commodity_fe, panel in specs:
            fit = pooled_regression(data, outcome, regressors, time_fe, commodity_fe)
            for name in regressors:
                rows.append({
                    "panel": panel,
                    "outcome": outcome_label,
                    "model": label,
                    "regressor": name,
                    "coef": fit[f"coef_{name}"],
                    "t_stat": fit[f"t_{name}"],
                    # Paper's economic magnitude: monthly % per 1-sd characteristic move.
                    "effect_1sd": fit[f"coef_{name}"] * fit[f"sd_{name}"],
                    "r2": fit["r2"],
                    "time_fe": time_fe,
                    "commodity_fe": commodity_fe,
                    **{k: fit[k] for k in ["n_obs", "n_months", "n_commodities",
                                           "first_holding_month", "last_holding_month"]},
                })
    return pd.DataFrame(rows)


LABELS = {"basis_momentum": "lambda_BM", "basis": "lambda_B", "momentum": "lambda_M",
          "momentum_t2": "lambda_M^T2", "curv": "lambda_Curv", "dslope": "lambda_dSlope"}


def display_table2(results):
    """Paper layout: coefficient rows with t statistics underneath; blanks = not in model."""
    blocks = []
    for panel, outcome in [("A", "nearby"), ("B", "spreading")]:
        subset = results.loc[results.panel.eq(panel)]
        models = [m for m, *_ in MODELS]
        rows = []
        for regressor in ["basis_momentum", "basis", "momentum"]:
            coef = {m: "" for m in models}
            tval = {m: "" for m in models}
            for r in subset.loc[subset.regressor.eq(regressor)].itertuples():
                coef[r.model] = f"{r.coef:.2f}"
                tval[r.model] = f"({r.t_stat:.2f})"
            rows += [{"Panel": f"{panel}: {outcome}", "Row": LABELS[regressor], **coef},
                     {"Panel": "", "Row": "(t)", **tval}]
        meta = subset.drop_duplicates("model").set_index("model")
        for key, label, fmt in [("time_fe", "Time FE", lambda v: "Yes" if v else "No"),
                                ("commodity_fe", "Commodity FE", lambda v: "Yes" if v else "No"),
                                ("r2", "R2", lambda v: f"{v:.2f}"),
                                ("n_obs", "N", lambda v: f"{int(v)}")]:
            rows.append({"Panel": "", "Row": label,
                         **{m: fmt(meta.loc[m, key]) for m in models}})
        blocks.append(pd.DataFrame(rows))
    panel_c = []
    subset = results.loc[results.panel.eq("C")]
    for label, regressors in DECOMPOSITIONS:
        for regressor in regressors:
            row = {"Decomposition": label, "Row": LABELS[regressor]}
            trow = {"Decomposition": "", "Row": "(t)"}
            for outcome in OUTCOMES:
                r = subset.loc[subset.outcome.eq(outcome) & subset.regressor.eq(regressor)].iloc[0]
                row[outcome] = f"{r.coef:.2f}"
                trow[outcome] = f"({r.t_stat:.2f})"
            panel_c += [row, trow]
        r2 = {o: f"{subset.loc[subset.outcome.eq(o) & subset.regressor.eq(regressors[0]), 'r2'].iloc[0]:.2f}"
              for o in OUTCOMES}
        panel_c.append({"Decomposition": "", "Row": "R2", **r2})
    return pd.concat(blocks, ignore_index=True), pd.DataFrame(panel_c)


def equal_coefficient_test(data, outcome):
    """Paper's Panel C claim: |lambda_M| = |lambda_M^T2| = lambda_BM cannot be rejected.

    Returns the Wald p-value for H0: lambda_M + lambda_M^T2 = 0 (opposite sign,
    equal magnitude), clustered by month, with both fixed effects.
    """
    sample = data.dropna(subset=[outcome, "momentum", "momentum_t2"]).copy()
    y = sample[outcome].to_numpy(dtype=float) * RETURN_SCALE
    X = pd.concat([
        sample[["momentum", "momentum_t2"]].astype(float),
        pd.get_dummies(sample.month.astype(str), dtype=float),
        pd.get_dummies(sample.commodity, drop_first=True, dtype=float),
    ], axis=1).to_numpy()
    groups = pd.factorize(sample.month.astype(str))[0]
    fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    restriction = np.zeros(X.shape[1])
    restriction[[0, 1]] = 1.0
    test = fit.t_test(restriction)
    return float(np.asarray(test.pvalue).squeeze())
