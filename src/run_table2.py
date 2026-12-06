"""Build Table 2: pooled predictive regressions on basis-momentum.

Reads the shared futures signals and returns, builds the characteristic panel
and runs the regressions with ``table2``, and writes to ``TABLE2_DIR``: Panels
A-B and C (CSV, report LaTeX, HTML), unrounded statistics, the restriction
test, the paper comparison, ``results.md``, the report macros and provenance.
The characteristic panel is saved to ``TABLE2_DATA_DIR``.

Paper targets are transcribed for comparison only; they are never used to
choose filters. Differences are diagnostics, not pass/fail tests, because the
source (WRDS vs CRB) and sample (1986+ vs 1960+) differ.
"""

import json
import warnings

import numpy as np
import pandas as pd

from analysis_config import BASE_DIR, SAMPLE_END, SAMPLE_START
from analysis_config import TABLE2_DATA_DIR as TABLE2_DATA
from analysis_config import TABLE2_DIR as OUTPUT_DIR
from build_futures_dataset import load, to_parquet
from data_config import MANIFEST_FILE, RETURNS_FILE, SIGNALS_FILE, UNIVERSE_FILE
from exhibit_tools import (
    code_hashes,
    file_hash,
    macro_file,
    num,
    paper_value,
    pclause,
    pval,
    render,
    row,
    tabular,
    within_sample,
)
from table2 import (
    DECOMPOSITIONS,
    MODELS,
    OUTCOMES,
    build_characteristics,
    display_table2,
    equal_coefficient_test,
    run_table2,
)

MATH_LABELS = {
    "basis_momentum": r"$\lambda_{BM}$", "basis": r"$\lambda_{B}$", "momentum": r"$\lambda_{M}$",
    "momentum_t2": r"$\lambda_{M^{T2}}$", "curv": r"$\lambda_{Curv}$",
    "dslope": r"$\lambda_{\Delta Slope}$",
}


# ---------------------------------------------------------------------------
# Paper targets
# ---------------------------------------------------------------------------


def paper_targets():
    """Transcribed targets. 'post-1986' rows are the comparable ones for this sample.

    JF Table II (= 2017 manuscript Table 3); post-1986 only exists for model (7).
    """
    rows = []

    def add(sample, key, statistic, value):
        rows.append({"table": 2, "paper_sample": sample, "key": key,
                     "statistic": statistic, "paper_value": value})

    t2_full = {
        ("nearby", "(1)", "basis_momentum"): (10.45, 7.45), ("nearby", "(2)", "basis_momentum"): (9.55, 7.23),
        ("nearby", "(3)", "basis_momentum"): (10.25, 7.06), ("nearby", "(4)", "basis_momentum"): (9.16, 6.81),
        ("nearby", "(5)", "basis"): (-5.89, -2.16), ("nearby", "(6)", "momentum"): (1.01, 2.32),
        ("nearby", "(7)", "basis_momentum"): (9.19, 6.22), ("nearby", "(7)", "basis"): (3.47, 1.14),
        ("nearby", "(7)", "momentum"): (0.33, 0.66),
        ("spreading", "(1)", "basis_momentum"): (2.34, 6.89), ("spreading", "(2)", "basis_momentum"): (1.94, 5.63),
        ("spreading", "(3)", "basis_momentum"): (2.16, 6.30), ("spreading", "(4)", "basis_momentum"): (1.71, 4.89),
        ("spreading", "(5)", "basis"): (0.26, 0.24), ("spreading", "(6)", "momentum"): (-0.16, -1.22),
        ("spreading", "(7)", "basis_momentum"): (2.33, 6.71), ("spreading", "(7)", "basis"): (0.99, 0.89),
        ("spreading", "(7)", "momentum"): (-0.33, -2.35),
        ("nearby", "momentum split", "momentum"): (9.06, 6.65), ("nearby", "momentum split", "momentum_t2"): (-8.84, -5.93),
        ("spreading", "momentum split", "momentum"): (1.87, 5.67), ("spreading", "momentum split", "momentum_t2"): (-2.23, -6.50),
        ("nearby", "curvature split", "curv"): (6.08, 6.24), ("nearby", "curvature split", "dslope"): (8.71, 2.95),
        ("spreading", "curvature split", "curv"): (1.64, 6.07), ("spreading", "curvature split", "dslope"): (1.26, 1.61),
    }
    t2_post = {
        ("nearby", "(7)", "basis_momentum"): (8.22, 4.09), ("nearby", "(7)", "basis"): (3.64, 0.96),
        ("nearby", "(7)", "momentum"): (0.13, 0.20),
        ("spreading", "(7)", "basis_momentum"): (2.75, 5.10), ("spreading", "(7)", "basis"): (1.86, 1.21),
        ("spreading", "(7)", "momentum"): (-0.31, -2.45),
    }
    for sample, values in [("full 1960-2014", t2_full), ("post-1986", t2_post)]:
        for (outcome, model, regressor), (coef, t) in values.items():
            key = f"{outcome}|{model}|{regressor}"
            add(sample, key, "coef", coef)
            add(sample, key, "t_stat", t)
    return pd.DataFrame(rows)


def compare_targets(table2):
    """Attach reproduced values to every transcribed target."""
    target = paper_targets()
    reproduced = []
    for target_row in target.itertuples(index=False):
        outcome, model, regressor = target_row.key.split("|")
        hit = table2.loc[table2.outcome.eq(outcome) & table2.model.eq(model)
                         & table2.regressor.eq(regressor)]
        reproduced.append(hit.iloc[0][target_row.statistic] if len(hit) else np.nan)
    target["reproduced_value"] = reproduced
    target["difference"] = target.reproduced_value - target.paper_value
    target["comparison_status"] = np.where(
        target.paper_sample.eq("post-1986"),
        "comparable sample (WRDS vs CRB source); diagnostic",
        "paper full sample starts 1960; context only",
    )
    return target


# ---------------------------------------------------------------------------
# Report LaTeX
# ---------------------------------------------------------------------------


def coefficient(table2, outcome, model, regressor, stat="coef"):
    """One estimate from the long statistics frame (missing if not estimated)."""
    hit = table2.loc[table2.outcome.eq(outcome) & table2.model.eq(model)
                     & table2.regressor.eq(regressor)]
    return hit.iloc[0][stat] if len(hit) else np.nan


def latex_table2(table2):
    """Panels A and B: coefficients, clustered t statistics, FE indicators, R2, N."""
    models = [m for m, *_ in MODELS]
    body = []
    for panel, outcome, title in [("A", "nearby", "Panel A: Nearby returns"),
                                  ("B", "spreading", "Panel B: Spreading returns")]:
        if body:
            body.append(r"\addlinespace")
        body.append(rf"\multicolumn{{{len(models) + 1}}}{{l}}{{\textit{{{title}}}}} \\")
        subset = table2.loc[table2.panel.eq(panel)]
        for regressor in ["basis_momentum", "basis", "momentum"]:
            coefs = [num(coefficient(subset, outcome, m, regressor)) for m in models]
            tvals = [f"({num(coefficient(subset, outcome, m, regressor, 't_stat'))})"
                     if coefs[i] else "" for i, m in enumerate(models)]
            body += [row(MATH_LABELS[regressor], *coefs), row("", *tvals)]
        meta = subset.drop_duplicates("model").set_index("model")
        body += [
            row("Time FE", *["Yes" if meta.loc[m, "time_fe"] else "No" for m in models]),
            row("Commodity FE", *["Yes" if meta.loc[m, "commodity_fe"] else "No" for m in models]),
            row("$R^2$", *[num(meta.loc[m, "r2"]) for m in models]),
            row("$N$", *[f"{int(meta.loc[m, 'n_obs']):,}" for m in models]),
        ]
    return tabular("l" + "r" * len(models), row("", *models)[:-3], body)


def latex_panel_c(table2, eq_p):
    """Panel C: momentum and curvature decompositions with the restriction test."""
    outcomes = list(OUTCOMES)
    body = []
    for label, regressors in DECOMPOSITIONS:
        if body:
            body.append(r"\addlinespace")
        body.append(rf"\multicolumn{{3}}{{l}}{{\textit{{{label.capitalize()}}}}} \\")
        for regressor in regressors:
            body.append(row(MATH_LABELS[regressor],
                            *[num(coefficient(table2, o, label, regressor)) for o in outcomes]))
            body.append(row("", *[f"({num(coefficient(table2, o, label, regressor, 't_stat'))})"
                                  for o in outcomes]))
        body.append(row("$R^2$", *[num(coefficient(table2, o, label, regressors[0], "r2"))
                                   for o in outcomes]))
        if label == "momentum split":
            body.append(row(r"$p$: $\lambda_M = -\lambda_{M^{T2}}$", *[pval(eq_p[o]) for o in outcomes]))
    return tabular("lrr", row("", "Nearby", "Spreading")[:-3], body)


def restriction_sum(table2, outcome):
    """lambda_M + lambda_M^T2 from the momentum split (zero under the BM restriction)."""
    return (coefficient(table2, outcome, "momentum split", "momentum")
            + coefficient(table2, outcome, "momentum split", "momentum_t2"))


def findings_macros(table2, eq_p, comparison):
    """Every Table 2 statistic quoted in the report prose, as LaTeX strings."""
    t2, cmp = table2, comparison
    paper_sum = (paper_value(cmp, "full 1960-2014", "spreading|momentum split|momentum", "coef")
                 + paper_value(cmp, "full 1960-2014", "spreading|momentum split|momentum_t2", "coef"))
    n7 = t2.loc[t2.model.eq("(7)") & t2.outcome.eq("nearby")].iloc[0]
    return {
        "TabTwoSampleStart": SAMPLE_START, "TabTwoSampleEnd": SAMPLE_END,
        "TabTwoMonths": str(int(n7.n_months)), "TabTwoCommodities": str(int(n7.n_commodities)),
        "TabTwoNObs": f"{int(n7.n_obs):,}",
        "TabTwoBMNearby": num(coefficient(t2, "nearby", "(7)", "basis_momentum")),
        "TabTwoBMNearbyT": num(coefficient(t2, "nearby", "(7)", "basis_momentum", "t_stat")),
        "TabTwoBMSpread": num(coefficient(t2, "spreading", "(7)", "basis_momentum")),
        "TabTwoBMSpreadT": num(coefficient(t2, "spreading", "(7)", "basis_momentum", "t_stat")),
        "TabTwoBMEffectSD": num(coefficient(t2, "nearby", "(4)", "basis_momentum", "effect_1sd")),
        "TabTwoBasisNearby": num(coefficient(t2, "nearby", "(7)", "basis")),
        "TabTwoBasisNearbyT": num(coefficient(t2, "nearby", "(7)", "basis", "t_stat")),
        "TabTwoBasisSpreadT": num(coefficient(t2, "spreading", "(7)", "basis", "t_stat")),
        "TabTwoMomNearbyT": num(coefficient(t2, "nearby", "(7)", "momentum", "t_stat")),
        "TabTwoMomSpreadT": num(coefficient(t2, "spreading", "(7)", "momentum", "t_stat")),
        "TabTwoRestrictPNearby": pclause(eq_p["nearby"]),
        "TabTwoRestrictPSpread": pclause(eq_p["spreading"]),
        "TabTwoMomSumSpread": num(restriction_sum(t2, "spreading")),
        "TabTwoCurvNearby": num(coefficient(t2, "nearby", "curvature split", "curv")),
        "TabTwoCurvNearbyT": num(coefficient(t2, "nearby", "curvature split", "curv", "t_stat")),
        "TabTwoDSlopeNearbyT": num(coefficient(t2, "nearby", "curvature split", "dslope", "t_stat")),
        "PaperBMNearby": num(paper_value(cmp, "post-1986", "nearby|(7)|basis_momentum", "coef")),
        "PaperBMNearbyT": num(paper_value(cmp, "post-1986", "nearby|(7)|basis_momentum", "t_stat")),
        "PaperBMNearbyFullT": num(paper_value(cmp, "full 1960-2014", "nearby|(7)|basis_momentum", "t_stat")),
        "PaperBMSpread": num(paper_value(cmp, "post-1986", "spreading|(7)|basis_momentum", "coef")),
        "PaperBMSpreadT": num(paper_value(cmp, "post-1986", "spreading|(7)|basis_momentum", "t_stat")),
        "PaperBasisNearby": num(paper_value(cmp, "post-1986", "nearby|(7)|basis", "coef")),
        "PaperBasisNearbyT": num(paper_value(cmp, "post-1986", "nearby|(7)|basis", "t_stat")),
        "PaperMomSumSpread": num(paper_sum),
        "PaperCurvNearby": num(paper_value(cmp, "full 1960-2014", "nearby|curvature split|curv", "coef")),
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_findings(table2, eq_p, comparison):
    """Generated prose findings and LaTeX macros: every number comes from code."""
    def coef(outcome, model, regressor, stat="coef"):
        return coefficient(table2, outcome, model, regressor, stat)

    n_obs = int(table2.loc[table2.model.eq("(7)") & table2.outcome.eq("nearby"), "n_obs"].iloc[0])
    spreading_sum = restriction_sum(table2, "spreading")
    paper = comparison.loc[comparison.paper_sample.eq("full 1960-2014") & comparison.statistic.eq("coef")]
    paper_sum = paper.loc[paper.key.isin(["spreading|momentum split|momentum",
                                          "spreading|momentum split|momentum_t2"]), "paper_value"].sum()
    lines = [
        "# Table 2: WRDS replication results\n",
        (f"Holding months {SAMPLE_START} through {SAMPLE_END}; 21 commodities, unbalanced "
         f"(model (7) nearby: {n_obs} commodity-months). Paper comparisons use its "
         "post-1986 column where it exists; full-sample (1960+) numbers are context only.\n"),
        "## Table 2: pooled regressions (time-clustered t statistics)\n",
        (f"- Joint model (7), nearby: lambda_BM = {coef('nearby', '(7)', 'basis_momentum'):.2f} "
         f"(t = {coef('nearby', '(7)', 'basis_momentum', 't_stat'):.2f}) vs paper post-1986 8.22 (4.09). "
         f"A one-SD increase in BM raises next-month nearby return by "
         f"{coef('nearby', '(4)', 'basis_momentum', 'effect_1sd'):.2f}% (model 4)."),
        (f"- Joint model (7), spreading: lambda_BM = {coef('spreading', '(7)', 'basis_momentum'):.2f} "
         f"(t = {coef('spreading', '(7)', 'basis_momentum', 't_stat'):.2f}) vs paper 2.75 (5.10)."),
        (f"- Momentum is not significant once BM is included (t = {coef('nearby', '(7)', 'momentum', 't_stat'):.2f}). "
         f"Unlike the paper, basis keeps a significant positive coefficient in model (7) "
         f"(nearby t = {coef('nearby', '(7)', 'basis', 't_stat'):.2f}, spreading t = "
         f"{coef('spreading', '(7)', 'basis', 't_stat'):.2f}): BM does not fully subsume basis here."),
        (f"- Panel C: first- and second-nearby momentum enter with opposite signs and similar size. "
         f"The test lambda_M = -lambda_M^T2 has p = {eq_p['nearby']:.2f} (nearby) and "
         f"p = {eq_p['spreading']:.3f} (spreading). For spreading returns the coefficient sum is "
         f"{spreading_sum:.2f}, close to the {paper_sum:.2f} implied by the paper's own full-sample "
         "estimates (which it does not formally test); the small, precisely estimated gap is what "
         "rejects, not a sign or magnitude reversal."),
        (f"- Curvature drives nearby predictability (t = {coef('nearby', 'curvature split', 'curv', 't_stat'):.2f}); "
         f"change in slope is weaker than in the paper (t = {coef('nearby', 'curvature split', 'dslope', 't_stat'):.2f}).\n"),
    ]
    (OUTPUT_DIR / "results.md").write_text("\n".join(lines))
    (OUTPUT_DIR / "table2_macros.tex").write_text(macro_file(findings_macros(table2, eq_p, comparison)))


def main():
    """Build the characteristic panel, the regressions, comparisons and provenance."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns = load(RETURNS_FILE)
    all_characteristics = build_characteristics(load(SIGNALS_FILE), returns)
    to_parquet(all_characteristics, TABLE2_DATA / "characteristics.parquet")
    characteristics = within_sample(all_characteristics)

    with warnings.catch_warnings():
        # Clustered covariance with a full set of month dummies is rank-deficient in
        # the dummy block by construction; slope coefficients are unaffected.
        warnings.simplefilter("ignore")
        table2 = run_table2(characteristics)
        eq_p = {o: equal_coefficient_test(characteristics, c)
                for o, c in [("nearby", "ret_nb"), ("spreading", "ret_spr")]}

    table2_ab, table2_c = display_table2(table2)
    subtitle = (f"WRDS Datastream, 21 commodities, holding months {SAMPLE_START} to {SAMPLE_END}. "
                "Paper sample is 1960-2014 (CRB); compare with its post-1986 column.")
    render(table2_ab, OUTPUT_DIR / "table2", "Table 2: Pooled regressions on basis-momentum (Panels A-B)",
           subtitle + " t statistics clustered by month.", latex_table2(table2))
    render(table2_c, OUTPUT_DIR / "table2_panel_c", "Table 2, Panel C: Decomposing basis-momentum",
           subtitle, latex_panel_c(table2, eq_p))

    comparison = compare_targets(table2)
    for name, frame in [("table2_statistics", table2), ("paper_comparison", comparison)]:
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    pd.DataFrame([{"outcome": k, "p_value_lambda_M_eq_minus_lambda_MT2": v} for k, v in eq_p.items()]
                 ).to_csv(OUTPUT_DIR / "table2_restriction_test.csv", index=False)
    write_findings(table2, eq_p, comparison)

    manifest = {
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "table2_standard_errors": "clustered by month",
        "input_manifest_sha256": file_hash(MANIFEST_FILE),
        "pandas_version": pd.__version__,
        "code_hashes": code_hashes([
            "src/build_futures_panel.py", "src/build_futures_returns.py",
            "src/build_futures_signals.py", "src/build_futures_dataset.py",
            "src/table2.py", "src/run_table2.py", "src/exhibit_tools.py",
            "src/analysis_config.py", str(UNIVERSE_FILE.relative_to(BASE_DIR))]),
        "data_dir": str(TABLE2_DATA.relative_to(BASE_DIR)),
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(table2_ab.to_string(index=False))
    print(table2_c.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
