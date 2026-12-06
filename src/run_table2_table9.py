"""Build Table 2 (pooled regressions) and Table 9 (factor spanning) from WRDS data.

Pipeline: the cached WRDS pull -> the shared panel, return and signal functions
(``table2_table9_data``) -> the shared portfolio rules (``table9_factors``)
-> regressions and spanning tests. Outputs go to ``_output/table2_table9``.

Paper targets are transcribed for comparison only; they are never used to
choose filters. Differences are diagnostics, not pass/fail tests, because the
source (WRDS vs CRB) and sample (1986+ vs 1960+) differ.
"""

import hashlib
import json
import warnings

import numpy as np
import pandas as pd

from analysis_config import (
    BASE_DIR,
    NW_LAGS,
    SAMPLE_END,
    SAMPLE_START,
)
from analysis_config import TABLE2_TABLE9_DATA_DIR as DATA_DIR
from analysis_config import TABLE2_TABLE9_DIR as OUTPUT_DIR
from analysis_config import (
    TABLE4_TABLE5_DATA_DIR as TABLE45_DATA_DIR,
)
from data_config import MANIFEST_FILE, UNIVERSE_FILE
from table2_regressions import display_table2, equal_coefficient_test, run_table2
from table2_table9_data import build_characteristics, load_futures_returns, save
from table2_table9_latex import (
    findings_macros,
    latex_comparison,
    latex_correlations,
    latex_panel_a,
    latex_panel_c,
    latex_table2,
    latex_table9,
    macro_file,
)
from table9_factors import factor_returns
from table9_spanning import (
    MODELS,
    display_panel_b,
    spanning_tests,
    summary_statistics,
)

SZ, BGR = list(MODELS)


def within_sample(frame):
    """Keep rows whose realized holding month lies in the committed evaluation window."""
    month = pd.PeriodIndex(frame.holding_month, freq="M")
    keep = (month >= pd.Period(SAMPLE_START)) & (month <= pd.Period(SAMPLE_END))
    return frame.loc[keep].copy()


def paper_targets():
    """Transcribed targets. 'post-1986' rows are the comparable ones for this sample.

    Table 2: JF Table II (= 2017 manuscript Table 3); post-1986 only exists for model (7).
    Table 9: 2017 manuscript Table 9 (= JF Table III); post-1986 alphas from the
    manuscript, full-sample betas/GRS from the JF version.
    """
    rows = []

    def add(table, sample, key, statistic, value):
        rows.append({"table": table, "paper_sample": sample, "key": key,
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
            add(2, sample, key, "coef", coef)
            add(2, sample, key, "t_stat", t)
    t9_post = {(SZ, "bm_nb"): (14.10, 3.72), (BGR, "bm_nb"): (12.46, 3.65),
               (SZ, "bm_spr"): (4.50, 5.43), (BGR, "bm_spr"): (4.61, 5.19)}
    t9_full = {(SZ, "bm_nb"): (13.82, 5.56, 0.18), (SZ, "bm_spr"): (3.49, 6.10, 0.19),
               (BGR, "bm_nb"): (12.76, 5.20, 0.19), (BGR, "bm_spr"): (3.32, 5.39, 0.07)}
    for (model, asset), (alpha, t) in t9_post.items():
        add(9, "post-1986", f"{model}|{asset}", "alpha", alpha)
        add(9, "post-1986", f"{model}|{asset}", "t_alpha", t)
    for (model, asset), (alpha, t, r2) in t9_full.items():
        for statistic, value in [("alpha", alpha), ("t_alpha", t), ("r2", r2)]:
            add(9, "full 1960-2014", f"{model}|{asset}", statistic, value)
    add(9, "full 1960-2014", SZ, "grs_f", 23.12)
    add(9, "full 1960-2014", BGR, "grs_f", 19.61)
    summary_full = {"bm_nb": (18.38, 19.99), "basis_nb": (-10.61, 20.01), "avg_nb": (5.00, 12.96),
                    "mom_nb": (15.02, 23.85), "bm_spr": (4.08, 4.65),
                    "basis_spr_high4": (-1.11, 2.50), "basis_spr_low4": (-0.34, 4.39)}
    for factor, (mean, sd) in summary_full.items():
        add(9, "full 1960-2014", f"summary|{factor}", "avg_ret", mean)
        add(9, "full 1960-2014", f"summary|{factor}", "std", sd)
    return pd.DataFrame(rows)


def compare_targets(table2, spanning, joint, summary):
    """Attach reproduced values to every transcribed target."""
    target = paper_targets()
    reproduced = []
    for row in target.itertuples(index=False):
        value = np.nan
        if row.table == 2:
            outcome, model, regressor = row.key.split("|")
            hit = table2.loc[table2.outcome.eq(outcome) & table2.model.eq(model)
                             & table2.regressor.eq(regressor)]
            value = hit.iloc[0][row.statistic] if len(hit) else np.nan
        elif row.key.startswith("summary|"):
            value = summary.loc[row.key.split("|")[1], row.statistic]
        elif row.statistic == "grs_f":
            value = joint.loc[joint.model.eq(row.key), "grs_f"].iloc[0]
        else:
            model, asset = row.key.split("|")
            hit = spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)]
            value = hit.iloc[0][row.statistic]
        reproduced.append(value)
    target["reproduced_value"] = reproduced
    target["difference"] = target.reproduced_value - target.paper_value
    target["comparison_status"] = np.where(
        target.paper_sample.eq("post-1986"),
        "comparable sample (WRDS vs CRB source); diagnostic",
        "paper full sample starts 1960; context only",
    )
    return target


def cross_checks(characteristics, factors):
    """Independent agreement with the Table 4/5 outputs, when they exist locally."""
    rows = []
    signals_path = TABLE45_DATA_DIR / "signals.parquet"
    if signals_path.exists():
        t45 = pd.read_parquet(signals_path)
        t45["month"] = pd.PeriodIndex(t45.month, freq="M")
        merged = characteristics.merge(t45, on=["commodity", "month"], suffixes=("", "_t45"))
        for mine, theirs in [("basis_momentum", "bm12"), ("momentum", "momentum_t45"),
                             ("basis", "basis_t45")]:
            both = merged[mine].notna() & merged[theirs].notna()
            mismatch = merged.loc[merged[mine].isna() != merged[theirs].isna(),
                                  ["commodity", "month"]]
            rows.append({
                "check": f"shared signal {mine} vs Table 4/5 {theirs}",
                "matched_obs": int(both.sum()),
                "max_abs_difference": float((merged.loc[both, mine] - merged.loc[both, theirs]).abs().max()),
                "availability_mismatches": len(mismatch),
                "mismatch_rows": "; ".join(f"{r.commodity} {r.month}" for r in mismatch.itertuples()),
            })
    monthly_path = BASE_DIR / "_output" / "table4_table5" / "table5_monthly.csv"
    if monthly_path.exists():
        t5 = pd.read_csv(monthly_path)
        for signal, factor in [("bm12", "bm_nb"), ("basis", "basis_nb"), ("momentum", "mom_nb")]:
            t45_hl = t5.loc[t5.signal.eq(signal) & t5.portfolio.eq("High4-Low4")
                              & t5.metric.eq("futures"), ["holding_month", "value"]]
            mine = factors[["holding_month", factor]].assign(
                holding_month=factors.holding_month.astype(str))
            merged = mine.merge(t45_hl, on="holding_month").dropna()
            differs = merged.loc[(merged[factor] - merged.value).abs() > 1e-12]
            rows.append({
                "check": f"factor {factor} vs Tables 4/5 Table 5 {signal} High4-Low4 futures",
                "matched_obs": len(merged),
                "max_abs_difference": float((merged[factor] - merged.value).abs().max()),
                "availability_mismatches": len(differs),
                "mismatch_rows": "; ".join(f"holding {m}" for m in differs.holding_month),
            })
    return pd.DataFrame(rows)


def render(frame, name, title, subtitle, latex):
    """Write CSV and an HTML preview of a display table, plus its report LaTeX."""
    path = OUTPUT_DIR / name
    frame.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(latex)
    path.with_suffix(".html").write_text(
        '<meta charset="utf-8"><style>body{font:16px Georgia;margin:40px}'
        "table{border-collapse:collapse}td,th{padding:8px 12px;border-bottom:1px solid #ddd}"
        "th{background:#eef2f5}</style>"
        f"<h2>{title}</h2><p>{subtitle}</p>" + frame.to_html(index=False, border=0)
    )


def write_findings(table2, spanning, joint, eq_p, checks, summary, comparison):
    """Generated prose findings and LaTeX macros: every number comes from code."""
    def coef(outcome, model, regressor, stat="coef"):
        hit = table2.loc[table2.outcome.eq(outcome) & table2.model.eq(model)
                         & table2.regressor.eq(regressor)]
        return hit.iloc[0][stat]

    def alpha(model, asset, stat="alpha"):
        return spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)].iloc[0][stat]

    n_obs = int(table2.loc[table2.model.eq("(7)") & table2.outcome.eq("nearby"), "n_obs"].iloc[0])
    spreading_sum = (coef("spreading", "momentum split", "momentum")
                     + coef("spreading", "momentum split", "momentum_t2"))
    paper = comparison.loc[comparison.paper_sample.eq("full 1960-2014") & comparison.statistic.eq("coef")]
    paper_sum = paper.loc[paper.key.isin(["spreading|momentum split|momentum",
                                          "spreading|momentum split|momentum_t2"]), "paper_value"].sum()
    lines = [
        "# Table 2 and Table 9: WRDS replication results\n",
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
        "## Table 9: spanning tests (Newey-West(1) t statistics)\n",
    ]
    for model in MODELS:
        j = joint.loc[joint.model.eq(model)].iloc[0]
        lines.append(
            f"- {model}: BM nearby alpha {alpha(model, 'bm_nb'):.2f}% (t = {alpha(model, 'bm_nb', 't_alpha'):.2f}), "
            f"BM spreading alpha {alpha(model, 'bm_spr'):.2f}% (t = {alpha(model, 'bm_spr', 't_alpha'):.2f}); "
            f"GRS F = {j.grs_f:.2f} (p = {j.grs_p:.1e}), HAC Wald p = {j.hac_wald_p:.1e}."
        )
    lines += [
        ("\nNeither benchmark model prices the basis-momentum factors: alphas remain large and "
        "significant, and both joint tests reject zero alphas, as in the paper.\n"),
        "## Cross-checks against Tables 4/5\n",
        checks.to_markdown(index=False) if len(checks) else "Tables 4/5 outputs not present; skipped.",
        "",
    ]
    (OUTPUT_DIR / "results.md").write_text("\n".join(lines))
    macros = findings_macros(table2, spanning, joint, eq_p, summary, comparison,
                             SAMPLE_START, SAMPLE_END)
    (OUTPUT_DIR / "results_macros.tex").write_text(macro_file(macros))


def main():
    """Build characteristics, factors, both tables, comparisons and provenance."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    returns = load_futures_returns()
    all_characteristics = build_characteristics(returns)
    save(all_characteristics, returns)
    characteristics = within_sample(all_characteristics)

    with warnings.catch_warnings():
        # Clustered covariance with a full set of month dummies is rank-deficient in
        # the dummy block by construction; slope coefficients are unaffected.
        warnings.simplefilter("ignore")
        table2 = run_table2(characteristics)
        eq_p = {o: equal_coefficient_test(characteristics, c)
                for o, c in [("nearby", "ret_nb"), ("spreading", "ret_spr")]}
    factors, memberships = factor_returns(characteristics)
    summary, correlations = summary_statistics(factors)
    spanning, joint = spanning_tests(factors)

    table2_ab, table2_c = display_table2(table2)
    panel_a = summary.round(2).reset_index()
    panel_b = display_panel_b(spanning, joint)
    subtitle = (f"WRDS Datastream, 21 commodities, holding months {SAMPLE_START} to {SAMPLE_END}. "
                "Paper sample is 1960-2014 (CRB); compare with its post-1986 column.")
    render(table2_ab, "table2", "Table 2: Pooled regressions on basis-momentum (Panels A-B)",
           subtitle + " t statistics clustered by month.", latex_table2(table2))
    render(table2_c, "table2_panel_c", "Table 2, Panel C: Decomposing basis-momentum", subtitle,
           latex_panel_c(table2, eq_p))
    render(panel_a, "table9_panel_a", "Table 9, Panel A: Factor summary statistics (annualized %)",
           subtitle, latex_panel_a(summary))
    render(correlations.round(2).reset_index(names="factor"), "table9_correlations",
           "Table 9, Panel A: Factor correlations", subtitle, latex_correlations(correlations))
    render(panel_b, "table9", "Table 9, Panel B: Spanning regressions and joint tests",
           subtitle + f" Newey-West({NW_LAGS}) t statistics; *, **, *** = 10/5/1% for betas.",
           latex_table9(spanning, joint))

    checks = cross_checks(characteristics, factors)
    comparison = compare_targets(table2, spanning, joint, summary)
    (OUTPUT_DIR / "paper_comparison_post1986.tex").write_text(latex_comparison(comparison))
    for name, frame in [("table2_statistics", table2), ("table9_spanning_statistics", spanning),
                        ("table9_joint_tests", joint), ("factors_monthly", factors),
                        ("factor_memberships", memberships), ("paper_comparison", comparison),
                        ("cross_checks", checks)]:
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    pd.DataFrame([{"outcome": k, "p_value_lambda_M_eq_minus_lambda_MT2": v} for k, v in eq_p.items()]
                 ).to_csv(OUTPUT_DIR / "table2_restriction_test.csv", index=False)
    write_findings(table2, spanning, joint, eq_p, checks, summary, comparison)

    manifest = {
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "newey_west_lags": NW_LAGS,
        "table2_standard_errors": "clustered by month",
        "input_manifest_sha256": hashlib.sha256(MANIFEST_FILE.read_bytes()).hexdigest(),
        "pandas_version": pd.__version__,
        "code_hashes": {
            name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
            for name in ["src/build_futures_panel.py", "src/build_futures_returns.py",
                         "src/build_futures_signals.py", "src/table4_table5.py",
                         "src/table2_table9_data.py", "src/build_futures_dataset.py",
                         "src/table9_factors.py",
                         "src/table2_regressions.py", "src/table9_spanning.py",
                         "src/run_table2_table9.py", "src/analysis_config.py",
                         "src/portfolio_sorts.py",
                         "src/table2_table9_latex.py",
                         str(UNIVERSE_FILE.relative_to(BASE_DIR))]
        },
        "data_dir": str(DATA_DIR.relative_to(BASE_DIR)),
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(table2_ab.to_string(index=False))
    print(table2_c.to_string(index=False))
    print(panel_b.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
