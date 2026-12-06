"""Build Table 9: basis-momentum factors against two benchmark factor models.

Reads the shared futures signals and returns, forms the factors and runs the
spanning tests with ``table9``, and writes to ``TABLE9_DIR``: Panel A (factor
summary statistics and correlations) and Panel B (spanning regressions and
joint tests) as CSV, report LaTeX and HTML, unrounded statistics, the monthly
factors and memberships, the paper comparison, ``results.md``, the report
macros and provenance.

Paper targets are transcribed for comparison only; they are never used to
choose filters.
"""

import json

import numpy as np
import pandas as pd

from analysis_config import BASE_DIR, NW_LAGS, SAMPLE_END, SAMPLE_START
from analysis_config import TABLE9_DIR as OUTPUT_DIR
from build_futures_dataset import load
from data_config import MANIFEST_FILE, RETURNS_FILE, SIGNALS_FILE, UNIVERSE_FILE
from exhibit_tools import (
    code_hashes,
    file_hash,
    macro_file,
    num,
    paper_value,
    pclause,
    render,
    row,
    stars,
    tabular,
    within_sample,
)
from table9 import (
    MODELS,
    SUMMARY_ORDER,
    TEST_ASSETS,
    display_panel_b,
    factor_inputs,
    factor_returns,
    spanning_tests,
    summary_statistics,
)

SZ, BGR = list(MODELS)

FACTOR_LABELS = {
    "bm_nb": "Basis-momentum, nearby", "bm_spr": "Basis-momentum, spreading",
    "basis_nb": "Basis, nearby", "basis_spr_high4": "Basis, spreading (High4)",
    "basis_spr_low4": "Basis, spreading (Low4)", "avg_nb": "Average commodity, nearby",
    "mom_nb": "Momentum, nearby",
}
SHORT_FACTOR = {
    "bm_nb": "BM$^{nb}$", "bm_spr": "BM$^{spr}$", "basis_nb": "B$^{nb}$",
    "basis_spr_high4": "B$^{spr}_{H4}$", "basis_spr_low4": "B$^{spr}_{L4}$",
    "avg_nb": "AVG$^{nb}$", "mom_nb": "MOM$^{nb}$",
}
BENCHMARK_FACTORS = ["basis_nb", "basis_spr_high4", "basis_spr_low4", "avg_nb", "mom_nb"]


# ---------------------------------------------------------------------------
# Paper targets
# ---------------------------------------------------------------------------


def paper_targets():
    """Transcribed targets. 'post-1986' rows are the comparable ones for this sample.

    2017 manuscript Table 9 (= JF Table III): post-1986 alphas from the
    manuscript, full-sample betas/GRS and factor moments from the JF version.
    """
    rows = []

    def add(sample, key, statistic, value):
        rows.append({"table": 9, "paper_sample": sample, "key": key,
                     "statistic": statistic, "paper_value": value})

    t9_post = {(SZ, "bm_nb"): (14.10, 3.72), (BGR, "bm_nb"): (12.46, 3.65),
               (SZ, "bm_spr"): (4.50, 5.43), (BGR, "bm_spr"): (4.61, 5.19)}
    t9_full = {(SZ, "bm_nb"): (13.82, 5.56, 0.18), (SZ, "bm_spr"): (3.49, 6.10, 0.19),
               (BGR, "bm_nb"): (12.76, 5.20, 0.19), (BGR, "bm_spr"): (3.32, 5.39, 0.07)}
    for (model, asset), (alpha, t) in t9_post.items():
        add("post-1986", f"{model}|{asset}", "alpha", alpha)
        add("post-1986", f"{model}|{asset}", "t_alpha", t)
    for (model, asset), (alpha, t, r2) in t9_full.items():
        for statistic, value in [("alpha", alpha), ("t_alpha", t), ("r2", r2)]:
            add("full 1960-2014", f"{model}|{asset}", statistic, value)
    add("full 1960-2014", SZ, "grs_f", 23.12)
    add("full 1960-2014", BGR, "grs_f", 19.61)
    summary_full = {"bm_nb": (18.38, 19.99), "basis_nb": (-10.61, 20.01), "avg_nb": (5.00, 12.96),
                    "mom_nb": (15.02, 23.85), "bm_spr": (4.08, 4.65),
                    "basis_spr_high4": (-1.11, 2.50), "basis_spr_low4": (-0.34, 4.39)}
    for factor, (mean, sd) in summary_full.items():
        add("full 1960-2014", f"summary|{factor}", "avg_ret", mean)
        add("full 1960-2014", f"summary|{factor}", "std", sd)
    return pd.DataFrame(rows)


def compare_targets(spanning, joint, summary):
    """Attach reproduced values to every transcribed target."""
    target = paper_targets()
    reproduced = []
    for target_row in target.itertuples(index=False):
        if target_row.key.startswith("summary|"):
            value = summary.loc[target_row.key.split("|")[1], target_row.statistic]
        elif target_row.statistic == "grs_f":
            value = joint.loc[joint.model.eq(target_row.key), "grs_f"].iloc[0]
        else:
            model, asset = target_row.key.split("|")
            hit = spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)]
            value = hit.iloc[0][target_row.statistic]
        reproduced.append(value)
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


def alpha_of(spanning, model, asset, stat="alpha"):
    """One spanning-regression statistic for a benchmark model and test asset."""
    return spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)].iloc[0][stat]


def latex_panel_a(summary):
    """Panel A: annualized factor moments."""
    body = [row(FACTOR_LABELS[f], num(summary.loc[f, "avg_ret"]), num(summary.loc[f, "std"]),
                num(summary.loc[f, "skew"]), num(summary.loc[f, "kurt"]),
                num(summary.loc[f, "ar1"]), f"{int(summary.loc[f, 'n_months'])}")
            for f in SUMMARY_ORDER]
    header = row("Factor", "Mean (\\%)", "SD (\\%)", "Skew.", "Kurt.", "AR(1)", "Months")[:-3]
    return tabular("lrrrrrr", header, body)


def latex_correlations(correlations):
    """Panel A: lower-triangular factor correlations."""
    names = list(correlations.index)
    body = [row(SHORT_FACTOR[a], *[num(correlations.loc[a, b]) if j <= i else ""
                                   for j, b in enumerate(names)])
            for i, a in enumerate(names)]
    return tabular("l" + "r" * len(names), row("", *[SHORT_FACTOR[n] for n in names])[:-3], body)


def latex_table9(spanning, joint):
    """Panel B: alphas, starred betas, R2 and joint tests per benchmark."""
    ncol = 4 + len(BENCHMARK_FACTORS)
    body = []
    for model, regressors in MODELS.items():
        if body:
            body.append(r"\addlinespace")
        body.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{model}}}}} \\")
        for asset in TEST_ASSETS:
            r = spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)].iloc[0]
            betas = [num(r[f"beta_{f}"]) + stars(r[f"t_{f}"]) if f in regressors else ""
                     for f in BENCHMARK_FACTORS]
            body.append(row(SHORT_FACTOR[asset], num(r.alpha), f"({num(r.t_alpha)})", *betas, num(r.r2)))
        j = joint.loc[joint.model.eq(model)].iloc[0]
        body.append(rf"\multicolumn{{{ncol}}}{{l}}{{\footnotesize GRS $F$ = {num(j.grs_f)} "
                    rf"({pclause(j.grs_p)}); HAC Wald $\chi^2_{{{len(TEST_ASSETS)}}}$ = "
                    rf"{num(j.hac_wald)} ({pclause(j.hac_wald_p)})}} \\")
    header = row("", r"$\alpha$ (\%)", r"$t(\alpha)$",
                 *[SHORT_FACTOR[f] for f in BENCHMARK_FACTORS], "$R^2$")[:-3]
    return tabular("l" + "r" * (ncol - 1), header, body)


def findings_macros(spanning, joint, summary, comparison):
    """Every Table 9 statistic quoted in the report prose, as LaTeX strings."""
    cmp = comparison
    jsz = joint.loc[joint.model.eq(SZ)].iloc[0]
    jbgr = joint.loc[joint.model.eq(BGR)].iloc[0]
    return {
        "TabNineBMMean": num(summary.loc["bm_nb", "avg_ret"]),
        "TabNineBMSD": num(summary.loc["bm_nb", "std"]),
        "TabNineBMSprMean": num(summary.loc["bm_spr", "avg_ret"]),
        "PaperNineBMMeanFull": num(paper_value(cmp, "full 1960-2014", "summary|bm_nb", "avg_ret")),
        "TabNineAlphaNbSZ": num(alpha_of(spanning, SZ, "bm_nb")),
        "TabNineAlphaNbSZT": num(alpha_of(spanning, SZ, "bm_nb", "t_alpha")),
        "TabNineAlphaNbBGR": num(alpha_of(spanning, BGR, "bm_nb")),
        "TabNineAlphaNbBGRT": num(alpha_of(spanning, BGR, "bm_nb", "t_alpha")),
        "TabNineAlphaSprSZ": num(alpha_of(spanning, SZ, "bm_spr")),
        "TabNineAlphaSprSZT": num(alpha_of(spanning, SZ, "bm_spr", "t_alpha")),
        "TabNineAlphaSprBGR": num(alpha_of(spanning, BGR, "bm_spr")),
        "TabNineAlphaSprBGRT": num(alpha_of(spanning, BGR, "bm_spr", "t_alpha")),
        "PaperAlphaNbSZ": num(paper_value(cmp, "post-1986", f"{SZ}|bm_nb", "alpha")),
        "PaperAlphaNbBGR": num(paper_value(cmp, "post-1986", f"{BGR}|bm_nb", "alpha")),
        "TabNineGRSSZ": num(jsz.grs_f), "TabNineGRSPSZ": pclause(jsz.grs_p),
        "TabNineGRSBGR": num(jbgr.grs_f), "TabNineGRSPBGR": pclause(jbgr.grs_p),
        "TabNineWaldPSZ": pclause(jsz.hac_wald_p), "TabNineWaldPBGR": pclause(jbgr.hac_wald_p),
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_findings(spanning, joint, summary, comparison):
    """Generated prose findings and LaTeX macros: every number comes from code."""
    lines = [
        "# Table 9: WRDS replication results\n",
        (f"Holding months {SAMPLE_START} through {SAMPLE_END}; 21 commodities, unbalanced. "
         "Paper comparisons use its post-1986 column where it exists; full-sample (1960+) "
         "numbers are context only.\n"),
        "## Table 9: spanning tests (Newey-West(1) t statistics)\n",
    ]
    for model in MODELS:
        j = joint.loc[joint.model.eq(model)].iloc[0]
        lines.append(
            f"- {model}: BM nearby alpha {alpha_of(spanning, model, 'bm_nb'):.2f}% "
            f"(t = {alpha_of(spanning, model, 'bm_nb', 't_alpha'):.2f}), "
            f"BM spreading alpha {alpha_of(spanning, model, 'bm_spr'):.2f}% "
            f"(t = {alpha_of(spanning, model, 'bm_spr', 't_alpha'):.2f}); "
            f"GRS F = {j.grs_f:.2f} (p = {j.grs_p:.1e}), HAC Wald p = {j.hac_wald_p:.1e}."
        )
    lines += [
        ("\nNeither benchmark model prices the basis-momentum factors: alphas remain large and "
         "significant, and both joint tests reject zero alphas, as in the paper.\n"),
    ]
    (OUTPUT_DIR / "results.md").write_text("\n".join(lines))
    (OUTPUT_DIR / "table9_macros.tex").write_text(
        macro_file(findings_macros(spanning, joint, summary, comparison)))


def main():
    """Build the factors, the spanning tests, comparisons and provenance."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = within_sample(factor_inputs(load(SIGNALS_FILE), load(RETURNS_FILE)))
    factors, memberships = factor_returns(inputs)
    summary, correlations = summary_statistics(factors)
    spanning, joint = spanning_tests(factors)

    panel_a = summary.round(2).reset_index()
    panel_b = display_panel_b(spanning, joint)
    subtitle = (f"WRDS Datastream, 21 commodities, holding months {SAMPLE_START} to {SAMPLE_END}. "
                "Paper sample is 1960-2014 (CRB); compare with its post-1986 column.")
    render(panel_a, OUTPUT_DIR / "table9_panel_a", "Table 9, Panel A: Factor summary statistics (annualized %)",
           subtitle, latex_panel_a(summary))
    render(correlations.round(2).reset_index(names="factor"), OUTPUT_DIR / "table9_correlations",
           "Table 9, Panel A: Factor correlations", subtitle, latex_correlations(correlations))
    render(panel_b, OUTPUT_DIR / "table9", "Table 9, Panel B: Spanning regressions and joint tests",
           subtitle + f" Newey-West({NW_LAGS}) t statistics; *, **, *** = 10/5/1% for betas.",
           latex_table9(spanning, joint))

    comparison = compare_targets(spanning, joint, summary)
    for name, frame in [("table9_spanning_statistics", spanning), ("table9_joint_tests", joint),
                        ("factors_monthly", factors), ("factor_memberships", memberships),
                        ("paper_comparison", comparison)]:
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    write_findings(spanning, joint, summary, comparison)

    manifest = {
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "newey_west_lags": NW_LAGS,
        "input_manifest_sha256": file_hash(MANIFEST_FILE),
        "pandas_version": pd.__version__,
        "code_hashes": code_hashes([
            "src/build_futures_panel.py", "src/build_futures_returns.py",
            "src/build_futures_signals.py", "src/build_futures_dataset.py",
            "src/portfolio_sorts.py", "src/table9.py", "src/run_table9.py",
            "src/exhibit_tools.py", "src/analysis_config.py",
            str(UNIVERSE_FILE.relative_to(BASE_DIR))]),
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(panel_b.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
