"""Report-quality LaTeX tables and macros for Table 2 and Table 9.

The CSV/HTML exports in ``run_table2_table9`` keep machine-readable column
names; this module turns the same statistics into booktabs tables with
mathematical labels for ``reports/table2_table9_section.tex``. Every number
the report prose cites is a macro produced here, so no statistic is typed by
hand. Negative numbers and inequalities use ``\\ensuremath`` so each macro
works in text and math mode alike.
"""

import numpy as np

from table2_regressions import DECOMPOSITIONS, MODELS, OUTCOMES
from table9_spanning import MODELS as BENCHMARKS
from table9_spanning import SUMMARY_ORDER, TEST_ASSETS

SZ, BGR = list(BENCHMARKS)

MATH_LABELS = {
    "basis_momentum": r"$\lambda_{BM}$", "basis": r"$\lambda_{B}$", "momentum": r"$\lambda_{M}$",
    "momentum_t2": r"$\lambda_{M^{T2}}$", "curv": r"$\lambda_{Curv}$",
    "dslope": r"$\lambda_{\Delta Slope}$",
}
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
COMPARABLE_ROWS = [  # post-1986 targets the paper actually reports
    ("Table 2 (7), nearby", "2", "nearby|(7)|basis_momentum", MATH_LABELS["basis_momentum"]),
    ("", "2", "nearby|(7)|basis", MATH_LABELS["basis"]),
    ("", "2", "nearby|(7)|momentum", MATH_LABELS["momentum"]),
    ("Table 2 (7), spreading", "2", "spreading|(7)|basis_momentum", MATH_LABELS["basis_momentum"]),
    ("", "2", "spreading|(7)|basis", MATH_LABELS["basis"]),
    ("", "2", "spreading|(7)|momentum", MATH_LABELS["momentum"]),
    ("Table 9, Szymanowska et al.", "9", f"{SZ}|bm_nb", r"$\alpha$ " + SHORT_FACTOR["bm_nb"]),
    ("", "9", f"{SZ}|bm_spr", r"$\alpha$ " + SHORT_FACTOR["bm_spr"]),
    ("Table 9, Bakshi--Gao--Rossi", "9", f"{BGR}|bm_nb", r"$\alpha$ " + SHORT_FACTOR["bm_nb"]),
    ("", "9", f"{BGR}|bm_spr", r"$\alpha$ " + SHORT_FACTOR["bm_spr"]),
]


def num(value, digits=2):
    """Fixed-decimal number with a typographic minus sign; blank for missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = f"{value:.{digits}f}"
    return r"\ensuremath{-}" + text[1:] if text.startswith("-") else text


def pval(p):
    """Bare p-value for a table cell, floored at 0.001."""
    return r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"


def pclause(p):
    """Complete clause for prose, e.g. p < 0.001 or p = 0.003, valid in any mode."""
    return r"\ensuremath{p<0.001}" if p < 0.001 else rf"\ensuremath{{p={p:.3f}}}"


def stars(t):
    """Two-sided normal significance stars for |t| (10/5/1%)."""
    level = sum(abs(t) >= c for c in (1.645, 1.96, 2.576))
    return f"$^{{{'*' * level}}}$" if level else ""


def tabular(spec, header, body):
    """Assemble a booktabs tabular from pre-formatted LaTeX rows."""
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\",
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular}", ""])


def row(*cells):
    """One tabular row."""
    return " & ".join(cells) + r" \\"


def _t2(table2, outcome, model, regressor, stat="coef"):
    hit = table2.loc[table2.outcome.eq(outcome) & table2.model.eq(model)
                     & table2.regressor.eq(regressor)]
    return hit.iloc[0][stat] if len(hit) else np.nan


def _alpha(spanning, model, asset, stat="alpha"):
    return spanning.loc[spanning.model.eq(model) & spanning.test_asset.eq(asset)].iloc[0][stat]


def _paper(comparison, sample, key, statistic, column="paper_value"):
    hit = comparison.loc[comparison.paper_sample.eq(sample) & comparison.key.eq(key)
                         & comparison.statistic.eq(statistic)]
    return hit.iloc[0][column]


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
            coefs = [num(_t2(subset, outcome, m, regressor)) for m in models]
            tvals = [f"({num(_t2(subset, outcome, m, regressor, 't_stat'))})"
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
                            *[num(_t2(table2, o, label, regressor)) for o in outcomes]))
            body.append(row("", *[f"({num(_t2(table2, o, label, regressor, 't_stat'))})"
                                  for o in outcomes]))
        body.append(row("$R^2$", *[num(_t2(table2, o, label, regressors[0], "r2")) for o in outcomes]))
        if label == "momentum split":
            body.append(row(r"$p$: $\lambda_M = -\lambda_{M^{T2}}$", *[pval(eq_p[o]) for o in outcomes]))
    return tabular("lrr", row("", "Nearby", "Spreading")[:-3], body)


def latex_panel_a(summary):
    """Table 9 Panel A: annualized factor moments."""
    body = [row(FACTOR_LABELS[f], num(summary.loc[f, "avg_ret"]), num(summary.loc[f, "std"]),
                num(summary.loc[f, "skew"]), num(summary.loc[f, "kurt"]),
                num(summary.loc[f, "ar1"]), f"{int(summary.loc[f, 'n_months'])}")
            for f in SUMMARY_ORDER]
    header = row("Factor", "Mean (\\%)", "SD (\\%)", "Skew.", "Kurt.", "AR(1)", "Months")[:-3]
    return tabular("lrrrrrr", header, body)


def latex_correlations(correlations):
    """Table 9 Panel A: lower-triangular factor correlations."""
    names = list(correlations.index)
    body = [row(SHORT_FACTOR[a], *[num(correlations.loc[a, b]) if j <= i else ""
                                   for j, b in enumerate(names)])
            for i, a in enumerate(names)]
    return tabular("l" + "r" * len(names), row("", *[SHORT_FACTOR[n] for n in names])[:-3], body)


def latex_table9(spanning, joint):
    """Table 9 Panel B: alphas, starred betas, R2 and joint tests per benchmark."""
    ncol = 4 + len(BENCHMARK_FACTORS)
    body = []
    for model, regressors in BENCHMARKS.items():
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


def latex_comparison(comparison):
    """Paper post-1986 targets beside our estimates (the only like-for-like rows)."""
    body = []
    for group, table, key, label in COMPARABLE_ROWS:
        stats = ("coef", "t_stat") if table == "2" else ("alpha", "t_alpha")
        values = [num(_paper(comparison, "post-1986", key, s, col))
                  for col in ("paper_value", "reproduced_value") for s in stats]
        body.append(row(group, label, *values))
    header = (r" & & \multicolumn{2}{c}{Paper, post-1986} & \multicolumn{2}{c}{This replication} \\"
              "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n" + row("", "", "Estimate", "$t$",
                                                                       "Estimate", "$t$")[:-3])
    return tabular("llrrrr", header, body)


def median_pct_gap(comparison, sample):
    """Median absolute percentage gap to nonzero paper values in one paper sample."""
    rows = comparison.loc[comparison.paper_sample.eq(sample) & comparison.paper_value.ne(0)]
    return float(((rows.reproduced_value - rows.paper_value).abs() / rows.paper_value.abs()).median() * 100)


def _restriction_sum(table2, outcome):
    """lambda_M + lambda_M^T2 from the momentum split (zero under the BM restriction)."""
    return (_t2(table2, outcome, "momentum split", "momentum")
            + _t2(table2, outcome, "momentum split", "momentum_t2"))


def findings_macros(table2, spanning, joint, eq_p, summary, comparison, sample_start, sample_end):
    """Every statistic quoted in the report prose, as preformatted LaTeX strings."""
    t2, cmp = table2, comparison
    paper_sum = (_paper(cmp, "full 1960-2014", "spreading|momentum split|momentum", "coef")
                 + _paper(cmp, "full 1960-2014", "spreading|momentum split|momentum_t2", "coef"))
    jsz = joint.loc[joint.model.eq(SZ)].iloc[0]
    jbgr = joint.loc[joint.model.eq(BGR)].iloc[0]
    n7 = t2.loc[t2.model.eq("(7)") & t2.outcome.eq("nearby")].iloc[0]
    macros = {
        "TabTwoSampleStart": sample_start, "TabTwoSampleEnd": sample_end,
        "TabTwoMonths": str(int(n7.n_months)), "TabTwoCommodities": str(int(n7.n_commodities)),
        "TabTwoNObs": f"{int(n7.n_obs):,}",
        "TabTwoBMNearby": num(_t2(t2, "nearby", "(7)", "basis_momentum")),
        "TabTwoBMNearbyT": num(_t2(t2, "nearby", "(7)", "basis_momentum", "t_stat")),
        "TabTwoBMSpread": num(_t2(t2, "spreading", "(7)", "basis_momentum")),
        "TabTwoBMSpreadT": num(_t2(t2, "spreading", "(7)", "basis_momentum", "t_stat")),
        "TabTwoBMEffectSD": num(_t2(t2, "nearby", "(4)", "basis_momentum", "effect_1sd")),
        "TabTwoBasisNearby": num(_t2(t2, "nearby", "(7)", "basis")),
        "TabTwoBasisNearbyT": num(_t2(t2, "nearby", "(7)", "basis", "t_stat")),
        "TabTwoBasisSpreadT": num(_t2(t2, "spreading", "(7)", "basis", "t_stat")),
        "TabTwoMomNearbyT": num(_t2(t2, "nearby", "(7)", "momentum", "t_stat")),
        "TabTwoMomSpreadT": num(_t2(t2, "spreading", "(7)", "momentum", "t_stat")),
        "TabTwoRestrictPNearby": pclause(eq_p["nearby"]),
        "TabTwoRestrictPSpread": pclause(eq_p["spreading"]),
        "TabTwoMomSumSpread": num(_restriction_sum(t2, "spreading")),
        "TabTwoCurvNearby": num(_t2(t2, "nearby", "curvature split", "curv")),
        "TabTwoCurvNearbyT": num(_t2(t2, "nearby", "curvature split", "curv", "t_stat")),
        "TabTwoDSlopeNearbyT": num(_t2(t2, "nearby", "curvature split", "dslope", "t_stat")),
        "PaperBMNearby": num(_paper(cmp, "post-1986", "nearby|(7)|basis_momentum", "coef")),
        "PaperBMNearbyT": num(_paper(cmp, "post-1986", "nearby|(7)|basis_momentum", "t_stat")),
        "PaperBMNearbyFullT": num(_paper(cmp, "full 1960-2014", "nearby|(7)|basis_momentum", "t_stat")),
        "PaperBMSpread": num(_paper(cmp, "post-1986", "spreading|(7)|basis_momentum", "coef")),
        "PaperBMSpreadT": num(_paper(cmp, "post-1986", "spreading|(7)|basis_momentum", "t_stat")),
        "PaperBasisNearby": num(_paper(cmp, "post-1986", "nearby|(7)|basis", "coef")),
        "PaperBasisNearbyT": num(_paper(cmp, "post-1986", "nearby|(7)|basis", "t_stat")),
        "PaperMomSumSpread": num(paper_sum),
        "PaperCurvNearby": num(_paper(cmp, "full 1960-2014", "nearby|curvature split|curv", "coef")),
        "TabNineBMMean": num(summary.loc["bm_nb", "avg_ret"]),
        "TabNineBMSD": num(summary.loc["bm_nb", "std"]),
        "TabNineBMSprMean": num(summary.loc["bm_spr", "avg_ret"]),
        "PaperNineBMMeanFull": num(_paper(cmp, "full 1960-2014", "summary|bm_nb", "avg_ret")),
        "TabNineAlphaNbSZ": num(_alpha(spanning, SZ, "bm_nb")),
        "TabNineAlphaNbSZT": num(_alpha(spanning, SZ, "bm_nb", "t_alpha")),
        "TabNineAlphaNbBGR": num(_alpha(spanning, BGR, "bm_nb")),
        "TabNineAlphaNbBGRT": num(_alpha(spanning, BGR, "bm_nb", "t_alpha")),
        "TabNineAlphaSprSZ": num(_alpha(spanning, SZ, "bm_spr")),
        "TabNineAlphaSprSZT": num(_alpha(spanning, SZ, "bm_spr", "t_alpha")),
        "TabNineAlphaSprBGR": num(_alpha(spanning, BGR, "bm_spr")),
        "TabNineAlphaSprBGRT": num(_alpha(spanning, BGR, "bm_spr", "t_alpha")),
        "PaperAlphaNbSZ": num(_paper(cmp, "post-1986", f"{SZ}|bm_nb", "alpha")),
        "PaperAlphaNbBGR": num(_paper(cmp, "post-1986", f"{BGR}|bm_nb", "alpha")),
        "TabNineGRSSZ": num(jsz.grs_f), "TabNineGRSPSZ": pclause(jsz.grs_p),
        "TabNineGRSBGR": num(jbgr.grs_f), "TabNineGRSPBGR": pclause(jbgr.grs_p),
        "TabNineWaldPSZ": pclause(jsz.hac_wald_p), "TabNineWaldPBGR": pclause(jbgr.hac_wald_p),
        "CompMedianGapPost": f"{median_pct_gap(cmp, 'post-1986'):.0f}",
        "CompMedianGapFull": f"{median_pct_gap(cmp, 'full 1960-2014'):.0f}",
    }
    return macros


def macro_file(macros):
    """``\\newcommand`` definitions, so a clash with another section's macro fails loudly."""
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n"
