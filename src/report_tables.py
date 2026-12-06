"""Generate the numbers and tables the LaTeX report quotes.

The rubric requires every statistic in the report to come from code. The
replication sections already read macros written by their own exhibits
(``table2_macros.tex``, ``table9_macros.tex``, ``table5_macros.tex`` and
``update_macros.tex`` in their output folders). This script writes the rest
from the generated CSV outputs:

- ``report_macros.tex``: data coverage, validation, comparison with the paper,
  the basis diagnostic and the extension, as ``\\Rpt...`` macros, and the
  median gap to the paper across Tables 2 and 9 (``\\Comp...``);
- ``paper_comparison_post1986.tex``: the like-for-like Table 2 and Table 9
  rows beside the paper's post-1986 estimates;
- ``overview_table.tex``: Table IA.1 (commodities, sample start, mean returns);
- ``validation_table.tex``: Datastream against Databento, per commodity;
- ``table1_layout.tex``: Table 1 for 1986-2014 in the paper's layout;
- ``extension_costs_table.tex`` and ``current_positions_table.tex``.

Outputs go to ``OUTPUT_DIR/report``.
"""


import pandas as pd

from analysis_config import DATA_DIR, OUTPUT_DIR, REPORT_DIR, T_SIGNIFICANT
from data_config import PAPER_TABLE1_FILE as TABLE1_TARGETS
from exhibit_tools import num, paper_value
from exhibit_tools import row as tex_row
from exhibit_tools import tabular as booktabs
from run_table2 import MATH_LABELS
from run_table9 import BGR, SHORT_FACTOR, SZ
from settings import END_DATE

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


def tex_escape(text):
    """Escape LaTeX special characters in a plain string."""
    for char, repl in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                       ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        text = text.replace(char, repl)
    return text


def macro(name, value):
    """One ``\\newcommand`` line; numbers and text are written as given."""
    return rf"\newcommand{{\{name}}}{{{value}}}"


def tabular(columns, rows, align):
    """A booktabs tabular from a header list and rows of strings."""
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(columns) + r" \\",
             r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def overview_table(overview):
    """Table IA.1: one row per commodity, ordered by exchange and name."""
    data = overview.rename(columns={
        "Commodity": "commodity", "Exchange": "exchange", "Sample Start": "start",
        "Months": "months", "Mean Nearby Return (%)": "nearby",
        "Mean Spreading Return (%)": "spreading",
    }).sort_values(["exchange", "commodity"])
    rows = [[tex_escape(r.commodity), tex_escape(r.exchange), str(r.start), f"{r.months:d}",
             f"{12 * r.nearby:.2f}", f"{12 * r.spreading:.2f}"]
            for r in data.itertuples(index=False)]
    return tabular(["Commodity", "Exchange", "First month", "Months",
                    "Nearby (\\% p.a.)", "Spreading (\\% p.a.)"], rows, "llcrrr")


def validation_table(validation):
    """Datastream against Databento: agreement per CME commodity."""
    rows = [[tex_escape(r.commodity), f"{r.databento_unit_factor:g}", f"{r.matched_prices:,}",
             f"{100 * r.share_prices_within:.1f}", f"{r.matched_months:d}",
             f"{100 * r.share_same_contract:.1f}", f"{100 * r.share_returns_within:.1f}",
             f"{r.return_correlation:.4f}", "yes" if r.passes else "no"]
            for r in validation.itertuples(index=False)]
    return tabular(["Commodity", "Unit", "Prices", "Within (\\%)", "Months",
                    "Same contract (\\%)", "Returns within (\\%)", "Corr.", "Passes"],
                   rows, "lrrrrrrrl")


def table1_layout(stats, targets):
    """Table 1 in the paper's layout for 1986-02 to 2014-02, with the paper's values."""
    ours = stats.loc[stats.period.eq("paper_comparison")]
    columns = [("bm12", "High4"), ("bm12", "Mid"), ("bm12", "Low4"), ("bm12", "High4-Low4"),
               ("basis", "High4-Low4"), ("momentum", "High4-Low4")]
    rows = []
    for metric, label in [("nearby", "Nearby"), ("spreading", "Spreading")]:
        rows.append([rf"\multicolumn{{7}}{{l}}{{\textit{{{label} returns}}}}"])
        for source, frame in [("Ours", ours), ("Paper", targets)]:
            pick = frame.loc[frame.metric.eq(metric)].set_index(["signal", "portfolio"])
            rows.append([f"{source}: avg."] + [f"{pick.loc[c, 'avg_ret']:.2f}" for c in columns])
            rows.append([r"\quad ($t$)"] + [f"({pick.loc[c, 't_stat']:.2f})" for c in columns])
    header = ["", "BM High4", "BM Mid", "BM Low4", "BM H4$-$L4", "Basis H4$-$L4", "Mom. H4$-$L4"]
    return tabular(header, rows, "lrrrrrr")


def costs_table(grid):
    """Extension: gross and net returns and break-even costs, per period."""
    rows = []
    for (period, metric), group in grid.groupby(["period", "metric"], sort=False):
        g = group.set_index("cost_bps")
        rows.append([period, metric, f"{g.loc[0, 'avg_ret']:.2f}", f"{g.loc[10, 'avg_ret']:.2f}",
                     f"{g.loc[0, 'break_even_bps']:.0f}", f"{g.loc[0, 'avg_monthly_turnover']:.2f}",
                     f"{100 * g.loc[0, 'avg_monthly_roll_turnover'] / g.loc[0, 'avg_monthly_turnover']:.0f}"])
    return tabular(["Period", "Return", "Gross (\\%)", "Net of 10 bps (\\%)", "Break-even (bps)",
                    "Turnover", "From rolls (\\%)"], rows, "llrrrrr")


def positions_table(positions):
    """Extension: the High4 and Low4 portfolios formed in the latest month."""
    bm = positions.loc[positions.signal.eq("bm12") & positions.portfolio.isin(["High4", "Low4"])]
    rows = [[r.portfolio, f"{r.rank:d}", tex_escape(r.commodity), f"{r.signal_value:.3f}"]
            for r in bm.itertuples(index=False)]
    return tabular(["Portfolio", "Rank", "Commodity", "Basis-momentum"], rows, "lrlr")


# ---------------------------------------------------------------------------
# Macros
# ---------------------------------------------------------------------------


def stat_row(stats, period, signal, portfolio, metric):
    """One row of Table 1's Table 1 statistics."""
    return stats.loc[stats.period.eq(period) & stats.signal.eq(signal)
                     & stats.portfolio.eq(portfolio) & stats.metric.eq(metric)].iloc[0]


def all_macros(o):
    """Every ``\\Rpt`` macro, from a dict of loaded outputs."""
    end = pd.Period(END_DATE, freq="M")
    sources, validation, tolerance = o["sources"], o["validation"], o["tolerance"]
    cme = sources.loc[sources.databento_from.notna()]
    post = tolerance.loc[tolerance.check.eq("2 SE")]
    sign = tolerance.loc[tolerance.check.eq("sign") & tolerance.paper_t.abs().ge(T_SIGNIFICANT)]
    stats, diag, grid = o["table1"], o["diagnostic"], o["costs"]
    ep, robust = o["episode"].iloc[0], o["robust"]
    positions = o["positions"].loc[o["positions"].signal.eq("bm12")]
    full = grid.loc[grid.period.eq("Full sample") & grid.cost_bps.eq(0)].set_index("metric")
    paper_cost = grid.loc[grid.period.eq("Paper sample")].set_index(["metric", "cost_bps"])
    rnb = robust.loc[robust.period.eq("Paper sample") & robust.metric.eq("nearby")
                     & ~robust.kind.eq("baseline")]
    contributions = o["contributions"]
    worst = contributions.nsmallest(1, "contribution").iloc[0]
    legs = contributions.groupby("portfolio").contribution.sum()
    bm_nb = stat_row(stats, "paper_comparison", "bm12", "High4-Low4", "nearby")
    bm_spr = stat_row(stats, "paper_comparison", "bm12", "High4-Low4", "spreading")
    basis_spr = stat_row(stats, "paper_comparison", "basis", "High4-Low4", "spreading")
    seasonal = diag.loc[diag.commodities.str.startswith("Without the 5 seasonal")].iloc[0]
    rice = validation.loc[validation.databento_unit_factor.ne(1.0)]
    names = ", ".join
    out = [
        "% Generated by src/report_tables.py; do not edit.",
        macro("RptEndMonth", end.strftime("%B %Y")),
        macro("RptNCommodities", len(sources)),
        macro("RptNCME", len(cme)),
        macro("RptNICE", len(sources) - len(cme)),
        macro("RptSwitchMonth", pd.Period(cme.datastream_through.iloc[0], "M").strftime("%B %Y")),
        macro("RptDatabentoFrom", pd.Period(cme.databento_from.iloc[0], "M").strftime("%B %Y")),
        macro("RptValPass", int(validation.passes.sum())),
        macro("RptValN", len(validation)),
        macro("RptValPrices", f"{int(validation.matched_prices.sum()):,}"),
        macro("RptValMonths", f"{int(validation.matched_months.sum()):,}"),
        macro("RptValMinPriceShare", f"{100 * validation.share_prices_within.min():.1f}"),
        macro("RptValMinReturnShare", f"{100 * validation.share_returns_within.min():.1f}"),
        macro("RptValMinSameContract", f"{100 * validation.share_same_contract.min():.1f}"),
        macro("RptValMinCorr", f"{validation.return_correlation.min():.4f}"),
        macro("RptValUnitCommodities", names(rice.commodity) or "none"),
        macro("RptTolPostPass", int(post.passes.sum())),
        macro("RptTolPostN", len(post)),
        macro("RptTolSignPass", int(sign.passes.sum())),
        macro("RptTolSignN", len(sign)),
        macro("RptTOneBMNearby", f"{bm_nb.avg_ret:.2f}"),
        macro("RptTOneBMNearbyT", f"{bm_nb.t_stat:.2f}"),
        macro("RptTOneBMSpread", f"{bm_spr.avg_ret:.2f}"),
        macro("RptTOneBMSpreadT", f"{bm_spr.t_stat:.2f}"),
        macro("RptTOneBasisSpread", f"{basis_spr.avg_ret:.2f}"),
        macro("RptTOneBasisSpreadT", f"{basis_spr.t_stat:.2f}"),
        macro("RptDiagSeasonalSpread", f"{seasonal.spreading:.2f}"),
        macro("RptDiagSeasonalSpreadT", f"{seasonal.spreading_t:.2f}"),
        macro("RptDiagSeasonalNearby", f"{seasonal.nearby:.2f}"),
        macro("RptPosFormed", pd.Period(positions.month.iloc[0], "M").strftime("%B %Y")),
        macro("RptPosHeld", pd.Period(positions.holding_month.iloc[0], "M").strftime("%B %Y")),
        macro("RptPosLong", names(positions.loc[positions.portfolio.eq("High4"), "commodity"])),
        macro("RptPosShort", names(positions.loc[positions.portfolio.eq("Low4"), "commodity"])),
        macro("RptBreakEvenNearby", f"{full.loc['nearby', 'break_even_bps']:.0f}"),
        macro("RptBreakEvenSpread", f"{full.loc['spreading', 'break_even_bps']:.0f}"),
        macro("RptRollShare", f"{100 * full.loc['nearby', 'avg_monthly_roll_turnover'] / full.loc['nearby', 'avg_monthly_turnover']:.0f}"),
        macro("RptSpreadGross", f"{paper_cost.loc[('spreading', 0), 'avg_ret']:.2f}"),
        macro("RptSpreadNetTen", f"{paper_cost.loc[('spreading', 10), 'avg_ret']:.2f}"),
        macro("RptRobustMin", f"{rnb.avg_ret.min():.2f}"),
        macro("RptRobustMax", f"{rnb.avg_ret.max():.2f}"),
        macro("RptRobustMinT", f"{rnb.t_stat.min():.2f}"),
        macro("RptRobustWorst", tex_escape(rnb.loc[rnb.avg_ret.idxmin(), "label"].replace("Without ", ""))),
        macro("RptDDPeak", pd.Period(ep.peak, "M").strftime("%B %Y")),
        macro("RptDDTrough", pd.Period(ep.trough, "M").strftime("%B %Y")),
        macro("RptDDDepth", f"{-100 * ep.depth:.0f}"),
        macro("RptDDRecovery", pd.Period(ep.recovery, "M").strftime("%B %Y")
              if isinstance(ep.recovery, str) else "not yet"),
        macro("RptDDLongLeg", f"{100 * legs.get('High4', 0):.0f}"),
        macro("RptDDShortLeg", f"{100 * legs.get('Low4', 0):.0f}"),
        macro("RptDDWorstName", tex_escape(worst.commodity)),
        macro("RptDDWorstSide", "short" if worst.portfolio == "Low4" else "long"),
        macro("RptDDWorstPP", f"{-100 * worst.contribution:.0f}"),
    ]
    return "\n".join(out) + "\n"


def paper_comparison_table(comparison):
    """Paper post-1986 targets beside our estimates (the only like-for-like rows)."""
    body = []
    for group, table, key, label in COMPARABLE_ROWS:
        stats = ("coef", "t_stat") if table == "2" else ("alpha", "t_alpha")
        values = [num(paper_value(comparison, "post-1986", key, s, col))
                  for col in ("paper_value", "reproduced_value") for s in stats]
        body.append(tex_row(group, label, *values))
    header = (r" & & \multicolumn{2}{c}{Paper, post-1986} & \multicolumn{2}{c}{This replication} \\"
              "\n" r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n" + tex_row("", "", "Estimate", "$t$",
                                                                         "Estimate", "$t$")[:-3])
    return booktabs("llrrrr", header, body)


def median_pct_gap(comparison, sample):
    """Median absolute percentage gap to nonzero paper values in one paper sample."""
    rows = comparison.loc[comparison.paper_sample.eq(sample) & comparison.paper_value.ne(0)]
    return float(((rows.reproduced_value - rows.paper_value).abs() / rows.paper_value.abs()).median() * 100)


def comparison_macros(comparison):
    """Median gap to the paper across the Table 2 and Table 9 comparisons."""
    return "\n".join([
        macro("CompMedianGapPost", f"{median_pct_gap(comparison, 'post-1986'):.0f}"),
        macro("CompMedianGapFull", f"{median_pct_gap(comparison, 'full 1960-2014'):.0f}"),
    ]) + "\n"


def load_outputs():
    """Every generated output the report tables and macros read."""
    ext = OUTPUT_DIR / "extension"
    return {
        "sources": pd.read_csv(DATA_DIR / "futures" / "sources.csv"),
        "overview": pd.read_csv(OUTPUT_DIR / "commodity_overview.csv"),
        "validation": pd.read_csv(OUTPUT_DIR / "validation" / "databento_validation.csv"),
        "tolerance": pd.read_csv(OUTPUT_DIR / "replication" / "tolerance_table.csv"),
        "diagnostic": pd.read_csv(OUTPUT_DIR / "replication" / "basis_spreading_diagnostic.csv"),
        "table1": pd.read_csv(OUTPUT_DIR / "table1" / "table1_statistics.csv"),
        "comparison": pd.concat([pd.read_csv(OUTPUT_DIR / name / "paper_comparison.csv")
                                 for name in ["table2", "table9"]], ignore_index=True),
        "targets": pd.read_csv(TABLE1_TARGETS),
        "costs": pd.read_csv(ext / "costs_net_returns.csv"),
        "episode": pd.read_csv(ext / "case_study_drawdown.csv"),
        "contributions": pd.read_csv(ext / "case_study_contributions.csv"),
        "robust": pd.read_csv(ext / "robustness_exclusions.csv"),
        "positions": pd.read_csv(ext / "monitor_current_positions.csv", dtype={"month": str,
                                                                              "holding_month": str}),
    }


def main():
    """Write the report macros and tables."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    o = load_outputs()
    files = {
        "report_macros.tex": all_macros(o) + comparison_macros(o["comparison"]),
        "paper_comparison_post1986.tex": paper_comparison_table(o["comparison"]),
        "overview_table.tex": overview_table(o["overview"]),
        "validation_table.tex": validation_table(o["validation"]),
        "table1_layout.tex": table1_layout(o["table1"], o["targets"]),
        "extension_costs_table.tex": costs_table(o["costs"]),
        "current_positions_table.tex": positions_table(o["positions"]),
    }
    for name, text in files.items():
        (REPORT_DIR / name).write_text(text)
    print(f"Wrote {len(files)} files to {REPORT_DIR}")


if __name__ == "__main__":
    main()
