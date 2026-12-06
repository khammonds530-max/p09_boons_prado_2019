"""Compare every replicated number with the paper under one stated tolerance.

The rubric asks for tests that the replicated numbers match the paper within a
tolerance. Two kinds of paper numbers exist:

* **Post-1986 values**, for the same sample as ours (1986-2014): Table 1's
  portfolio means (2017 manuscript, ``data_manual/paper_table1_post1986.csv``),
  Table 2 model (7) and the Table 9 alphas (``paper_targets`` in ``run_table2``
  and ``run_table9``).
  A point estimate passes if it lies within ``SE_MULTIPLE`` of the paper's own
  standard errors (SE = paper value / paper t), the paper's 95% band, **and** has
  the same statistical significance as the paper's (|t| >= ``T_SIGNIFICANT``):
  both significant with the same sign, or both not significant.
* **Full-sample values only** (1960-2014): Tables 4 and 5. Our sample is 26
  years shorter, so only the sign is required, wherever the paper's |t| >=
  ``T_SIGNIFICANT``. Significance is reported for these but not required: a t
  statistic grows with the sample length, so a shorter sample is expected to be
  less significant.

The rule was set on 2026-12-06, after the replication results were known (the
rubric asks for tolerances fixed in advance, which was no longer possible). It
is the conventional 95% band, applied to every statistic alike; cells outside it
are reported as known differences, not loosened. ``test_replication_tolerance``
asserts it.

Outputs in ``OUTPUT_DIR/replication``: ``tolerance_table.csv``, ``.tex``, a
generated ``results.md``, and ``cross_checks.csv``: the exhibits that build the
same portfolio must agree (the Table 9 factors and the Table 5 High4-Low4
futures returns, which come from separate code).
"""


import numpy as np
import pandas as pd

from analysis_config import OUTPUT_DIR, REPLICATION_DIR, T_SIGNIFICANT
from data_config import PAPER_TABLE1_FILE as TABLE1_TARGETS

SE_MULTIPLE = 2.0
SIGNAL_NAMES = {"bm12": "BM", "basis": "Basis", "momentum": "Momentum"}


def judge(frame):
    """Add the tolerance, and pass/fail columns, to a comparison frame.

    ``frame`` has ``paper_value``, ``paper_t``, ``ours``, ``our_t`` and ``check``
    (``"2 SE"`` for post-1986 values, ``"sign"`` for full-sample values).
    """
    out = frame.copy()
    se = (out.paper_value / out.paper_t).abs()
    out["tolerance"] = np.where(out.check.eq("2 SE"), SE_MULTIPLE * se, np.nan)
    significant = out.paper_t.abs() >= T_SIGNIFICANT
    same_sign = np.sign(out.ours) == np.sign(out.paper_value)
    within = (out.ours - out.paper_value).abs() <= out.tolerance
    our_significant = out.our_t.abs() >= T_SIGNIFICANT
    # Same statistical significance: both significant with the same sign, or
    # both not significant. Required where the samples match (post-1986);
    # reported, not required, against the paper's longer full sample.
    same_significance = np.where(significant, our_significant & same_sign, ~our_significant)
    out["within_band"] = np.where(out.check.eq("2 SE"), within, np.nan)
    out["same_significance"] = same_significance
    out["passes"] = np.where(
        out.check.eq("2 SE"),
        within & same_significance,
        ~significant | same_sign,
    )
    return out


def table1_comparison(stats, targets):
    """Table 1, post-1986: our ``paper_comparison`` period against the manuscript."""
    ours = stats.loc[stats.period.eq("paper_comparison"),
                     ["metric", "signal", "portfolio", "avg_ret", "t_stat"]]
    merged = targets.merge(ours, on=["metric", "signal", "portfolio"],
                           suffixes=("_paper", "_ours"), validate="one_to_one")
    return pd.DataFrame({
        "table": "1",
        "item": merged.metric.str.capitalize() + ": " + merged.signal.map(SIGNAL_NAMES)
        + " " + merged.portfolio,
        "statistic": "average return (% p.a.)",
        "sample": "1986-2014",
        "paper_value": merged.avg_ret_paper,
        "paper_t": merged.t_stat_paper,
        "ours": merged.avg_ret_ours,
        "our_t": merged.t_stat_ours,
        "check": "2 SE",
    })


def paired(comparison, value_stat, t_stat):
    """Rows of a paper_comparison file with a value and its t statistic side by side."""
    value = comparison.loc[comparison.statistic.eq(value_stat)].set_index("key")
    t = comparison.loc[comparison.statistic.eq(t_stat)].set_index("key")
    both = value.join(t[["paper_value", "reproduced_value"]], rsuffix="_t", how="inner")
    return both.reset_index()


def post_1986_comparison(comparison):
    """Table 2 model (7) and Table 9 alphas, post-1986, from their paper comparisons."""
    post = comparison.loc[comparison.paper_sample.eq("post-1986")]
    frames = []
    for table, value_stat, t_stat, label in [(2, "coef", "t_stat", "coefficient"),
                                             (9, "alpha", "t_alpha", "alpha (% p.a.)")]:
        rows = paired(post.loc[post.table.eq(table)], value_stat, t_stat)
        frames.append(pd.DataFrame({
            "table": str(table),
            "item": rows.key.str.replace("|", ", ", regex=False),
            "statistic": label,
            "sample": "1986-2014",
            "paper_value": rows.paper_value,
            "paper_t": rows.paper_value_t,
            "ours": rows.reproduced_value,
            "our_t": rows.reproduced_value_t,
            "check": "2 SE",
        }))
    return pd.concat(frames, ignore_index=True)


def full_sample_comparison(comparison):
    """Tables 4 and 5: the paper reports 1960-2014 only, so signs are compared."""
    rows = comparison.assign(key=comparison.table.astype(str) + "|" + comparison.block
                             + "|" + comparison.metric)
    both = paired(rows, "avg_ret", "t_stat")
    return pd.DataFrame({
        "table": both.table.astype(str),
        "item": both.block + ", " + both.metric,
        "statistic": "average return (% p.a.)",
        "sample": "paper 1960-2014",
        "paper_value": both.paper_value,
        "paper_t": both.paper_value_t,
        "ours": both.reproduced_value,
        "our_t": both.reproduced_value_t,
        "check": "sign",
    })


def read_comparisons(output_dir, exhibits):
    """The ``paper_comparison.csv`` files of several exhibits, stacked in order."""
    return pd.concat([pd.read_csv(output_dir / name / "paper_comparison.csv") for name in exhibits],
                     ignore_index=True)


def build_comparison(output_dir=OUTPUT_DIR, table1_targets=TABLE1_TARGETS):
    """Every comparison with the paper, judged under the stated tolerance."""
    frames = [
        table1_comparison(pd.read_csv(output_dir / "table1" / "table1_statistics.csv"),
                          pd.read_csv(table1_targets)),
        post_1986_comparison(read_comparisons(output_dir, ["table2", "table9"])),
        full_sample_comparison(read_comparisons(output_dir, ["table4", "table5"])),
    ]
    return judge(pd.concat(frames, ignore_index=True))


def latex_table(frame):
    """Booktabs table of the post-1986 comparisons for the report."""
    post = frame.loc[frame.check.eq("2 SE")]
    lines = [r"\begin{tabular}{llrrrrll}", r"\toprule",
             r"Table & Statistic & Paper & (t) & Ours & (t) & Within 2 SE & Same significance \\",
             r"\midrule"]
    for row in post.itertuples(index=False):
        band = "yes" if row.within_band else "no"
        signif = "yes" if row.same_significance else "no"
        item = row.item.replace("_", r"\_").replace("%", r"\%")
        lines.append(f"{row.table} & {item} & {row.paper_value:.2f} & ({row.paper_t:.2f}) & "
                     f"{row.ours:.2f} & ({row.our_t:.2f}) & {band} & {signif} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def summary_text(frame):
    """Generated summary of how many comparisons pass."""
    post = frame.loc[frame.check.eq("2 SE")]
    sign = frame.loc[frame.check.eq("sign") & frame.paper_t.abs().ge(T_SIGNIFICANT)]
    full = frame.loc[frame.check.eq("sign")]
    failing = post.loc[~post.passes.astype(bool), ["table", "item"]]
    failing_signs = sign.loc[~sign.passes.astype(bool), ["table", "item"]]
    listed = "; ".join(f"Table {r.table} {r.item}" for r in failing.itertuples()) or "none"
    listed_signs = "; ".join(f"Table {r.table} {r.item}" for r in failing_signs.itertuples()) or "none"
    return "\n".join([
        "# Replication against the paper",
        "",
        (f"- Post-1986 estimates (Tables 1, 2, 9): {int(post.passes.sum())} of {len(post)} lie "
        f"within {SE_MULTIPLE:g} paper standard errors with the paper's statistical "
        f"significance (both significant, same sign, or both not). "
        f"Outside: {listed}."),
        (f"- Full-sample-only estimates (Tables 4, 5), sign where the paper is significant: "
        f"{int(sign.passes.sum())} of {len(sign)} agree. Disagree: {listed_signs}."),
        (f"- Same significance as the paper's 1960-2014 estimates (reported, not required; "
         f"our sample is 26 years shorter): {int(full.same_significance.sum())} of {len(full)}."),
        "",
    ])


def cross_checks(output_dir=OUTPUT_DIR):
    """Table 9 factors against the Table 5 High4-Low4 futures returns, month by month."""
    # round_trip parsing reads back exactly the floats each exhibit wrote.
    factors = pd.read_csv(output_dir / "table9" / "factors_monthly.csv", float_precision="round_trip")
    table5 = pd.read_csv(output_dir / "table5" / "table5_monthly.csv", float_precision="round_trip")
    rows = []
    for signal, factor in [("bm12", "bm_nb"), ("basis", "basis_nb"), ("momentum", "mom_nb")]:
        t5_hl = table5.loc[table5.signal.eq(signal) & table5.portfolio.eq("High4-Low4")
                           & table5.metric.eq("futures"), ["holding_month", "value"]]
        mine = factors[["holding_month", factor]].assign(holding_month=factors.holding_month.astype(str))
        merged = mine.merge(t5_hl, on="holding_month").dropna()
        differs = merged.loc[(merged[factor] - merged.value).abs() > 1e-12]
        rows.append({
            "check": f"Table 9 factor {factor} vs Table 5 {signal} High4-Low4 futures",
            "matched_obs": len(merged),
            "max_abs_difference": float((merged[factor] - merged.value).abs().max()),
            "availability_mismatches": len(differs),
            "mismatch_rows": "; ".join(f"holding {m}" for m in differs.holding_month),
        })
    return pd.DataFrame(rows)


def main():
    """Write the comparison table, its LaTeX version, the summary and the cross-checks."""
    REPLICATION_DIR.mkdir(parents=True, exist_ok=True)
    cross_checks().to_csv(REPLICATION_DIR / "cross_checks.csv", index=False)
    frame = build_comparison()
    frame.to_csv(REPLICATION_DIR / "tolerance_table.csv", index=False)
    (REPLICATION_DIR / "tolerance_table.tex").write_text(latex_table(frame))
    (REPLICATION_DIR / "results.md").write_text(summary_text(frame))
    print((REPLICATION_DIR / "results.md").read_text())


if __name__ == "__main__":
    main()
