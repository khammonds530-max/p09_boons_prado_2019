"""Build Table 4 (IA.XI): basis-momentum between farther-maturity contracts.

Reads the shared futures signals (bm12, bm23, bm34) and returns, forms the
sorts with ``table4``, and writes to ``TABLE4_DIR``: monthly portfolio
returns, memberships, statistics, Table 4 (CSV, LaTeX, HTML, PNG), the paper
comparison and provenance.

Paper targets are transcribed for comparison only; they are never used to
choose filters.
"""

import json

import numpy as np
import pandas as pd

from analysis_config import OVERLAP_MODE, SAMPLE_END, SAMPLE_START, TSTAT_METHOD
from analysis_config import TABLE4_DIR as OUTPUT_DIR
from build_futures_dataset import load
from data_config import MANIFEST_FILE, RETURNS_FILE, SIGNALS_FILE
from exhibit_tools import code_hashes, file_hash, render_with_preview, within_sample
from portfolio_sorts import summarize
from table4 import table4_series

BLOCKS = ["bm12", "bm23", "bm23|bm12", "bm34", "bm34|bm12"]
METRICS4 = ["R2", "R2-R3", "R3", "R3-R4"]


def display_table4(stats4):
    """Match the supplied table blocks; blanks mean unreported, not zero."""
    rows4 = []
    for block in BLOCKS:
        subset = stats4.loc[stats4.block.eq(block)].set_index("metric")
        for statistic, label in [
            ("avg_ret", "Avg. ret. (%)"),
            ("t_stat", "(t)"),
            ("sharpe", "Sharpe"),
        ]:
            values = {
                metric: (
                    f"{subset.loc[metric, statistic]:.2f}"
                    if metric in subset.index
                    else ""
                )
                for metric in METRICS4
            }
            if statistic == "t_stat":
                values = {k: f"({v})" if v else "" for k, v in values.items()}
            n = int(subset.n_months.max()) if len(subset) else 0
            rows4.append(
                dict(
                    Sort=f"{block} (N<={n})" if statistic == "avg_ret" else "",
                    Statistic=label,
                    **values,
                )
            )
    return pd.DataFrame(rows4)


def paper_targets():
    """Transcribe only supplied screenshot targets; never use them to tune data."""
    rows = []
    values4 = {
        "bm12": [
            [14.55, 5.88, 0.80],
            [2.31, 4.57, 0.63],
            [12.42, 5.35, 0.73],
            [0.98, 2.06, 0.32],
        ],
        "bm23": [[16.46, 6.75, 0.92], [2.52, 5, 0.68]],
        "bm23|bm12": [[7.43, 1.85, 0.42], [1.58, 1.94, 0.44]],
        "bm34": [[11.96, 4.85, 0.71], [0.91, 1.89, 0.28]],
        "bm34|bm12": [[11.52, 3.69, 0.67], [0.57, 0.97, 0.18]],
    }
    for block, values in values4.items():
        columns = (
            METRICS4
            if block == "bm12"
            else (METRICS4[:2] if "bm23" in block else METRICS4[2:])
        )
        for column, numbers in zip(columns, values):
            for statistic, value in zip(["avg_ret", "t_stat", "sharpe"], numbers):
                rows.append(
                    {
                        "table": 4,
                        "block": block,
                        "metric": column,
                        "statistic": statistic,
                        "paper_value": value,
                    }
                )
    return pd.DataFrame(rows)


def compare_targets(stats4):
    """Export differences as diagnostics, not full-history equality assertions."""
    target = paper_targets()
    actual = []
    for row in target.itertuples(index=False):
        selected = stats4.loc[stats4.block.eq(row.block) & stats4.metric.eq(row.metric)]
        actual.append(selected.iloc[0][row.statistic] if len(selected) else np.nan)
    target["reproduced_value"] = actual
    target["difference"] = target.reproduced_value - target.paper_value
    target["comparison_status"] = (
        "different source/sample; diagnostic, not exact-match pass/fail"
    )
    target.to_csv(OUTPUT_DIR / "paper_comparison.csv", index=False)


def main():
    """Monthly audit trail, statistics, the display table, comparison and provenance."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    signals = load(SIGNALS_FILE).rename(columns={"basis_momentum": "bm12"})
    ts4, members4 = table4_series(signals, load(RETURNS_FILE))
    if ts4.empty:
        raise RuntimeError("Insufficient signal histories/universe to form Table 4 portfolios.")
    ts4 = within_sample(ts4)
    members4["holding_month"] = (pd.PeriodIndex(members4.month, freq="M") + 1).astype(str)
    members4 = within_sample(members4)
    stats4 = summarize(ts4, ["block", "metric"])
    for name, frame in [
        ("table4_monthly", ts4),
        ("table4_memberships", members4),
        ("table4_statistics", stats4),
    ]:
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    stats4.loc[~stats4.block.str.contains("sensitivity")].to_csv(
        OUTPUT_DIR / "table4_main_statistics.csv", index=False
    )
    compare_targets(stats4)
    valid4 = ts4.loc[ts4.value.notna()]
    subtitle = f"Holding months {SAMPLE_START} to {SAMPLE_END}; WRDS substituted sample; iid t statistics"
    table4 = display_table4(stats4)
    render_with_preview(table4, OUTPUT_DIR / "table4", 4, subtitle)
    manifest = {
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "t_stat_method": TSTAT_METHOD,
        "overlap_mode": OVERLAP_MODE,
        "table4_first": str(valid4.holding_month.min()),
        "table4_last": str(valid4.holding_month.max()),
        "input_manifest_sha256": file_hash(MANIFEST_FILE),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "code_hashes": code_hashes([
            "src/table4.py", "src/run_table4.py", "src/portfolio_sorts.py",
            "src/exhibit_tools.py", "src/analysis_config.py",
            "src/build_futures_panel.py", "src/build_futures_returns.py",
            "src/build_futures_signals.py", "src/build_futures_dataset.py",
            "data_manual/commodity_universe.csv",
        ]),
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(table4.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
