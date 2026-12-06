"""Build Table 5 (IA.XV): basis-momentum returns decomposed into spot and roll.

Decomposes each commodity's first-nearby return into spot and roll on the
exact roll date (from the clean contract files), sorts on the shared signals
with ``table5``, and writes to ``TABLE5_DIR``: coverage and roll-event
diagnostics, monthly portfolio components, memberships, statistics, the
portfolio identity audit, Table 5 (CSV, LaTeX, HTML, PNG), the paper
comparison, ``results.md``, the report macros and provenance. The components
are saved to ``TABLE5_DATA_DIR``.

Paper targets are transcribed for comparison only; they are never used to
choose filters.
"""

import json

import numpy as np
import pandas as pd

from analysis_config import OVERLAP_MODE, SAMPLE_END, SAMPLE_START, TSTAT_METHOD
from analysis_config import TABLE5_DATA_DIR as DATA_DIR
from analysis_config import TABLE5_DIR as OUTPUT_DIR
from build_futures_dataset import load, to_parquet
from data_config import (
    MANIFEST_FILE,
    PANEL_FILE,
    RETURNS_FILE,
    SIGNALS_FILE,
    UNIVERSE_FILE,
    clean_path,
)
from exhibit_tools import code_hashes, file_hash, render_with_preview, within_sample
from portfolio_sorts import summarize
from table5 import decomposition, table5_series

COLS5 = [
    ("bm12", "High4"),
    ("bm12", "Mid"),
    ("bm12", "Low4"),
    ("bm12", "High4-Low4"),
    ("basis", "High4-Low4"),
    ("momentum", "High4-Low4"),
]


def build_components():
    """Spot/roll components for every commodity, from its clean contract file.

    Also writes the coverage and roll-event diagnostics, and saves the
    components to ``TABLE5_DATA_DIR``.
    """
    components, diagnostics = [], []

    shared_panel = load(PANEL_FILE)
    shared_returns = load(RETURNS_FILE)

    for row in pd.read_csv(UNIVERSE_FILE).itertuples(index=False):
        path = clean_path(row.ticker)

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `doit futures_clean`."
            )

        raw = pd.read_parquet(path)

        if raw.duplicated(["futcode", "date_"]).any():
            raise ValueError(
                f"Duplicate contract-date: {row.commodity}"
            )

        panel = shared_panel.loc[
            shared_panel["ticker"].eq(row.ticker)
        ].copy()

        ret = shared_returns.loc[
            shared_returns["ticker"].eq(row.ticker)
        ].copy()

        if panel.empty or ret.empty:
            raise ValueError(
                f"Missing shared data for {row.commodity}"
            )

        # Nonpositive prices cannot be used in decomposition.
        ret.loc[
            ret.settlement.le(0) | ret.next_settlement.le(0),
            "monthly_return"
        ] = np.nan

        comp = decomposition(raw, panel, ret)
        components.append(comp)
        diagnostics.append(
            {
                "commodity": row.commodity,
                "ticker": row.ticker,
                "raw_rows": len(raw),
                "first_raw_date": str(raw.date_.min()),
                "last_raw_date": str(raw.date_.max()),
                "panel_months": panel.month.nunique(),
                "valid_returns": ret.monthly_return.notna().sum(),
                "missing_returns": ret.monthly_return.isna().sum(),
                "nonpositive_initial_prices": ret.settlement.le(0).sum(),
                "expected_rolls": comp.is_roll.sum(),
                "missing_roll": comp.roll_return.isna().sum(),
                "unexpected_contract_changes": comp.roll_status.eq(
                    "unexpected_contract_change"
                ).sum(),
            }
        )
    comp = pd.concat(components, ignore_index=True)
    comp["month"] = pd.PeriodIndex(comp.month, freq="M")
    to_parquet(comp, DATA_DIR / "components.parquet")
    pd.DataFrame(diagnostics).to_csv(
        OUTPUT_DIR / "coverage_diagnostics.csv", index=False
    )
    comp.loc[comp.roll_status.ne("ok")].to_csv(
        OUTPUT_DIR / "roll_event_diagnostics.csv", index=False
    )
    return comp


def display_table5(stats5):
    """Match the supplied table layout; blanks mean unreported, not zero."""
    rows5 = []
    labels = [f"{signal}: {portfolio}" for signal, portfolio in COLS5]
    for metric in ["futures", "spot", "roll"]:
        for statistic, label in [("avg_ret", "Avg. ret. (%)"), ("t_stat", "(t)")]:
            row = {
                "Component": metric if statistic == "avg_ret" else "",
                "Statistic": label,
            }
            for (signal, portfolio), column in zip(COLS5, labels):
                selected = stats5.loc[
                    stats5.signal.eq(signal)
                    & stats5.portfolio.eq(portfolio)
                    & stats5.metric.eq(metric)
                ]
                v = f"{selected.iloc[0][statistic]:.2f}" if len(selected) else ""
                row[column] = f"({v})" if statistic == "t_stat" and v else v
            rows5.append(row)
    return pd.DataFrame(rows5)


def paper_targets():
    """Transcribe only supplied screenshot targets; never use them to tune data."""
    rows = []
    values5 = {
        "futures": [
            [15.60, 6.35],
            [5.02, 2.49],
            [-2.78, -1.19],
            [18.38, 6.73],
            [-10.61, -3.88],
            [15.02, 4.61],
        ],
        "spot": [
            [4.99, 1.98],
            [9.45, 4.69],
            [7.82, 3.17],
            [-2.83, -0.98],
            [37.92, 12.88],
            [-7.54, -2.25],
        ],
        "roll": [
            [11.95, 11.54],
            [-4.08, -9.64],
            [-9.57, -13.33],
            [21.53, 17.37],
            [-48.90, -35.03],
            [23.05, 20.15],
        ],
    }
    for metric, values in values5.items():
        for (signal, portfolio), numbers in zip(COLS5, values):
            for statistic, value in zip(["avg_ret", "t_stat"], numbers):
                rows.append(
                    {
                        "table": 5,
                        "block": f"{signal}:{portfolio}",
                        "metric": metric,
                        "statistic": statistic,
                        "paper_value": value,
                    }
                )
    return pd.DataFrame(rows)


def compare_targets(stats5):
    """Export differences as diagnostics, not full-history equality assertions."""
    target = paper_targets()
    actual = []
    for row in target.itertuples(index=False):
        signal, portfolio = row.block.split(":")
        selected = stats5.loc[
            stats5.signal.eq(signal)
            & stats5.portfolio.eq(portfolio)
            & stats5.metric.eq(row.metric)
        ]
        actual.append(selected.iloc[0][row.statistic] if len(selected) else np.nan)
    target["reproduced_value"] = actual
    target["difference"] = target.reproduced_value - target.paper_value
    target["comparison_status"] = (
        "different source/sample; diagnostic, not exact-match pass/fail"
    )
    target.to_csv(OUTPUT_DIR / "paper_comparison.csv", index=False)


def main():
    """Components, monthly audit trails, the display table, comparison and provenance."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comp = build_components()
    signals = load(SIGNALS_FILE).rename(columns={"basis_momentum": "bm12"})
    ts5, members5 = table5_series(signals, comp)
    if ts5.empty:
        raise RuntimeError("Insufficient signal histories/universe to form Table 5 portfolios.")
    ts5 = within_sample(ts5)
    members5["holding_month"] = (pd.PeriodIndex(members5.month, freq="M") + 1).astype(str)
    members5 = within_sample(members5)
    stats5 = summarize(ts5, ["signal", "portfolio", "metric"])
    for name, frame in [
        ("table5_monthly", ts5),
        ("table5_memberships", members5),
        ("table5_statistics", stats5),
    ]:
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    table5 = display_table5(stats5)
    compare_targets(stats5)
    # Audit identity AFTER aggregation, with predeclared floating-point tolerance.
    audit = ts5.pivot(
        index=["month", "signal", "portfolio"], columns="metric", values="value"
    ).dropna()
    residual = audit.futures - audit.spot - audit.roll - audit.cross_term
    if not np.allclose(residual, 0, atol=1e-12, rtol=0):
        raise AssertionError("Portfolio decomposition identity failed")
    audit["identity_residual"] = residual
    audit.to_csv(OUTPUT_DIR / "decomposition_identity_audit.csv")
    valid5 = ts5.loc[ts5.value.notna()]
    subtitle = f"Holding months {SAMPLE_START} to {SAMPLE_END}; WRDS substituted sample; iid t statistics"
    render_with_preview(table5, OUTPUT_DIR / "table5", 5, subtitle)
    manifest = {
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "t_stat_method": TSTAT_METHOD,
        "overlap_mode": OVERLAP_MODE,
        "table5_first": str(valid5.holding_month.min()),
        "table5_last": str(valid5.holding_month.max()),
        "max_portfolio_identity_error": float(residual.abs().max()),
        "input_manifest_sha256": file_hash(MANIFEST_FILE),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "code_hashes": code_hashes([
            "src/table5.py", "src/run_table5.py", "src/portfolio_sorts.py",
            "src/exhibit_tools.py", "src/analysis_config.py",
            "src/build_futures_panel.py", "src/build_futures_returns.py",
            "src/build_futures_signals.py", "src/build_futures_dataset.py",
            "src/pull_datastream_futures.py", "src/clean_datastream_futures.py",
            "data_manual/datastream_series.csv", "data_manual/commodity_universe.csv",
        ]),
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    hl = stats5.loc[
        stats5.signal.eq("bm12") & stats5.portfolio.eq("High4-Low4")
    ].set_index("metric")
    findings = (
        f"# Table 5: WRDS replication results\n\n"
        f"Evaluation window: {SAMPLE_START} through {SAMPLE_END}; actual holding months "
        f"{manifest['table5_first']} through {manifest['table5_last']}. "
        f"BM High4-Low4 has {int(hl.loc['futures', 'n_months'])} valid months.\n\n"
        f"Annualized BM High4-Low4 futures return is {hl.loc['futures', 'avg_ret']:.2f}% "
        f"(iid t={hl.loc['futures', 't_stat']:.2f}); roll is {hl.loc['roll', 'avg_ret']:.2f}% "
        f"(t={hl.loc['roll', 't_stat']:.2f}); spot is {hl.loc['spot', 'avg_ret']:.2f}% "
        f"(t={hl.loc['spot', 't_stat']:.2f}). The substituted historical sample supports the "
        "roll-driven interpretation; this is not an out-of-sample trading-performance claim.\n\n"
        f"Maximum portfolio decomposition residual: {manifest['max_portfolio_identity_error']:.2e}.\n\n"
        "The paper uses 1960-08 through 2014-02 and CRB/FII; this run uses WRDS and a shorter, "
        "unbalanced universe. Gasoline is spliced from HU to RBOB in 2007; copper starts in 1988; rough rice starts "
        "in 1986. See coverage_diagnostics.csv and roll_event_diagnostics.csv. Anomalous "
        "contract changes are not assumed to be scheduled rolls. No exact-match claim is made. "
        "Signed overlap is the main convention; unsigned overlap and HAC(1) are sensitivities.\n"
    )
    (OUTPUT_DIR / "results.md").write_text(findings)
    macros = "\n".join(
        f"\\newcommand{{\\{name}}}{{{hl.loc[metric, stat]:.2f}}}"
        for name, metric, stat in [
            ("TabFiveFutures", "futures", "avg_ret"),
            ("TabFiveRoll", "roll", "avg_ret"),
            ("TabFiveSpot", "spot", "avg_ret"),
            ("TabFiveFuturesT", "futures", "t_stat"),
        ]
    )
    (OUTPUT_DIR / "table5_macros.tex").write_text(macros + "\n")
    print(table5.to_string(index=False))
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
