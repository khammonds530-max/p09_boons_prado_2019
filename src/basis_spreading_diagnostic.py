"""Diagnostic: where does basis's predictive power for spreading returns come from?

Our replication matches the paper for basis-momentum, but basis predicts
spreading returns in our data and not in the paper's (Table 1 basis High4-Low4
spreading 2.84%, t 3.11, against 0.27%, t 0.28, in 1986-2014). This script
reruns the exact Table 1 sorts with commodity sets removed, to show where the
effect comes from. It is an explanation of a known difference, **not** an
alternative replication: every reported result uses all 21 commodities, and
these sets were chosen to diagnose the gap (seasonal markets, and the thinnest
markets by open interest), not to match the paper.

Output: ``OUTPUT_DIR/replication/basis_spreading_diagnostic.csv`` and ``.tex``.
"""

from pathlib import Path

import pandas as pd

import extension_analysis as ext
from datastream_config import PANEL_FILE, RETURNS_FILE, UNIVERSE_FILE, clean_path
from part2_analysis import signals_and_outcomes
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "replication"
PAPER_SAMPLE = ("1986-02", "2014-02")
PAPER = {"spreading": (0.27, 0.28), "nearby": (-6.07, -1.48)}  # 2017 manuscript Table 1, post-1986

# Markets with strongly seasonal futures curves, which contribute most of the gap.
SEASONAL = ["Lean Hogs", "Lumber", "Oats", "Rough Rice", "Wheat"]


def commodity_sets(thinnest):
    """Named sets of commodities to remove (all 21 kept in the first)."""
    sets = {"All 21 commodities (reported results)": []}
    for commodity in SEASONAL:
        sets[f"Without {commodity}"] = [commodity]
    sets["Without the 5 seasonal markets"] = SEASONAL
    sets["Without the 5 thinnest markets (open interest)"] = list(thinnest)
    return sets


def basis_results(combined, sets):
    """Basis High4-Low4 nearby and spreading statistics for each commodity set."""
    rows = []
    for label, dropped in sets.items():
        monthly, _ = ext.portfolios(combined, exclude=dropped)
        selected = monthly.loc[monthly.signal.eq("basis") & monthly.portfolio.eq("High4-Low4")]
        stats = ext.stats_by_period(selected, {"p": PAPER_SAMPLE}, keys=("metric",))
        stats = stats.set_index("metric")
        rows.append({
            "commodities": label,
            "removed": ", ".join(dropped),
            "spreading": stats.loc["spreading", "avg_ret"],
            "spreading_t": stats.loc["spreading", "t_stat"],
            "nearby": stats.loc["nearby", "avg_ret"],
            "nearby_t": stats.loc["nearby", "t_stat"],
        })
    rows.append({"commodities": "Paper (1986-2014)", "removed": "",
                 "spreading": PAPER["spreading"][0], "spreading_t": PAPER["spreading"][1],
                 "nearby": PAPER["nearby"][0], "nearby_t": PAPER["nearby"][1]})
    return pd.DataFrame(rows)


def latex_table(table):
    """Booktabs version for the report's differences section."""
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Commodities & Spreading & (t) & Nearby & (t) \\", r"\midrule"]
    for row in table.itertuples(index=False):
        if row.commodities.startswith("Paper"):
            lines.append(r"\midrule")
        lines.append(f"{row.commodities} & {row.spreading:.2f} & ({row.spreading_t:.2f}) & "
                     f"{row.nearby:.2f} & ({row.nearby_t:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    """Write the diagnostic table."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined = signals_and_outcomes(pd.read_parquet(RETURNS_FILE), pd.read_parquet(PANEL_FILE))
    universe = pd.read_csv(UNIVERSE_FILE)
    clean = {r.commodity: pd.read_parquet(clean_path(r.ticker)) for r in universe.itertuples()}
    thinnest = ext.median_total_open_interest(clean).index[: ext.N_THIN_MARKETS]
    table = basis_results(combined, commodity_sets(thinnest))
    table.to_csv(OUTPUT_DIR / "basis_spreading_diagnostic.csv", index=False)
    (OUTPUT_DIR / "basis_spreading_diagnostic.tex").write_text(latex_table(table))
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
