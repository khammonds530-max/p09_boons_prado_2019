"""Build the extension outputs: monitor, trading costs and robustness.

Reads the shared monthly panel and returns (``doit futures_dataset``) and the
clean per-commodity files (for open interest), runs the analysis in
``extension_analysis.py``, and writes tables, figures and a generated summary
to ``OUTPUT_DIR/extension``. The dashboard reads these files.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import extension_analysis as ext
from datastream_config import PANEL_FILE, RETURNS_FILE, UNIVERSE_FILE, clean_path
from part2_analysis import signals_and_outcomes
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR")) / "extension"

# Reference palette (categorical slots 1-2, fixed order) and chart ink.
COLORS = {"nearby": "#2a78d6", "spreading": "#eb6834"}
LABELS = {"nearby": "Nearby", "spreading": "Spreading"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def style(ax):
    """Recessive grid and axes, as in the course figures."""
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def load_inputs():
    """Shared panel and returns with monthly periods restored."""
    panel = pd.read_parquet(PANEL_FILE)
    returns = pd.read_parquet(RETURNS_FILE)
    return panel, returns


def plot_monitor(ls, rolling, path):
    """Cumulative BM High4-Low4 returns and their rolling t statistics."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for metric in ["nearby", "spreading"]:
        dates = pd.PeriodIndex(ls.index, freq="M").to_timestamp(how="end")
        cumulative = ext.cumulative_log_return(ls[metric])
        axes[0].plot(dates, cumulative, color=COLORS[metric], linewidth=2, label=LABELS[metric])
        axes[0].annotate(LABELS[metric], (dates[-1], cumulative.dropna().iloc[-1]),
                         xytext=(4, 0), textcoords="offset points", color=INK, fontsize=9,
                         va="center")
        r = rolling[metric]
        r_dates = pd.PeriodIndex(r.index, freq="M").to_timestamp(how="end")
        axes[1].plot(r_dates, r.t_stat, color=COLORS[metric], linewidth=2, label=LABELS[metric])
    for ax in axes:
        style(ax)
        for month in [ext.PAPER_SAMPLE[1], "2019-02"]:
            x = pd.Period(month, freq="M").to_timestamp(how="end")
            ax.axvline(x, color=MUTED, linewidth=1, linestyle="--")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    ymax = axes[0].get_ylim()[1]
    for month, text, dx, ha in [(ext.PAPER_SAMPLE[1], "Paper sample ends", -4, "right"),
                                ("2019-02", "Published", 4, "left")]:
        x = pd.Period(month, freq="M").to_timestamp(how="end")
        axes[0].annotate(text, (x, ymax), xytext=(dx, -12), textcoords="offset points",
                         color=MUTED, fontsize=8, ha=ha)
    axes[1].axhline(1.96, color=MUTED, linewidth=1)
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    axes[0].set_ylabel("Cumulative log return")
    axes[1].set_ylabel(f"Rolling {ext.ROLLING_MONTHS}-month t statistic")
    axes[0].set_title("Basis-momentum High4–Low4: cumulative return", loc="left", fontsize=11)
    axes[1].set_title("Is it still significant? (line at t = 1.96)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_costs(grid, path, period="Full sample"):
    """Annualized net return against the cost per unit traded, with break-evens."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for metric in ["nearby", "spreading"]:
        rows = grid.loc[grid.metric.eq(metric) & grid.period.eq(period)]
        ax.plot(rows.cost_bps, rows.avg_ret, color=COLORS[metric], linewidth=2,
                marker="o", markersize=5, label=LABELS[metric])
        be = rows.break_even_bps.iloc[0]
        ax.scatter([be], [0], s=60, color=COLORS[metric], edgecolor="white", linewidth=1.5,
                   zorder=4)
        ax.annotate(f"break-even {be:.0f} bps", (be, 0),
                    xytext=(6, 8) if metric == "nearby" else (-6, -14), textcoords="offset points",
                    ha="left" if metric == "nearby" else "right", color=INK, fontsize=9)
    style(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Cost per unit of notional traded (bps, one way)")
    ax.set_ylabel("Net return (% per year)")
    ax.set_title(f"Basis-momentum High4–Low4 after trading costs ({period.lower()})",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_robustness(table, path, period="Paper sample"):
    """Dot plot: BM High4-Low4 mean after dropping each commodity or sector."""
    rows = table.loc[table.period.eq(period) & table.metric.eq("nearby")]
    base = rows.loc[rows.kind.eq("baseline"), "avg_ret"].iloc[0]
    rows = rows.loc[~rows.kind.eq("baseline")].sort_values("avg_ret")
    fig, ax = plt.subplots(figsize=(8, 9))
    names = rows.label.str.replace("Without ", "")
    for kind, marker, text in [("leave_one_out", "o", "One commodity dropped"),
                               ("sector", "s", "Sector dropped"),
                               ("thin_markets", "D", "Thinnest markets dropped")]:
        mask = rows.kind.eq(kind)
        ax.scatter(rows.avg_ret[mask], names[mask], s=45, marker=marker,
                   color=COLORS["nearby"] if kind == "leave_one_out" else COLORS["spreading"],
                   zorder=3, label=text)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.axvline(base, color=INK, linewidth=1)
    ax.annotate(f"All commodities: {base:.1f}%", (base, len(rows) - 0.5), xytext=(4, 0),
                textcoords="offset points", fontsize=9, color=INK)
    style(ax)
    ax.set_xlabel("Nearby High4–Low4 return (% per year)")
    ax.set_title(f"Dropping one commodity, sector or the thinnest markets ({period.lower()})",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_text(positions, tracking, grid, robust, last):
    """Generated findings, so no number in the docs is typed by hand."""
    bm = tracking.loc[tracking.signal.eq("bm12") & tracking.portfolio.eq("High4-Low4")]

    def stat(period, metric):
        """Formatted mean, t statistic and length for one window and metric."""
        row = bm.loc[bm.period.eq(period) & bm.metric.eq(metric)].iloc[0]
        return f"{row.avg_ret:.2f}% (t = {row.t_stat:.2f}, {int(row.n_months)} months)"

    held = positions.loc[positions.signal.eq("bm12")]
    high = ", ".join(held.loc[held.portfolio.eq("High4"), "commodity"])
    low = ", ".join(held.loc[held.portfolio.eq("Low4"), "commodity"])
    full = grid.loc[grid.period.eq("Full sample") & grid.cost_bps.eq(0)].set_index("metric")
    nearby = robust.loc[robust.period.eq("Paper sample") & robust.metric.eq("nearby")
                        & ~robust.kind.eq("baseline")]
    low_row, high_row = nearby.loc[nearby.avg_ret.idxmin()], nearby.loc[nearby.avg_ret.idxmax()]
    return "\n".join([
        "# Extension: basis-momentum monitor, trading costs and robustness",
        "",
        f"Data through holding month {last}. All numbers are generated by `run_extension.py`.",
        "",
        "## Monitor",
        (f"- Positions formed in {positions.month.iloc[0]} for {positions.holding_month.iloc[0]}: "
        f"long {high}; short {low}."),
        (f"- BM High4–Low4 nearby: paper sample {stat('Paper sample', 'nearby')}; "
        f"since publication {stat('Since publication', 'nearby')}."),
        (f"- BM High4–Low4 spreading: paper sample {stat('Paper sample', 'spreading')}; "
        f"since publication {stat('Since publication', 'spreading')}."),
        "",
        "## Trading costs (1986 onward)",
        (f"- Average monthly turnover: {full.loc['nearby', 'avg_monthly_turnover']:.2f} (nearby), "
        f"{full.loc['spreading', 'avg_monthly_turnover']:.2f} (spreading) times the long leg's "
        f"notional; contract rolls are {full.loc['nearby', 'avg_monthly_roll_turnover']:.2f} and "
        f"{full.loc['spreading', 'avg_monthly_roll_turnover']:.2f} of that."),
        (f"- Break-even cost per unit traded: {full.loc['nearby', 'break_even_bps']:.0f} bps "
        f"(nearby), {full.loc['spreading', 'break_even_bps']:.0f} bps (spreading)."),
        "",
        "## Robustness (paper sample, nearby)",
        (f"- Dropping any single commodity or sector, the BM High4–Low4 return ranges from "
        f"{low_row.avg_ret:.2f}% ({low_row.label}) to {high_row.avg_ret:.2f}% ({high_row.label}); "
        f"the smallest t statistic is {nearby.t_stat.min():.2f}."),
        "",
    ])


def main():
    """Compute every extension table and figure."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel, returns = load_inputs()
    combined = signals_and_outcomes(returns, panel)
    monthly, memberships = ext.portfolios(combined)
    ls = ext.long_short(monthly)
    ls = ls.loc[ls.index >= ext.PAPER_SAMPLE[0]]
    last = ls.dropna(how="all").index.max()

    # Monitor
    positions = ext.current_positions(memberships)
    tracking = ext.stats_by_period(monthly, ext.tracking_periods(last))
    rolling = {m: ext.rolling_stats(ls[m].dropna()) for m in ["nearby", "spreading"]}
    rolling_table = pd.concat(
        [r.assign(metric=m).reset_index() for m, r in rolling.items()], ignore_index=True
    )

    # Trading costs
    contracts = ext.nearby_contracts(panel)
    cost_periods = {"Paper sample": ext.PAPER_SAMPLE, "Full sample": (ext.PAPER_SAMPLE[0], last),
                    "Since publication": (ext.POST_PUBLICATION_START, last)}
    grids, trades_all = [], []
    for metric in ["nearby", "spreading"]:
        trades = ext.turnover(ext.contract_weights(memberships, contracts, metric=metric))
        grids.append(ext.cost_grid(ls[metric], trades, cost_periods).assign(metric=metric))
        trades_all.append(trades.assign(metric=metric))
    grid = pd.concat(grids, ignore_index=True)
    trades = pd.concat(trades_all, ignore_index=True)

    # Robustness
    universe = pd.read_csv(UNIVERSE_FILE)
    clean = {r.commodity: pd.read_parquet(clean_path(r.ticker)) for r in universe.itertuples()}
    liquidity = ext.median_total_open_interest(clean)
    thin = liquidity.index[: ext.N_THIN_MARKETS].tolist()
    sets = ext.exclusion_sets(universe.commodity, thin)
    robust_periods = {"Paper sample": ext.PAPER_SAMPLE, "Full sample": (ext.PAPER_SAMPLE[0], last)}
    robust = ext.robustness_table(combined, sets, robust_periods)

    outputs = {
        "monitor_current_positions": positions,
        "monitor_tracking": tracking,
        "monitor_rolling": rolling_table,
        "costs_turnover": trades,
        "costs_net_returns": grid,
        "robustness_exclusions": robust,
        "robustness_liquidity": liquidity.reset_index().rename(columns={"index": "commodity"}),
    }
    for name, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    ls.reset_index().to_csv(OUTPUT_DIR / "monitor_long_short.csv", index=False)
    plot_monitor(ls, rolling, OUTPUT_DIR / "monitor_cumulative.png")
    plot_costs(grid, OUTPUT_DIR / "costs_net_returns.png")
    plot_robustness(robust, OUTPUT_DIR / "robustness_exclusions.png")
    (OUTPUT_DIR / "results.md").write_text(summary_text(positions, tracking, grid, robust, last))
    print((OUTPUT_DIR / "results.md").read_text())


if __name__ == "__main__":
    main()
