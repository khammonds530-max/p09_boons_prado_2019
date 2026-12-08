"""The update: did the Table 1 sorts survive the paper's sample and its publication?

Reads the monthly portfolio returns of the Table 1 sorts (``run_table1``,
data through ``END_DATE``) and compares the High4-minus-Low4 portfolios of
basis-momentum, basis and momentum across four windows: the paper's post-1986
sample (1986-02 to 2014-02), everything after it, the five years before
publication, and everything since publication (the paper appeared in February
2019). It writes:

- ``update_table.csv`` / ``.tex``: annualized mean, t statistic and Sharpe ratio
  per strategy, return type and window;
- ``update_cumulative.png``: Figure 1 extended to ``END_DATE``, with the end of the
  paper's sample and the publication date marked (basis reversed, as in Figure 1);
- ``results.md`` and ``update_macros.tex``: the conclusion, generated from the
  numbers by the rule in ``verdict``, so no statement is typed by hand.
"""


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_config import (
    PAPER_WINDOW,
    POST_PUBLICATION_START,
    POST_SAMPLE_START,
    PUBLISHED,
    T_SIGNIFICANT,
    TABLE1_DIR,
    UPDATE_DIR,
)
from portfolio_sorts import summarize
from settings import END_DATE

TABLE1_RETURNS = TABLE1_DIR / "monthly_portfolio_returns.csv"
PAPER_SAMPLE_END = PAPER_WINDOW[1]
END_MONTH = pd.Period(END_DATE, freq="M")
WINDOWS = {
    "Paper sample": PAPER_WINDOW,
    "After the paper's sample": (POST_SAMPLE_START, str(END_MONTH)),
    "Before publication": (POST_SAMPLE_START, PUBLISHED),
    "Since publication": (POST_PUBLICATION_START, str(END_MONTH)),
    "Full sample": (PAPER_WINDOW[0], str(END_MONTH)),
}
LABELS = {"bm12": "Basis-momentum", "basis": "Basis (reversed)", "momentum": "Momentum"}
COLORS = {"bm12": "#2a78d6", "basis": "#eb6834", "momentum": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def long_short(monthly):
    """High4-minus-Low4 rows of the Table 1 monthly portfolio returns."""
    return monthly.loc[monthly.portfolio.eq("High4-Low4")].copy()


def window_table(rows, windows=WINDOWS):
    """Annualized statistics per strategy, return type and window."""
    tables = []
    for name, (start, end) in windows.items():
        sample = rows.loc[rows.holding_month.between(start, end)]
        table = summarize(sample, ["signal", "metric"])
        table.insert(0, "window", name)
        table["first_month"], table["last_month"] = start, end
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def verdict(mean, t_stat):
    """One word for how a premium fared: held up, weakened, or reversed."""
    if mean <= 0:
        return "reversed"
    return "held up" if t_stat >= T_SIGNIFICANT else "weakened"


def describe(mean, t_stat):
    """How one premium fared, in words."""
    if mean <= 0:
        return "negative"
    return ("positive and statistically significant" if t_stat >= T_SIGNIFICANT
            else "positive but not statistically significant")


def conclusion(table):
    """The update's conclusion, built from the numbers (each clause from its own)."""
    def stat(window, metric):
        return table.loc[table.window.eq(window) & table.signal.eq("bm12")
                         & table.metric.eq(metric)].iloc[0]

    since_nb, since_spr = stat("Since publication", "nearby"), stat("Since publication", "spreading")
    full_nb, full_spr = stat("Full sample", "nearby"), stat("Full sample", "spreading")
    end = END_MONTH.strftime("%B %Y")
    nb_words, spr_words = describe(since_nb.avg_ret, since_nb.t_stat), describe(
        since_spr.avg_ret, since_spr.t_stat)
    returns = (f"{since_nb.avg_ret:.1f}% a year in nearby returns (t = {since_nb.t_stat:.2f}) and "
               f"{since_spr.avg_ret:.1f}% in spreading returns (t = {since_spr.t_stat:.2f})")
    judged = (f"both {nb_words}" if nb_words == spr_words
              else f"nearby {nb_words}, spreading {spr_words}")
    full = [describe(full_nb.avg_ret, full_nb.t_stat), describe(full_spr.avg_ret, full_spr.t_stat)]
    full_words = (f"both are {full[0]}" if full[0] == full[1]
                  else f"nearby is {full[0]} and spreading {full[1]}")
    return (
        f"Through {end}, the basis-momentum sorts of Table 1 "
        f"{verdict(since_nb.avg_ret, since_nb.t_stat)} after publication: since March 2019 the "
        f"High4-Low4 portfolio earned {returns}, {judged}, over {int(since_nb.n_months)} months. "
        f"Over the full 1986-{END_MONTH.year} sample {full_words} ({full_nb.avg_ret:.1f}%, "
        f"t = {full_nb.t_stat:.2f}; {full_spr.avg_ret:.1f}%, t = {full_spr.t_stat:.2f})."
    )


def plot_cumulative(rows, path):
    """Figure 1 extended to END_DATE: cumulative log returns, two panels."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for ax, metric in zip(axes, ["nearby", "spreading"]):
        wide = rows.loc[rows.metric.eq(metric)].pivot(index="holding_month", columns="signal",
                                                       values="value").sort_index()
        wide = wide.loc[wide.index >= WINDOWS["Paper sample"][0]]
        wide["basis"] = -wide["basis"]
        dates = pd.PeriodIndex(wide.index, freq="M").to_timestamp(how="end")
        for signal in ["bm12", "basis", "momentum"]:
            series = np.log1p(wide[signal].fillna(0)).cumsum().where(wide[signal].notna())
            ax.plot(dates, series, color=COLORS[signal], linewidth=2, label=LABELS[signal])
            last = series.dropna()
            ax.annotate(LABELS[signal], (dates[-1], last.iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK, va="center")
        for month, text, dx, ha in [(PAPER_SAMPLE_END, "Paper sample ends", -4, "right"),
                                    (PUBLISHED, "Published", 4, "left")]:
            x = pd.Period(month, freq="M").to_timestamp(how="end")
            ax.axvline(x, color=MUTED, linewidth=1, linestyle="--")
            ax.annotate(text, (x, 1), xycoords=("data", "axes fraction"), xytext=(dx, -12),
                        textcoords="offset points", fontsize=8, color=MUTED, ha=ha)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_ylabel("Cumulative log return")
        ax.set_title(f"High4-Low4 {metric} returns, 1986-{END_MONTH.year}", loc="left", fontsize=11)
        ax.grid(color=GRID, linewidth=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def latex_table(table):
    """Booktabs table: BM, basis and momentum High4-Low4 by window."""
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Window & Strategy & Nearby & (t) & Spreading & (t) \\", r"\midrule"]
    for window in WINDOWS:
        for signal in ["bm12", "basis", "momentum"]:
            pick = table.loc[table.window.eq(window) & table.signal.eq(signal)].set_index("metric")
            name = {"bm12": "Basis-momentum", "basis": "Basis", "momentum": "Momentum"}[signal]
            lines.append(f"{window if signal == 'bm12' else ''} & {name} & "
                         f"{pick.loc['nearby', 'avg_ret']:.2f} & ({pick.loc['nearby', 't_stat']:.2f}) & "
                         f"{pick.loc['spreading', 'avg_ret']:.2f} & "
                         f"({pick.loc['spreading', 't_stat']:.2f}) \\\\")
        lines.append(r"\addlinespace")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def macros(table, text):
    """LaTeX macros for the report (numbers and the conclusion)."""
    out = [r"% Generated by src/run_update.py; do not edit."]
    names = {"Paper sample": "Paper", "Since publication": "Since", "Full sample": "Full",
             "After the paper's sample": "After", "Before publication": "Before"}
    for row in table.loc[table.signal.eq("bm12")].itertuples(index=False):
        key = f"Update{names[row.window]}{row.metric.capitalize()}"
        out.append(rf"\newcommand{{\{key}Ret}}{{{row.avg_ret:.2f}}}")
        out.append(rf"\newcommand{{\{key}T}}{{{row.t_stat:.2f}}}")
        
    momentum_since = table.loc[
        table.window.eq("Since publication")
        & table.signal.eq("momentum")
        & table.metric.eq("nearby")
    ].iloc[0]

    out.append(
        rf"\newcommand{{\UpdateSinceMomentumNearbyRet}}{{{momentum_since.avg_ret:.2f}}}"
    )
    out.append(rf"\newcommand{{\UpdateEndMonth}}{{{END_MONTH.strftime('%B %Y')}}}")
    out.append(rf"\newcommand{{\UpdateConclusion}}{{{text.replace('%', chr(92) + '%')}}}")
    return "\n".join(out) + "\n"


def main():
    """Write the update table, extended figure, conclusion and macros."""
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(TABLE1_RETURNS, dtype={"month": str, "holding_month": str})
    rows = long_short(monthly)
    table = window_table(rows)
    text = conclusion(table)
    table.to_csv(UPDATE_DIR / "update_table.csv", index=False)
    (UPDATE_DIR / "update_table.tex").write_text(latex_table(table))
    plot_cumulative(rows, UPDATE_DIR / "update_cumulative.png")
    (UPDATE_DIR / "update_macros.tex").write_text(macros(table, text))
    (UPDATE_DIR / "results.md").write_text("# Update\n\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
