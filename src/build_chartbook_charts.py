"""Build ChartBook exhibits from already-generated replication outputs.

No data pulls, signal construction or portfolio re-estimation occur here.
Includes the extended Figure 1 and seven additional gallery exhibits.
"""

import base64
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_config import SIGNALS_FILE
from plot_futures_coverage import SIGNALS
from validate_databento import (
    DATASTREAM_CLEAN_DIR,
    DATABENTO_CLEAN_DIR,
    clean_path,
    load_series_map,
    databento_roots,
    overlap_window,
    in_months,
    return_comparison,
)

from analysis_config import OUTPUT_DIR, PAPER_WINDOW, PUBLISHED, TABLE1_DIR, UPDATE_DIR
from extension_analysis import ROLLING_MONTHS
from run_update import LABELS, COLORS as STRATEGY_COLORS, long_short


OUT = OUTPUT_DIR / "chartbook"
EXT = OUTPUT_DIR / "extension"
METRICS = ("nearby", "spreading")
COLORS = {"nearby": "#2a78d6", "spreading": "#eb6834"}


def save(fig, name, height=560):
    """Write standalone, offline-capable Plotly HTML for ChartBook."""
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=60, r=35, t=85, b=55))
    fig.write_html(OUT / f"{name}.html", include_plotlyjs=True,
                   full_html=True, config={"responsive": True})


def static_figure(source, name, title, caption):
    """Wrap an existing PNG in self-contained HTML; retain the report figure."""
    data = base64.b64encode((OUTPUT_DIR / source).read_bytes()).decode("ascii")
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>
body {{font-family: system-ui, sans-serif; margin: 20px; color: #222;}}
img {{max-width:100%; height:auto; display:block; margin:auto;}}
figcaption {{font-size:0.95rem; line-height:1.5; max-width:75ch; margin:12px auto;}}
</style></head><body><figure><img alt="{escape(title, quote=True)}"
src="data:image/png;base64,{data}"><figcaption>{escape(caption)}</figcaption>
</figure></body></html>'''
    (OUT / f"{name}.html").write_text(html, encoding="utf-8")


def month_dates(months):
    """Convert holding month labels to dates for Plotly."""
    return pd.PeriodIndex(months, freq="M").to_timestamp(how="end").normalize()


def monitor():
    """Cumulative BM returns and rolling t statistics from extension CSVs."""
    ls = pd.read_csv(EXT / "monitor_long_short.csv", dtype={"holding_month": str})
    ls = ls.set_index("holding_month").sort_index()
    ls.index = pd.PeriodIndex(ls.index, freq="M")
    ls = ls.reindex(pd.period_range(ls.index.min(), ls.index.max(), freq="M"))
    rolling = pd.read_csv(EXT / "monitor_rolling.csv", dtype={"holding_month": str})
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Cumulative log return", f"Rolling {ROLLING_MONTHS}-month t statistic"))
    for metric in METRICS:
        r = ls[metric]
        cum = np.log1p(r).fillna(0).cumsum().where(r.notna())
        fig.add_trace(go.Scatter(x=month_dates(ls.index), y=cum,
                      name=metric.title(), legendgroup=metric,
                      line=dict(color=COLORS[metric]), connectgaps=False), row=1, col=1)
        sub = rolling.loc[rolling.metric.eq(metric)].sort_values("holding_month")
        fig.add_trace(go.Scatter(x=month_dates(sub.holding_month), y=sub.t_stat,
                      name=metric.title(), legendgroup=metric, showlegend=False,
                      line=dict(color=COLORS[metric]), connectgaps=False), row=2, col=1)
    for month in (PAPER_WINDOW[1], PUBLISHED):
        for row in (1, 2):
            fig.add_vline(x=month_dates([month])[0], line_dash="dash", line_color="gray", row=row, col=1)
    for level in (-1.96, 0, 1.96):
        fig.add_hline(y=level, line_dash="dot", line_color="gray", row=2, col=1)
    fig.update_layout(title="Basis-Momentum Monitor", hovermode="x unified")
    fig.update_xaxes(rangeslider_visible=True, row=2, col=1)
    save(fig, "monitor_performance", height=740)


def costs():
    """Select a sample period and compare annualized net return by trading cost."""
    df = pd.read_csv(EXT / "costs_net_returns.csv")
    periods = [p for p in ("Full sample", "Paper sample", "Since publication") if p in set(df.period)]
    if not periods:
        raise ValueError("No recognized cost periods")
    fig = go.Figure()
    for period in periods:
        for metric in METRICS:
            r = df.loc[df.period.eq(period) & df.metric.eq(metric)].sort_values("cost_bps")
            fig.add_trace(go.Scatter(x=r.cost_bps, y=r.avg_ret, mode="lines+markers",
                          name=metric.title(), line=dict(color=COLORS[metric]),
                          visible=period == periods[0],
                          customdata=r[["sharpe", "t_stat", "break_even_bps"]],
                          hovertemplate="Cost: %{x} bps<br>Net return: %{y:.2f}%/yr<br>Sharpe: %{customdata[0]:.2f}<br>t: %{customdata[1]:.2f}<br>Break-even: %{customdata[2]:.1f} bps<extra>%{fullData.name}</extra>"))
    buttons = [dict(label=p, method="update", args=[{"visible": [p == q for q in periods for _ in METRICS]},
                {"title": f"Trading cost sensitivity — {p}"}]) for p in periods]
    fig.update_layout(title=f"Trading cost sensitivity — {periods[0]}",
                      xaxis_title="One-way cost per unit of notional traded (bps)",
                      yaxis_title="Annualized net return (%)",
                      updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.18)])
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    save(fig, "trading_costs")


def robustness():
    """Compare exclusions against their matching all-commodity baseline."""
    df = pd.read_csv(EXT / "robustness_exclusions.csv")
    groups = [(p, m) for p in ("Paper sample", "Full sample") for m in METRICS
              if not df.loc[df.period.eq(p) & df.metric.eq(m)].empty]
    if not groups:
        raise ValueError("No recognized robustness groups")
    fig = go.Figure()
    baseline_values = []
    for i, (period, metric) in enumerate(groups):
        r = df.loc[df.period.eq(period) & df.metric.eq(metric)].copy()
        base = r.loc[r.kind.eq("baseline"), "avg_ret"].iloc[0]
        baseline_values.append(float(base))
        r = r.loc[~r.kind.eq("baseline")].sort_values("avg_ret")
        fig.add_trace(go.Bar(x=r.avg_ret - base, y=r.label, orientation="h",
                            name=f"{period} / {metric.title()}", visible=i == 0,
                            marker_color=np.where(r.avg_ret >= base, "#2a78d6", "#eb6834"),
                            customdata=r[["avg_ret", "t_stat", "sharpe"]],
                            hovertemplate="%{y}<br>Change vs baseline: %{x:.2f} pp/yr<br>Return: %{customdata[0]:.2f}%/yr<br>t: %{customdata[1]:.2f}<br>Sharpe: %{customdata[2]:.2f}<extra></extra>"))
    def title(i):
        p, m = groups[i]
        return f"Exclusion robustness — {p}, {m} (baseline {baseline_values[i]:.2f}%/yr)"
    buttons = [dict(label=f"{p} / {m.title()}", method="update",
                    args=[{"visible": [i == j for j in range(len(groups))]},
                          {"title": title(i)}]) for i, (p, m) in enumerate(groups)]
    fig.update_layout(title=title(0), xaxis_title="Change in annualized return vs baseline (percentage points)",
                      yaxis=dict(automargin=True, categoryorder="trace"),
                      showlegend=False, updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.10)])
    fig.add_vline(x=0, line_color="gray")
    save(fig, "robustness", height=900)


def drawdown():
    """Display the existing worst-drawdown episode's additive leg contributions."""
    df = pd.read_csv(EXT / "case_study_contributions.csv")
    episode = pd.read_csv(EXT / "case_study_drawdown.csv").iloc[0]
    df = df.loc[df.contribution.abs() > 1e-9].copy()
    df["Leg"] = df.portfolio.map({"High4": "Long", "Low4": "Short"})
    df["Holding"] = df.commodity + " (" + df.Leg + ")"
    df["Contribution (pp)"] = 100 * df.contribution
    df = df.sort_values("Contribution (pp)")
    fig = px.bar(df, x="Contribution (pp)", y="Holding", color="Leg", orientation="h",
                 color_discrete_map={"Long": "#2a78d6", "Short": "#eb6834"},
                 hover_data=["months_held"], category_orders={"Holding": df.Holding.tolist()},
                 title=f"Worst drawdown contributions: {episode.peak} to {episode.trough}")
    fig.update_yaxes(automargin=True)
    fig.add_vline(x=0, line_color="gray")
    save(fig, "drawdown_attribution", height=max(520, 30 * len(df) + 150))


def build_interactive_returns():
    """Generate the interactive extended Figure 1 from Table 1 returns."""
    monthly = pd.read_csv(TABLE1_DIR / "monthly_portfolio_returns.csv",
                          dtype={"holding_month": str})
    rows = long_short(monthly)
    rows = rows[rows["holding_month"] >= PAPER_WINDOW[0]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["Nearby returns", "Spreading returns"],
                        vertical_spacing=0.12)
    for row, metric in enumerate(METRICS, start=1):
        wide = rows.loc[rows.metric.eq(metric)].pivot(
            index="holding_month", columns="signal", values="value"
        ).sort_index()
        wide.index = pd.PeriodIndex(wide.index, freq="M")
        wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
        wide["basis"] = -wide["basis"]
        dates = wide.index.to_timestamp(how="end")
        for signal in ["bm12", "basis", "momentum"]:
            returns = wide[signal]
            cumulative = np.log1p(returns.fillna(0)).cumsum().where(returns.notna())
            fig.add_trace(go.Scatter(
                x=dates, y=cumulative, name=LABELS[signal], legendgroup=signal,
                showlegend=(row == 1), line=dict(color=STRATEGY_COLORS[signal], width=2),
                connectgaps=False,
                hovertemplate="%{x|%B %Y}<br>Cumulative log return: %{y:.3f}<extra></extra>",
            ), row=row, col=1)
        for month in [PAPER_WINDOW[1], PUBLISHED]:
            date = pd.Period(month, freq="M").to_timestamp(how="end")
            fig.add_vline(x=date, line_dash="dash", line_color="gray", row=row, col=1)
        fig.update_yaxes(title_text="Cumulative log return", row=row, col=1)
    fig.update_layout(title="Basis-Momentum Strategy Performance", template="plotly_white",
                      height=750, hovermode="x unified", legend=dict(orientation="h"))
    fig.update_xaxes(rangeslider_visible=True, row=2, col=1)
    UPDATE_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(UPDATE_DIR / "update_interactive.html", include_plotlyjs=True,
                   full_html=True, config={"responsive": True})

def export_coverage_data():
    """Export the commodity-month observations used in the coverage figure."""
    df = pd.read_parquet(SIGNALS_FILE)

    df["month"] = pd.to_datetime(df["month"].astype(str))
    df["complete"] = df[SIGNALS].notna().all(axis=1)

    coverage = df[["commodity", "month", "complete"]].copy()

    coverage.to_csv(
        OUT / "futures_coverage_data.csv",
        index=False,
    )


def export_validation_data():
    """Reconstruct the matched return pairs used in the validation scatterplot."""
    roots = databento_roots(
        load_series_map()
    ).drop_duplicates("ticker")

    all_returns = []

    for item in roots.itertuples(index=False):
        datastream = pd.read_parquet(
            clean_path(item.ticker, DATASTREAM_CLEAN_DIR)
        )

        databento = pd.read_parquet(
            clean_path(item.ticker, DATABENTO_CLEAN_DIR)
        )

        first, last = overlap_window(datastream, databento)

        ds = in_months(datastream, first, last)
        db = in_months(databento, first, last)

        returns = return_comparison(
            ds,
            db,
            item.commodity,
            item.ticker,
        )

        returns = returns.loc[
            returns.month.between(str(first), str(last - 1))
        ]

        all_returns.append(
            returns.assign(commodity=item.commodity)
        )

    combined = pd.concat(all_returns, ignore_index=True)

    # Apply the same filters as the original scatterplot.
    matched = combined.loc[
        combined.same_contract
    ].dropna(subset=["difference"])

    matched.to_csv(
        OUT / "databento_matched_returns.csv",
        index=False,
    )
    
    
def main():
    """Create all eight gallery exhibits and their plotting data."""
    build_interactive_returns()

    OUT.mkdir(parents=True, exist_ok=True)

    export_coverage_data()
    export_validation_data()

    static_figure(
        "figure1/figure1_all_historical.png",
        "historical_figure1",
        "Original Figure 1 replication",
        "Cumulative nearby and spreading strategy returns "
        "in the historical replication sample. "
        "Basis is reversed for Figure 1.",
    )

    static_figure(
        "futures_data_coverage.png",
        "data_coverage",
        "Historical signal coverage",
        "Monthly availability of the signals required "
        "for portfolio formation, by commodity. "
        "The linked dataframe contains commodity-month "
        "signal availability observations.",
    )

    static_figure(
        "validation/databento_validation.png",
        "data_validation",
        "Datastream and Databento validation",
        "Comparison of matched first-nearby contract "
        "returns in the overlapping sample. "
        "The linked dataframe contains the matched "
        "return pairs used in the scatterplot.",
    )

    monitor()
    costs()
    robustness()
    drawdown()

    print(f"Wrote eight ChartBook exhibits to {UPDATE_DIR} and {OUT}")

if __name__ == "__main__":
    main()
