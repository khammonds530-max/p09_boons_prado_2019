"""Tests for the extension: monitor, trading costs and robustness.

Unit tests build small frames by hand and run in CI. The validation tests read
the files written by ``doit table1_figure1 extension`` and skip, saying what to run,
when those files are missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import extension_analysis as ext
from settings import config
from table1_figure1 import portfolios_from_combined

OUTPUT_DIR = Path(config("OUTPUT_DIR"))


def memberships(rows):
    """(month, portfolio, commodity) tuples as a Table 1 membership frame."""
    frame = pd.DataFrame(rows, columns=["month", "portfolio", "commodity"])
    frame["signal"] = "bm12"
    frame["signal_value"] = 0.0
    frame["holding_month"] = (pd.PeriodIndex(frame.month, freq="M") + 1).astype(str)
    return frame


def contracts(rows):
    """(commodity, month, first-nearby code, second-nearby code) tuples."""
    return pd.DataFrame(rows, columns=["commodity", "month", "futcode_1", "futcode_2"])


def two_month_book(roll_b=False, months=("2020-01", "2020-02")):
    """Long A,B and short C,D; in month 2, B is replaced by E (one rebalance)."""
    m1, m2 = months
    held = memberships([
        (m1, "High4", "A"), (m1, "High4", "B"), (m1, "Low4", "C"), (m1, "Low4", "D"),
        (m2, "High4", "A"), (m2, "High4", "E"), (m2, "Low4", "C"), (m2, "Low4", "D"),
    ])
    codes = contracts([
        ("A", m1, "A1", "A2"), ("B", m1, "B1", "B2"), ("C", m1, "C1", "C2"),
        ("D", m1, "D1", "D2"), ("A", m2, "A2" if roll_b else "A1", "A3"),
        ("E", m2, "E1", "E2"), ("C", m2, "C1", "C2"), ("D", m2, "D1", "D2"),
    ])
    return held, codes


def test_turnover_counts_rebalancing_and_rolls_separately():
    """Replacing B by E trades 1/2 + 1/2; A rolling to its next contract trades 1/2 + 1/2."""
    held, codes = two_month_book(roll_b=True)
    trades = ext.turnover(ext.contract_weights(held, codes)).set_index("month")
    assert trades.loc["2020-01", "turnover"] == pytest.approx(2.0)  # built from cash
    assert trades.loc["2020-02", "rebalance_turnover"] == pytest.approx(1.0)
    assert trades.loc["2020-02", "roll_turnover"] == pytest.approx(1.0)
    assert trades.loc["2020-02", "turnover"] == pytest.approx(2.0)


def test_unchanged_book_without_rolls_does_not_trade():
    held, codes = two_month_book()
    held = held.loc[~held.commodity.isin(["B", "E"])]
    trades = ext.turnover(ext.contract_weights(held, codes)).set_index("month")
    assert trades.loc["2020-02", "turnover"] == 0


def test_book_is_rebuilt_from_cash_after_a_missing_month():
    held, codes = two_month_book(months=("2020-01", "2020-03"))
    trades = ext.turnover(ext.contract_weights(held, codes)).set_index("month")
    assert trades.loc["2020-03", "turnover"] == pytest.approx(2.0)
    assert trades.loc["2020-03", "roll_turnover"] == 0


def test_spreading_book_is_long_first_short_second_nearby():
    held, codes = two_month_book()
    weights = ext.contract_weights(held, codes, metric="spreading")
    first = weights.loc[weights.month.eq("2020-01")].set_index("futcode").weight
    assert first["A1"] == pytest.approx(0.5) and first["A2"] == pytest.approx(-0.5)
    assert first["C1"] == pytest.approx(-0.5) and first["C2"] == pytest.approx(0.5)
    assert weights.groupby(["month", "commodity"]).weight.sum().abs().max() == pytest.approx(0)


def test_net_return_and_break_even():
    gross = pd.Series([0.01, 0.03], index=["2020-02", "2020-03"])
    trades = pd.DataFrame({"holding_month": ["2020-02", "2020-03"], "turnover": [2.0, 2.0]})
    net = ext.net_of_costs(gross, trades, 50)
    assert net.tolist() == pytest.approx([0.0, 0.02])
    assert ext.break_even_bps(gross, trades) == pytest.approx(100.0)


def synthetic_combined(n=12, months=4):
    """n commodities whose signal order is fixed, with known outcomes."""
    rows = []
    for t, month in enumerate(pd.period_range("2020-01", periods=months, freq="M")):
        for i in range(n):
            rows.append({
                "commodity": f"C{i:02}", "month": month,
                "bm12": float(i), "basis": float(-i), "momentum": float(i),
                "nearby": i / 100 + t / 1000, "spreading": i / 200,
            })
    return pd.DataFrame(rows)


def test_excluded_commodities_never_enter_any_portfolio():
    combined = synthetic_combined()
    _, held = ext.portfolios(combined, exclude=["C11", "C00"])
    assert not held.commodity.isin(["C11", "C00"]).any()
    _, all_held = ext.portfolios(combined)
    high = all_held.loc[all_held.signal.eq("bm12") & all_held.portfolio.eq("High4")]
    assert set(high.commodity) == {"C08", "C09", "C10", "C11"}


def test_no_exclusion_reproduces_the_table1_sorts_exactly():
    combined = synthetic_combined()
    expected, _ = portfolios_from_combined(combined)
    result, _ = ext.portfolios(combined)
    pd.testing.assert_frame_equal(result, expected)


def test_window_uses_no_signals_from_outside_it():
    combined = synthetic_combined(months=6)
    _, held = ext.portfolios(combined, start="2020-03", end="2020-04")
    assert set(held.month) == {"2020-03", "2020-04"}


def test_current_positions_are_the_latest_formation_month():
    combined = synthetic_combined()
    _, held = ext.portfolios(combined)
    current = ext.current_positions(held)
    assert set(current.month) == {"2020-04"}
    bm = current.loc[current.signal.eq("bm12")]
    assert bm.loc[bm.portfolio.eq("High4"), "rank"].tolist() == [1, 2, 3, 4]
    assert bm.loc[bm["rank"].eq(1), "commodity"].item() == "C11"


def test_rolling_window_needs_most_of_its_months():
    months = pd.period_range("2000-01", periods=80, freq="M").astype(str)
    series = pd.Series(0.01, index=months)
    series.iloc[60:72] = np.nan  # a 12-month hole
    stats = ext.rolling_stats(series + np.linspace(0, 0.001, 80), months=60)
    assert stats.avg_ret.iloc[:53].isna().all()
    assert stats.avg_ret.iloc[59] == pytest.approx(1200 * (0.01 + np.linspace(0, 0.001, 80)[:60].mean()))
    assert stats.n_months.iloc[65] == 54 and stats.avg_ret.iloc[65] == stats.avg_ret.iloc[65]
    assert np.isnan(stats.avg_ret.iloc[66])  # 7 of 60 missing is more than 10%


def test_thinnest_markets_have_the_lowest_total_open_interest():
    def frame(oi):
        """Two contracts at two month-ends, each with open interest ``oi``."""
        return pd.DataFrame({
            "date_": ["2000-01-31", "2000-01-31", "2000-02-29", "2000-02-29"],
            "openinterest": [oi, oi, oi, oi],
        })

    medians = ext.median_total_open_interest(
        {"Big": frame(100), "Small": frame(1)}, start="2000-01", end="2000-02"
    )
    assert medians.index.tolist() == ["Small", "Big"]
    assert medians["Big"] == 200


def test_every_commodity_belongs_to_exactly_one_sector():
    members = [c for group in ext.SECTORS.values() for c in group]
    universe = pd.read_csv(Path(__file__).resolve().parents[1] / "data_manual/commodity_universe.csv")
    assert sorted(members) == sorted(universe.commodity)


def test_drawdown_finds_peak_trough_and_recovery():
    months = pd.period_range("2020-01", periods=6, freq="M").astype(str)
    series = pd.Series([0.10, -0.50, 0.20, 0.50, 0.30, 0.00], index=months)
    episode = ext.drawdown_episode(series)
    assert (episode["peak"], episode["trough"]) == ("2020-01", "2020-02")
    assert episode["depth"] == pytest.approx(-0.50)
    # Wealth: 1.10, 0.55, 0.66, 0.99, 1.287 -> first back above 1.10 in May.
    assert episode["recovery"] == "2020-05"
    assert episode["months_down"] == 1
    assert episode["months_to_recover"] == 3


def test_contributions_add_up_to_the_long_short_return():
    combined = synthetic_combined()
    monthly, held = ext.portfolios(combined)
    ls = ext.long_short(monthly).nearby
    table = ext.episode_contributions(combined, held, "2020-01", "2020-05")
    assert table.contribution.sum() == pytest.approx(ls.loc["2020-02":"2020-05"].sum())
    assert set(table.portfolio) == {"High4", "Low4"}


def test_refresh_month_rule():
    from refresh_monitor import common_complete_month, complete_month

    assert complete_month("2026-04-03") == pd.Period("2026-03")  # April incomplete
    assert complete_month("2026-03-31") == pd.Period("2026-03")
    assert complete_month("2026-03-30") == pd.Period("2026-02")  # misses the last business day
    assert complete_month("2026-05-29") == pd.Period("2026-05")  # Friday before a weekend
    assert common_complete_month({"CME": "2026-04-03", "ICE": "2026-11-30"}) == pd.Period("2026-03")


def test_refresh_rewrites_only_the_end_date_line():
    from refresh_monitor import SETTINGS_FILE, current_end_month, with_end_month

    text = SETTINGS_FILE.read_text()
    updated = with_end_month(text, "2026-06")
    assert current_end_month(updated) == pd.Period("2026-06")
    assert 'END_DATE = datetime.strptime("2026-06-30", "%Y-%m-%d")' in updated
    changed = [a for a, b in zip(text.splitlines(), updated.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0].startswith("END_DATE")
    with pytest.raises(ValueError):
        current_end_month("no dates here")


def test_refresh_check_changes_nothing(tmp_path, monkeypatch):
    import refresh_monitor

    copy = tmp_path / "settings.py"
    copy.write_text(refresh_monitor.SETTINGS_FILE.read_text())
    monkeypatch.setattr(refresh_monitor, "SETTINGS_FILE", copy)
    before = copy.read_text()
    assert refresh_monitor.main(["--check", "--month", "2030-01"]) == 0
    assert copy.read_text() == before


# ---------------------------------------------------------------------------
# Validation against the replicated Table 1 (needs `doit table1_figure1 extension`)
# ---------------------------------------------------------------------------


def outputs_or_skip(*paths):
    """Skip the test, naming the first missing output, unless all exist."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"Run `doit table1_figure1 extension` first (missing {missing[0].name})")


def test_monitor_series_equals_table1_high4_low4():
    """Tolerance (fixed in advance): identical to 1e-12 in every common month."""
    part2 = OUTPUT_DIR / "table1_figure1" / "monthly_portfolio_returns.csv"
    mine = OUTPUT_DIR / "extension" / "monitor_long_short.csv"
    outputs_or_skip(part2, mine)
    table1 = pd.read_csv(part2, dtype={"holding_month": str})
    table1 = table1.loc[table1.signal.eq("bm12") & table1.portfolio.eq("High4-Low4")]
    table1 = table1.pivot(index="holding_month", columns="metric", values="value")
    monitor = pd.read_csv(mine, dtype={"holding_month": str}).set_index("holding_month")
    common = monitor.index.intersection(table1.index)
    assert len(common) > 400
    pd.testing.assert_frame_equal(
        monitor.loc[common, ["nearby", "spreading"]], table1.loc[common, ["nearby", "spreading"]],
        check_names=False, atol=1e-12, rtol=0,
    )


def test_robustness_baseline_equals_table1_statistics():
    """Tolerance (fixed in advance): the baseline row matches Table 1 to 1e-9."""
    part2 = OUTPUT_DIR / "table1_figure1" / "table1_statistics.csv"
    mine = OUTPUT_DIR / "extension" / "robustness_exclusions.csv"
    outputs_or_skip(part2, mine)
    table1 = pd.read_csv(part2)
    table1 = table1.loc[table1.period.eq("paper_comparison") & table1.signal.eq("bm12")
                        & table1.portfolio.eq("High4-Low4")].set_index("metric")
    robust = pd.read_csv(mine)
    base = robust.loc[robust.kind.eq("baseline") & robust.period.eq("Paper sample")].set_index("metric")
    for metric in ["nearby", "spreading"]:
        assert base.loc[metric, "avg_ret"] == pytest.approx(table1.loc[metric, "avg_ret"], abs=1e-9)
        assert base.loc[metric, "t_stat"] == pytest.approx(table1.loc[metric, "t_stat"], abs=1e-9)


def test_turnover_is_within_its_mechanical_bounds():
    """Nearby book: 0 <= turnover <= 4 (both legs fully replaced); rolls <= total."""
    mine = OUTPUT_DIR / "extension" / "costs_turnover.csv"
    outputs_or_skip(mine)
    trades = pd.read_csv(mine)
    nearby = trades.loc[trades.metric.eq("nearby")]
    assert nearby.turnover.between(0, 4 + 1e-12).all()
    assert (trades.roll_turnover <= trades.turnover + 1e-12).all()
    assert (nearby.turnover > 0).mean() > 0.95  # monthly-listed contracts roll often
