"""Tests for the update (run_update.py): windows, verdict and generated conclusion.

Unit tests run in CI on hand-built returns; the check on the real output needs
``doit update`` and skips without it.
"""

import pandas as pd
import pytest

import run_update as up


def monthly(nearby, spreading, start="2017-01"):
    """High4-Low4 rows for the three signals with constant monthly returns."""
    months = pd.period_range(start, periods=len(nearby), freq="M").astype(str)
    rows = []
    for metric, values in [("nearby", nearby), ("spreading", spreading)]:
        for signal in ["bm12", "basis", "momentum"]:
            for month, value in zip(months, values):
                rows.append({"holding_month": month, "month": month, "signal": signal,
                             "metric": metric, "portfolio": "High4-Low4", "value": value})
    return pd.DataFrame(rows)


def test_verdict_rule():
    assert up.verdict(5.0, 2.5) == "held up"
    assert up.verdict(5.0, 1.0) == "weakened"
    assert up.verdict(-1.0, -3.0) == "reversed"


def test_windows_split_at_the_paper_sample_and_publication():
    rows = monthly([0.01, 0.02, 0.03] * 40, [0.001] * 120)
    windows = {"Before publication": ("2014-03", up.PUBLISHED),
               "Since publication": ("2019-03", "2026-11")}
    table = up.window_table(rows, windows).set_index(["window", "signal", "metric"])
    before = table.loc[("Before publication", "bm12", "nearby")]
    since = table.loc[("Since publication", "bm12", "nearby")]
    assert before.n_months == 26 and before.last_holding_month == "2019-02"
    assert since.first_holding_month == "2019-03"


def window_stats(nearby, spreading):
    """A minimal update table with chosen post-publication and full-sample numbers."""
    rows = []
    for window, (nb, spr) in {"Since publication": (nearby, spreading),
                              "Full sample": ((14.0, 4.3), (4.0, 5.8))}.items():
        for metric, (mean, t) in [("nearby", nb), ("spreading", spr)]:
            rows.append({"window": window, "signal": "bm12", "metric": metric,
                         "avg_ret": mean, "t_stat": t, "n_months": 93})
    return pd.DataFrame(rows)


def test_conclusion_states_each_premium_from_its_own_numbers():
    text = up.conclusion(window_stats((10.8, 1.13), (1.3, 0.70)))
    assert "weakened after publication" in text
    assert "both positive but not statistically significant" in text
    mixed = up.conclusion(window_stats((10.8, 2.50), (-0.5, -0.3)))
    assert "held up" in mixed and "spreading negative" in mixed


def test_real_update_matches_table1_post_publication():
    """The update's since-publication BM numbers equal Table 1's post-publication row."""
    update, part2 = up.UPDATE_DIR / "update_table.csv", up.OUTPUT_DIR / "table1_figure1" / "table1_statistics.csv"
    if not (update.exists() and part2.exists()):
        pytest.skip("Run `doit update` first")
    mine = pd.read_csv(update)
    mine = mine.loc[mine.window.eq("Since publication") & mine.signal.eq("bm12")].set_index("metric")
    theirs = pd.read_csv(part2)
    theirs = theirs.loc[theirs.period.eq("post_publication") & theirs.signal.eq("bm12")
                        & theirs.portfolio.eq("High4-Low4")].set_index("metric")
    for metric in ["nearby", "spreading"]:
        assert mine.loc[metric, "avg_ret"] == pytest.approx(theirs.loc[metric, "avg_ret"], abs=1e-9)
