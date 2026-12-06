"""Tests for the Datastream futures pull and its cleaning step.

Two kinds of tests, as the course asks:

- **Unit tests** (offline, run in CI) check the code on small frames built by
  hand: the committed window cannot be overridden, the query binds the series
  and the window, the cache is reused and invalidated correctly, and each
  cleaning rule does what its docstring says.
- **Validation tests** check the pulled data against things known
  independently of the code. They need the WRDS data, so they skip in CI with a
  message saying what to run. Each tolerance was fixed when the test was
  written, before the test was run on the data, and is stated in the test.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import clean_datastream_futures as clean
import pull_datastream_futures as puller
import settings
from build_futures_panel import build_futures_panel
from build_futures_returns import build_monthly_returns
from datastream_config import (
    CLEAN_DIR,
    RAW_DIR,
    UNIVERSE_FILE,
    clean_path,
    load_series_map,
    raw_path,
)

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_window_is_a_committed_constant():
    """The data window cannot come from .env, the environment or the CLI."""
    for name in ["START_DATE", "PAPER_END_DATE", "END_DATE"]:
        with pytest.raises(ValueError, match="committed constant"):
            settings.config(name)
    assert settings.START_DATE < settings.PAPER_END_DATE < settings.END_DATE


def test_query_binds_series_and_window():
    """One series is a contract name and an exchange ticker, in USD, in the window."""
    sql, params = puller.build_query("CORN", "ZC", "1959-07-01", "2026-03-31")
    assert params == {"contrname": "CORN", "exchtickersymb": "ZC",
                      "start_date": "1959-07-01", "end_date": "2026-03-31"}
    for clause in ["c.contrname = %(contrname)s", "c.exchtickersymb = %(exchtickersymb)s",
                   "c.isocurrcode = 'USD'", "BETWEEN %(start_date)s AND %(end_date)s",
                   "settlement IS NOT NULL",
                   "DISTINCT ON (p.futcode, date_trunc('month', p.date_))",
                   "date_trunc('month', p.date_), p.date_ DESC"]:
        assert clause in sql


class FakeWRDS:
    """Stands in for ``wrds.Connection``: counts queries and closes."""

    def __init__(self, log):
        self.log = log

    def raw_sql(self, sql, params):
        self.log["queries"].append(params["exchtickersymb"])
        return pd.DataFrame({
            "futcode": [1], "contrname": [params["contrname"]], "dsmnem": ["X"],
            "contrdate": ["0320"], "lasttrddate": [pd.Timestamp("2020-03-13")],
            "date_": [pd.Timestamp("2020-01-31")], "settlement": [100.0],
            "volume": [1.0], "openinterest": [2.0],
        })

    def close(self):
        self.log["closed"] += 1


def _series_map():
    return pd.DataFrame({
        "commodity": ["Corn", "Wheat"], "ticker": ["C", "W"], "series_id": ["ZC", "ZW"],
        "contrname": ["CORN", "WHEAT COMPOSITE FUTURES"], "exchtickersymb": ["ZC", "ZW"],
        "role": ["use", "use"], "first_delivery": ["", ""], "last_delivery": ["", ""],
        "reconcile_with": ["", ""], "note": ["", ""],
    })


def test_pull_reuses_cache_and_repulls_when_window_or_file_changes(tmp_path, monkeypatch):
    """The manifest decides what is downloaded; one connection, closed once."""
    log = {"queries": [], "closed": 0, "connects": 0}

    def connect():
        log["connects"] += 1
        return FakeWRDS(log)

    kwargs = {"series_map": _series_map(), "raw_dir": tmp_path / "raw",
              "manifest_file": tmp_path / "manifest.json", "connect": connect}
    puller.pull(**kwargs)
    assert log == {"queries": ["ZC", "ZW"], "closed": 1, "connects": 1}
    manifest = json.loads((tmp_path / "manifest.json").read_text())["files"]
    assert manifest["ZC"]["end"] == settings.END_DATE.strftime("%Y-%m-%d")

    puller.pull(**kwargs)  # everything cached: no connection at all
    assert log["connects"] == 1

    raw_path("ZW", tmp_path / "raw").write_bytes(b"edited")  # a changed file
    puller.pull(**kwargs)
    assert log["queries"][-1:] == ["ZW"] and log["connects"] == 2

    monkeypatch.setattr(puller, "END_DATE", pd.Timestamp("2026-06-30"))  # a new edition
    puller.pull(**kwargs)
    assert log["queries"][-2:] == ["ZC", "ZW"] and log["closed"] == 3


def test_pulled_columns_have_numpy_types():
    """Nullable driver types (pd.NA) become NaN, which np.isfinite sees as missing."""
    frame = puller.tidy_types(pd.DataFrame({
        "futcode": pd.array([1, 2], dtype="Int64"), "contrname": ["CORN", "CORN"],
        "dsmnem": ["A", "B"], "contrdate": ["0320", "0520"],
        "lasttrddate": ["2020-03-13", None], "date_": ["2020-01-31", "2020-01-31"],
        "settlement": pd.array([100.0, None], dtype="Float64"),
        "volume": pd.array([1, None], dtype="Int64"), "openinterest": [2.0, 3.0],
    }))
    assert frame.settlement.dtype == "float64" and frame.volume.dtype == "float64"
    assert np.isnan(frame.settlement.iloc[1]) and frame.lasttrddate.isna().iloc[1]


def test_pull_refuses_an_empty_series(tmp_path):
    """A series with no rows stops the pull instead of shrinking the universe."""
    class Empty(FakeWRDS):
        def raw_sql(self, sql, params):
            return pd.DataFrame()

    log = {"queries": [], "closed": 0}
    with pytest.raises(RuntimeError, match="No WRDS rows"):
        puller.pull(series_map=_series_map(), raw_dir=tmp_path, connect=lambda: Empty(log),
                    manifest_file=tmp_path / "m.json")
    assert log["closed"] == 1


def test_delivery_month_century_and_placeholder_dates():
    """MMYY goes to the century nearest the last trading day; placeholders are flagged."""
    months, consistent = clean.delivery_month(
        pd.Series(["0175", "0105", "1229"]),
        pd.Series(pd.to_datetime(["1975-01-14", "2004-12-14", "2026-09-25"])),
    )
    assert list(months.astype(str)) == ["1975-01", "2005-01", "2029-12"]
    assert list(consistent) == [True, True, False]


def _contract(futcode, contrdate, dates, price=100.0, ltd=None, series="A"):
    dates = pd.to_datetime(dates)
    return pd.DataFrame({
        "futcode": futcode, "contrname": "X", "dsmnem": f"X{contrdate}",
        "contrdate": contrdate, "lasttrddate": pd.Timestamp(ltd) if ltd else pd.NaT,
        "date_": dates, "settlement": price, "volume": 1.0, "openinterest": 1.0,
    })


def test_fill_last_trade_date_and_drop_zero_settlements():
    """Empty last trading days take the last settlement date; zero prices go."""
    raw = pd.concat([
        _contract(1, "0375", ["1975-01-31", "1975-02-28"]),
        _contract(2, "0575", ["1975-01-31", "1975-02-28", "1975-03-31"], ltd="1975-05-14"),
    ])
    raw.loc[raw.date_.eq("1975-03-31"), "settlement"] = 0.0
    row = SimpleNamespace(series_id="A", first_delivery="", last_delivery="")
    out, log = clean.clean_series(raw, row)
    assert log["zero_settlements_dropped"] == 1
    assert out.set_index("futcode").lasttrddate.groupby(level=0).first().tolist() == [
        pd.Timestamp("1975-02-28"), pd.Timestamp("1975-05-14")]
    assert out.lasttrddate_filled.tolist() == [True, True, False, False]


def test_keep_one_code_per_contract_prefers_the_longer_history():
    """Two codes for one delivery month: keep the one observed more often."""
    raw = pd.concat([
        _contract(7, "0375", ["1975-02-28"], ltd="1975-03-14"),
        _contract(9, "0375", ["1975-01-31", "1975-02-28"], ltd="1975-03-14"),
    ])
    raw["delivery_month"] = pd.Period("1975-03", "M")
    kept, dropped = clean.keep_one_code_per_contract(raw)
    assert kept.futcode.unique().tolist() == [9] and dropped == 1


def test_splice_is_by_contract_so_no_return_crosses_series():
    """Old series up to last_delivery, successor after; returns stay within a contract."""
    months = pd.date_range("2006-01-31", "2007-06-30", freq="ME")
    old = pd.concat([_contract(100 + m, f"{m:02d}06", months[months < f"2006-{m:02d}-01"],
                               price=50.0 + m, ltd=f"2006-{m:02d}-20") for m in range(1, 13)])
    new = pd.concat([_contract(200 + m, f"{m:02d}{y % 100:02d}",
                               months[months < f"{y}-{m:02d}-01"], price=60.0 + m,
                               ltd=f"{y}-{m:02d}-20")
                     for y in [2006, 2007] for m in range(1, 13)])
    rows = pd.DataFrame({
        "commodity": ["G", "G"], "series_id": ["OLD", "NEW"],
        "first_delivery": ["", "2007-01"], "last_delivery": ["2006-12", ""],
    })
    out, _ = clean.clean_commodity({"OLD": old, "NEW": new}, rows)
    by_series = out.groupby("series_id").delivery_month.agg(["min", "max"])
    assert by_series.loc["OLD", "max"] == "2006-12" and by_series.loc["NEW", "min"] == "2007-01"

    panel = build_futures_panel(out)
    returns = build_monthly_returns(out, panel)
    assert returns.monthly_return.notna().sum() > 0
    # In 2006-10 the eligible contracts straddle the splice (Jan-2007 onward is new).
    october = panel[panel.month.astype(str).eq("2006-10")].sort_values("nearby_rank")
    assert october.series_id.tolist() == ["NEW", "NEW", "NEW", "NEW"]
    september = panel[panel.month.astype(str).eq("2006-09")].sort_values("nearby_rank")
    assert september.series_id.tolist() == ["OLD", "NEW", "NEW", "NEW"]

    gap = rows.assign(first_delivery=["", "2007-03"])
    with pytest.raises(ValueError, match="adjacent"):
        clean.clean_commodity({"OLD": old, "NEW": new}, gap)


# ---------------------------------------------------------------------------
# Validation tests (need the pulled data; skipped in CI)
# ---------------------------------------------------------------------------

SERIES = load_series_map()
USE = SERIES[SERIES.role.eq("use")]
TICKERS = pd.read_csv(UNIVERSE_FILE).ticker.tolist()
HAVE_RAW = all(raw_path(sid).exists() for sid in SERIES.series_id)
HAVE_CLEAN = all(clean_path(t).exists() for t in TICKERS)
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason=f"needs {RAW_DIR}: run `doit futures_pull` (WRDS)")
needs_clean = pytest.mark.skipif(not HAVE_CLEAN, reason=f"needs {CLEAN_DIR}: run `doit futures_clean`")
END_MONTH = pd.Period(settings.END_DATE, "M")


def _month_end_prices(series_id):
    """Month-end settlement by delivery month for one raw series (rules 1-5 applied)."""
    raw = puller.load_raw(series_id)
    raw = clean.fill_last_trade_date(raw[raw.settlement.ne(0)])
    raw["delivery_month"], ok = clean.delivery_month(raw.contrdate, raw.lasttrddate)
    raw, _, _ = clean.fix_scale_errors(raw[ok])
    raw["month"] = raw.date_.dt.to_period("M")
    raw = raw[raw.date_.eq(raw.groupby("month").date_.transform("max"))]
    return raw.groupby(["date_", "delivery_month"]).settlement.mean()


RECONCILE_PAIRS = list(
    SERIES.loc[SERIES.reconcile_with.ne(""), ["series_id", "reconcile_with"]]
    .itertuples(index=False, name=None)
)


@needs_raw
@pytest.mark.parametrize("series_id,other", RECONCILE_PAIRS)
def test_series_reconcile_with_a_second_source(series_id, other):
    """Two Datastream series of one commodity agree where both quote a contract.

    The composite series this project uses replaced the legacy pit series the
    previous pull used (rice: the composite against the legacy series it is
    spliced to). Where both quote the same delivery month on the same
    month-end, their settlements must agree.
    Tolerance (fixed in advance): at least 1,000 common contract-month-ends,
    and at least 99% of them within 1% of each other.
    """
    a, b = _month_end_prices(series_id), _month_end_prices(other)
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    both = both[(both.a > 0) & (both.b > 0)]
    close = (both.a / both.b - 1).abs().le(0.01)
    assert len(both) >= 1000, f"only {len(both)} common observations"
    assert close.mean() >= 0.99, f"{close.mean():.2%} within 1%"


@needs_clean
def test_coverage_has_no_breaks_and_reaches_end_date():
    """Every commodity is observed in every month from its first through END_DATE.

    Checked on the combined clean files the analysis reads (Datastream, then
    Databento for the CME commodities).

    Tolerance (fixed in advance): zero missing months, last month = END_DATE.
    """
    for ticker in TICKERS:
        months = pd.to_datetime(clean.load_clean(ticker, CLEAN_DIR).date_).dt.to_period("M").unique()
        span = pd.period_range(months.min(), END_MONTH, freq="M")
        assert months.max() == END_MONTH, ticker
        assert len(span.difference(months)) == 0, ticker


@needs_clean
def test_no_price_unit_breaks_within_a_contract():
    """A contract's month-end price never moves by a factor of five in a month.

    A move that large is a change of quoting unit (cents to dollars), not a
    market move, and would create a spurious return.
    Tolerance (fixed in advance): zero such moves among positive prices.
    """
    for ticker in TICKERS:
        c = clean.load_clean(ticker, CLEAN_DIR).sort_values(["futcode", "date_"])
        c = c[c.settlement > 0]
        ratio = c.groupby("futcode").settlement.pct_change().add(1).dropna()
        assert ratio.between(1 / 5, 5).all(), f"{ticker}: {(~ratio.between(1 / 5, 5)).sum()} breaks"


@needs_clean
def test_panel_ranking_follows_delivery_order():
    """The panel ranks by last trading day then futcode; that must equal delivery order.

    Datastream gives the March 2007 NYMEX gasoline and heating oil contracts the
    February contract's last trading day; the futcode tie-break still orders
    them correctly, and this test makes sure no such error reorders a panel.
    Tolerance (fixed in advance): zero months in which nearby ranks disagree
    with delivery months.
    """
    for ticker in TICKERS:
        panel = build_futures_panel(clean.load_clean(ticker, CLEAN_DIR))
        by_rank = panel.sort_values(["month", "nearby_rank"])
        steps = by_rank.groupby("month").delivery_month.apply(
            lambda d: (pd.PeriodIndex(d, freq="M").asi8[1:] > pd.PeriodIndex(d, freq="M").asi8[:-1]).all())
        assert steps.all(), f"{ticker}: {list(steps[~steps].index[:3])}"


@needs_clean
def test_enough_contracts_and_returns_for_basis_momentum():
    """Basis-momentum needs the first two nearby contracts and their returns.

    Tolerance (fixed in advance): across commodity-months before END_DATE, at
    least 99% have two eligible contracts and at least 98% of first- and
    second-nearby positions have a month-end-to-month-end return.
    """
    two, returns = [], []
    for ticker in TICKERS:
        raw = clean.load_clean(ticker, CLEAN_DIR)
        panel = build_futures_panel(raw)
        ret = build_monthly_returns(raw, panel)
        ret = ret[ret.month < END_MONTH]
        two.append(ret.groupby("month").nearby_rank.max().ge(2))
        returns.append(ret.loc[ret.nearby_rank.le(2), "monthly_return"].notna())
    two, returns = pd.concat(two), pd.concat(returns)
    assert two.mean() >= 0.99, f"{two.mean():.2%} of months have two contracts"
    assert returns.mean() >= 0.98, f"{returns.mean():.2%} of positions have a return"
    assert np.isfinite(returns.sum())


def test_scale_errors_are_rescaled_or_dropped():
    """A cents/dollars slip is rescaled; another off-curve quote is dropped."""
    raw = pd.concat([
        _contract(1, "0375", ["1975-01-31"], price=300.0, ltd="1975-03-14"),
        _contract(2, "0575", ["1975-01-31"], price=3.1, ltd="1975-05-14"),
        _contract(3, "0775", ["1975-01-31"], price=310.0, ltd="1975-07-14"),
        _contract(4, "0975", ["1975-01-31"], price=31.0, ltd="1975-09-14"),
        _contract(5, "1275", ["1975-01-31"], price=-5.0, ltd="1975-12-12"),
    ]).reset_index(drop=True)
    out, rescaled, dropped = clean.fix_scale_errors(raw)
    assert (rescaled, dropped) == (1, 1)
    assert out.set_index("futcode").settlement.to_dict() == {1: 300.0, 2: 310.0, 3: 310.0, 5: -5.0}
