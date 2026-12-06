"""Tests for the Databento pull, cleaning, source combination and validation.

Unit tests use hand-built frames and run in CI without a Databento key. The
validation tests read the files written by ``doit futures_validation`` and
``doit futures_combine`` and skip, saying what to run, when they are missing.
"""

import numpy as np
import pandas as pd
import pytest

import clean_databento_futures as cdb
import combine_futures_sources as comb
import pull_databento_futures as pdb
import validate_databento as val
from datastream_config import (
    CLEAN_DIR,
    DATASTREAM_CLEAN_DIR,
    SOURCES_FILE,
    UNIVERSE_FILE,
    clean_path,
    load_series_map,
)

# ---------------------------------------------------------------------------
# Pull
# ---------------------------------------------------------------------------


def test_globex_roots_are_the_17_cme_commodities():
    roots = pdb.databento_roots(load_series_map())
    assert roots.commodity.nunique() == 17
    assert not roots.root.isin(["CT", "KC", "CC", "OJ", "RR", "HU"]).any()
    lumber = roots.loc[roots.commodity.eq("Lumber")].set_index("root")
    assert lumber.loc["LBS", "last_delivery"] == "2023-05"
    assert lumber.loc["LBR", "first_delivery"] == "2023-06"


def test_month_window_starts_on_the_last_weekday():
    start, end = pdb.month_window("2024-06")  # 30 June 2024 is a Sunday
    assert start == pd.Timestamp("2024-06-28", tz="UTC")
    assert end - start == pd.Timedelta(hours=pdb.WINDOW_HOURS)
    assert pdb.month_window("2024-07")[0] == pd.Timestamp("2024-07-31", tz="UTC")


def test_only_missing_months_are_pulled():
    assert pdb.months_to_pull("2010-06", "2010-09", {"2010-07": {}}) == [
        "2010-06", "2010-08", "2010-09"]


def test_outright_rows_drop_spreads_and_keep_each_decade():
    mapping = {
        "ZCN0": [{"d0": "2010-06-04", "d1": "2010-07-14", "s": "1"},
                 {"d0": "2017-10-05", "d1": "2020-07-14", "s": "2"}],
        "ZCN0-ZCU0": [{"d0": "2010-06-04", "d1": "2010-07-14", "s": "3"}],
        "ZC:CF U0Z0H1K1": [{"d0": "2010-06-04", "d1": "2010-09-14", "s": "4"}],
        "UD:1V: VT 0620": [{"d0": "2010-06-04", "d1": "2010-06-05", "s": "5"}],
    }
    rows = pd.DataFrame(pdb.outright_rows("ZC", mapping))
    assert sorted(rows.instrument_id) == [1, 2]
    assert rows.d1.iloc[0] == pd.Timestamp("2010-07-15", tz="UTC")  # inclusive end


def test_active_ids_overlap_the_window():
    inst = pd.DataFrame({
        "instrument_id": [1, 2, 3],
        "d0": pd.to_datetime(["2010-01-01", "2010-07-01", "2010-03-01"], utc=True),
        "d1": pd.to_datetime(["2010-06-30", "2010-12-31", "2010-07-02"], utc=True),
    })
    start, end = pd.Timestamp("2010-06-30", tz="UTC"), pd.Timestamp("2010-07-01 12:00", tz="UTC")
    assert pdb.active_ids(inst, start, end) == [2, 3]


def statistics_records():
    """Preliminary then final settlement for one day, open interest, a deletion."""
    return pd.DataFrame({
        "ts_recv": pd.to_datetime(["2024-01-31 19:15", "2024-02-01 00:00",
                                   "2024-02-01 06:00", "2024-02-01 07:00"], utc=True),
        "ts_ref": pd.to_datetime(["2024-01-31"] * 4, utc=True),
        "instrument_id": [7, 7, 7, 7],
        "stat_type": [pdb.SETTLEMENT, pdb.SETTLEMENT, pdb.OPEN_INTEREST, pdb.SETTLEMENT],
        "price": [100.0, 101.0, np.nan, 999.0],
        "quantity": [0, 0, 5000, 0],
        "stat_flags": [2, 3, 0, 2],
        "update_action": [1, 1, 1, 2],
    })


def test_final_settlement_wins_and_deletions_are_ignored():
    out = pdb.final_statistics(statistics_records())
    assert len(out) == 1
    row = out.iloc[0]
    assert row.date == pd.Timestamp("2024-01-31")
    assert row.settlement == 101.0 and row.open_interest == 5000


def test_records_without_a_reference_date_are_ignored():
    records = statistics_records()
    records.loc[1, "ts_ref"] = pd.NaT
    assert pdb.final_statistics(records).settlement.item() == 100.0


def test_preliminary_is_used_when_no_final_exists():
    records = statistics_records().iloc[[0, 2]]
    assert pdb.final_statistics(records).settlement.item() == 100.0


def test_reused_instrument_id_is_assigned_by_expiry():
    """CME reused id 13 for a feeder cattle and later a lumber contract."""
    definitions = pd.DataFrame({
        "instrument_id": [13, 13],
        "raw_symbol": ["GFQ2", "LBSF9"],
        "root": ["GF", "LBS"],
        "expiration": pd.to_datetime(["2012-08-30 17:00", "2019-01-15 18:05"]),
        "maturity_year": [2012, 2019],
        "maturity_month": [8, 1],
    })
    settlements = pd.DataFrame({
        "instrument_id": [13, 13, 13],
        "date": pd.to_datetime(["2012-06-29", "2012-08-30", "2018-06-29"]),
        "settlement": [150.0, 152.0, 450.0],
        "open_interest": [1.0, 2.0, 3.0],
    })

    settlements["instrument_id"] = settlements["instrument_id"].astype("object")
    definitions["instrument_id"] = definitions["instrument_id"].astype("uint32")
    out = pdb.assign_contracts(settlements, definitions).sort_values("date")
    assert out.raw_symbol.tolist() == ["GFQ2", "GFQ2", "LBSF9"]  # expiry day still counts
    late = settlements.assign(date=pd.to_datetime(["2019-02-28"] * 3))
    assert pdb.assign_contracts(late, definitions).raw_symbol.isna().all()


def test_post_expiry_prints_are_not_looked_up_again():
    definitions = pd.DataFrame({
        "instrument_id": [2], "raw_symbol": ["GFV0"], "root": ["GF"],
        "expiration": pd.to_datetime(["2010-10-28 17:00"]),
        "maturity_year": [2010], "maturity_month": [10],
    })
    settlements = pd.DataFrame({
        "instrument_id": [2, 2, 3], "date": pd.to_datetime(["2010-09-30", "2010-10-29", "2010-10-29"]),
        "settlement": [110.0, 111.0, 50.0], "open_interest": [1.0, 2.0, 3.0],
    })

    settlements["instrument_id"] = settlements["instrument_id"].astype("object")
    definitions["instrument_id"] = definitions["instrument_id"].astype("uint32")
    # 2010-10-29 is the day after GFV0 expired: a cash-settlement print, not missing.
    # Instrument 3 has no definition at all and still needs one.
    assert pdb.needing_definition(settlements, definitions).instrument_id.tolist() == [3]


def test_definition_root_comes_from_the_raw_symbol():
    records = pd.DataFrame({
        "ts_recv": pd.to_datetime(["2018-01-01", "2018-01-02"], utc=True),
        "instrument_id": [13, 13], "raw_symbol": ["LBSF9", "LBSF9"],
        "expiration": pd.to_datetime(["2019-01-15 18:05"] * 2, utc=True),
        "maturity_year": [2019, 2019], "maturity_month": [1, 1],
    })
    rows = pdb.definition_rows(records)
    assert len(rows) == 1 and rows.root.item() == "LBS"
    assert rows.expiration.dt.tz is None


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def databento_inputs():
    """Two lumber contracts on two roots and a corn contract, two month-ends."""
    definitions = pd.DataFrame({
        "instrument_id": [1, 2, 3, 4],
        "raw_symbol": ["LBSK3", "LBRN3", "LBSN3", "ZCH4"],
        "root": ["LBS", "LBR", "LBS", "ZC"],
        "expiration": pd.to_datetime(["2023-05-15 17:05", "2023-07-14 17:05",
                                      "2023-07-14 17:05", "2024-03-14 17:01"]),
        "maturity_year": [2023, 2023, 2023, 2024],
        "maturity_month": [5, 7, 7, 3],
    })
    settlements = pd.DataFrame({
        "instrument_id": [1, 1, 2, 3, 2, 4],
        "date": pd.to_datetime(["2023-04-27", "2023-04-28", "2023-04-28",
                                "2023-04-28", "2023-05-31", "2023-05-31"]),
        "settlement": [500.0, 505.0, 520.0, 0.0, 530.0, 450.0],
        "open_interest": [10, 11, 12, 13, 14, 15],
    })
    return settlements, definitions


def test_clean_keeps_month_end_and_the_series_windows():
    settlements, definitions = databento_inputs()
    roots = pdb.databento_roots(load_series_map())
    clean, log = cdb.clean_commodity(settlements, definitions,
                                     roots.loc[roots.commodity.eq("Lumber")])
    # LBS keeps delivery months up to 2023-05 and LBR from 2023-06; LBSN3 is out.
    assert set(clean.dsmnem) == {"LBSK3", "LBRN3"}
    lbsk3 = clean.loc[clean.dsmnem.eq("LBSK3")]
    assert len(lbsk3) == 1 and lbsk3.settlement.item() == 505.0  # last date of April
    assert clean.futcode.min() > cdb.ID_OFFSET
    assert clean.loc[clean.dsmnem.eq("LBRN3"), "contrdate"].iloc[0] == "0723"
    assert clean.lasttrddate.dt.hour.eq(0).all()
    assert list(clean.columns) == cdb.CLEAN_COLUMNS
    assert log["zero_settlements_dropped"] == 0  # LBSN3's zero was outside the window


def test_a_reissued_id_stays_one_contract():
    """The same contract under two ids: one code, one price per date."""
    definitions = pd.DataFrame({
        "instrument_id": [10, 11], "raw_symbol": ["ZCH4", "ZCH4"], "root": ["ZC", "ZC"],
        "expiration": pd.to_datetime(["2024-03-14 17:01"] * 2),
        "maturity_year": [2024, 2024], "maturity_month": [3, 3],
    })
    settlements = pd.DataFrame({
        "instrument_id": [10, 11, 11, 11],
        "date": pd.to_datetime(["2023-10-31", "2023-10-31", "2023-11-30", "2023-12-29"]),
        "settlement": [480.0, 480.25, 470.0, 460.0], "open_interest": [1.0, 2.0, 3.0, 4.0],
    })
    roots = pdb.databento_roots(load_series_map())
    clean, log = cdb.clean_commodity(settlements, definitions, roots.loc[roots.commodity.eq("Corn")])
    assert clean.futcode.nunique() == 1 and len(clean) == 3
    assert clean.futcode.iloc[0] == cdb.ID_OFFSET + 202403
    assert clean.settlement.iloc[0] == 480.25  # id 11 has more observations
    assert log["reissued_id_duplicates"] == 1


def test_zero_settlements_are_dropped():
    settlements, definitions = databento_inputs()
    settlements.loc[settlements.instrument_id.eq(4), "settlement"] = 0.0
    roots = pdb.databento_roots(load_series_map())
    clean, log = cdb.clean_commodity(settlements, definitions, roots.loc[roots.commodity.eq("Corn")])
    assert clean.empty and log["zero_settlements_dropped"] == 1


# ---------------------------------------------------------------------------
# Combining sources
# ---------------------------------------------------------------------------


def contract_months(rows):
    """(futcode, delivery_month, date, settlement) tuples in the clean schema."""
    frame = pd.DataFrame(rows, columns=["futcode", "delivery_month", "date_", "settlement"])
    frame["date_"] = pd.to_datetime(frame.date_)
    frame["lasttrddate"] = pd.to_datetime(frame.delivery_month + "-14")
    return frame


def test_splice_uses_datastream_through_its_last_complete_month():
    datastream = contract_months([
        (11, "2026-05", "2026-02-27", 100.0), (11, "2026-05", "2026-03-31", 101.0),
        (11, "2026-05", "2026-04-03", 102.0),  # April incomplete in Datastream
    ])
    databento = contract_months([
        (cdb.ID_OFFSET + 5, "2026-05", "2026-03-31", 101.0),
        (cdb.ID_OFFSET + 5, "2026-05", "2026-04-30", 103.0),
        (cdb.ID_OFFSET + 6, "2026-07", "2026-04-30", 110.0),
    ])
    combined, summary = comb.splice(datastream, databento)
    assert summary["datastream_through"] == "2026-03" and summary["databento_from"] == "2026-04"
    april = combined.loc[combined.date_.dt.to_period("M").astype(str).eq("2026-04")]
    assert set(april.futcode) == {11, cdb.ID_OFFSET + 6}  # May contract keeps its code
    assert april.loc[april.futcode.eq(11), "settlement"].item() == 103.0  # Databento price
    assert summary["contracts_mapped"] == 1 and summary["contracts_new"] == 1


def test_splice_converts_databento_to_datastream_units():
    """Rough rice: Datastream in cents, Databento in dollars per hundredweight."""
    datastream = contract_months([(11, "2026-05", "2026-02-27", 1250.0),
                                  (11, "2026-05", "2026-03-31", 1261.5)])
    databento = contract_months([(cdb.ID_OFFSET + 5, "2026-05", "2026-03-31", 12.615),
                                 (cdb.ID_OFFSET + 5, "2026-05", "2026-04-30", 13.0)])
    assert comb.unit_factor(datastream, databento) == 100.0
    combined, summary = comb.splice(datastream, databento)
    assert combined.settlement.iloc[-1] == pytest.approx(1300.0)
    assert summary["databento_unit_factor"] == 100.0


def test_unit_factor_refuses_a_ratio_that_is_not_a_power_of_ten():
    datastream = contract_months([(11, "2026-05", "2026-03-31", 150.0)])
    databento = contract_months([(cdb.ID_OFFSET + 5, "2026-05", "2026-03-31", 100.0)])
    with pytest.raises(ValueError):
        comb.unit_factor(datastream, databento)


def test_splice_without_newer_databento_rows_is_datastream_unchanged():
    datastream = contract_months([(11, "2026-05", "2026-03-31", 101.0)])
    databento = contract_months([(cdb.ID_OFFSET + 5, "2026-05", "2026-03-31", 101.0)])
    combined, summary = comb.splice(datastream, databento)
    pd.testing.assert_frame_equal(combined, datastream)
    assert summary["rows_databento"] == 0


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------


def test_price_comparison_matches_contract_and_date():
    ds = contract_months([(1, "2024-03", "2024-01-31", 100.0), (1, "2024-03", "2024-02-29", 0.0)])
    db = contract_months([(9, "2024-03", "2024-01-31", 100.01), (9, "2024-03", "2024-02-29", 5.0)])
    matched = val.price_comparison(ds, db)
    assert len(matched) == 2
    assert matched.relative_difference.iloc[0] == pytest.approx(1e-4)
    assert np.isnan(matched.relative_difference.iloc[1])  # no relative change from zero


def test_summary_passes_only_when_every_tolerance_holds():
    months = pd.period_range("2015-01", periods=80, freq="M").astype(str)
    r = np.random.default_rng(0).normal(0, 0.05, 80)
    returns = pd.DataFrame({"month": months, "same_contract": True,
                            "monthly_return_datastream": r, "monthly_return_databento": r + 1e-5})
    returns["difference"] = returns.monthly_return_databento - returns.monthly_return_datastream
    prices = pd.DataFrame({"relative_difference": np.zeros(200)})
    assert val.summarize_commodity(prices, returns, "X")["passes"]
    shifted = returns.assign(monthly_return_databento=r + 0.01)
    shifted["difference"] = 0.01
    assert not val.summarize_commodity(prices, shifted, "X")["passes"]
    assert not val.summarize_commodity(prices, returns.head(30), "X")["passes"]  # too short


# ---------------------------------------------------------------------------
# Validation on the real data (needs `doit futures_validation futures_combine`)
# ---------------------------------------------------------------------------


def need(*paths):
    """Skip unless every path exists."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"Run `doit futures_validation futures_combine` first (missing {missing[0].name})")


def test_every_cme_commodity_reconciles_with_databento():
    """Tolerances fixed in advance (2026-12-05), see validate_databento.py.

    Per commodity: >= 60 matched first-nearby months; >= 99% of matched
    month-end settlements within 0.05%; >= 95% of first-nearby returns within
    0.10 pp; return correlation >= 0.99; the same contract in >= 95% of months.
    """
    path = val.OUTPUT_DIR / "databento_validation.csv"
    need(path)
    table = pd.read_csv(path)
    assert len(table) == 17
    failing = table.loc[~table.passes, "commodity"].tolist()
    assert not failing, f"Outside the pre-set tolerances: {failing}"


def test_combined_files_switch_once_and_never_overlap():
    """Datastream rows end where Databento rows begin, for every commodity."""
    need(SOURCES_FILE)
    sources = pd.read_csv(SOURCES_FILE)
    universe = pd.read_csv(UNIVERSE_FILE)
    assert len(sources) == len(universe)
    for row in sources.itertuples(index=False):
        combined = pd.read_parquet(clean_path(row.ticker, CLEAN_DIR))
        months = pd.to_datetime(combined.date_).dt.to_period("M")
        from_databento = combined.series_id.str.startswith("DB_")
        if from_databento.any():
            assert months[from_databento].min() > pd.Period(row.datastream_through, "M")
            assert months[~from_databento].max() <= pd.Period(row.datastream_through, "M")
        datastream = pd.read_parquet(clean_path(row.ticker, DATASTREAM_CLEAN_DIR))
        through = months <= pd.Period(row.datastream_through, "M")
        assert len(combined.loc[through]) == row.rows_datastream
        assert len(datastream) >= row.rows_datastream
