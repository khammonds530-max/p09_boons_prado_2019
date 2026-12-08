"""Tests for automatic monitor updates and monthly data eligibility."""

import json

import pandas as pd
import pytest

import update_monitor as monitor


@pytest.fixture
def cached_monitor(tmp_path, monkeypatch):
    """Create temporary monitor files for scheduling tests."""

    monkeypatch.setattr(monitor, "MONITOR_DIR", tmp_path)

    for name in [
        "panel",
        "returns",
        "signals",
        "latest_curves",
        "daily_curves",
        "coverage",
    ]:
        (tmp_path / f"{name}.parquet").touch()

    metadata = {
        "updated_utc": "2026-12-04T18:00:00+00:00"
    }

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata)
    )

    return tmp_path


@pytest.mark.parametrize(
    "date, expected",
    [
        ("2026-12-04 17:59", False),
        ("2026-12-04 18:00", True),
        ("2026-12-04 19:00", True),
        ("2026-12-05 18:00", False),
        ("2026-12-06 18:00", False),
        ("2026-12-07 09:00", True),
        ("2026-12-07 18:00", True),
        ("2026-12-08 09:00", True),
    ],
)
def test_update_schedule(cached_monitor, date, expected):
    """Check the 6 PM weekday schedule and missed acquisitions."""

    now = pd.Timestamp(date, tz="America/Chicago")

    assert monitor.monitor_update_due(now) == expected

@pytest.mark.parametrize(
    "date, expected",
    [
        ("2026-12-04 18:30", False),
        ("2026-12-04 23:00", False),
        ("2026-12-05 18:00", False),
        ("2026-12-06 18:00", False),
        ("2026-12-07 09:00", False),
        ("2026-12-07 17:59", False),
        ("2026-12-07 18:00", True),
        ("2026-12-07 19:00", True),
    ],
)
def test_successful_evening_update(
    cached_monitor,
    date,
    expected,
):
    """Prevent redundant acquisitions after a successful update."""

    metadata = {
        "updated_utc": "2026-12-05T00:15:00+00:00"
    }

    (cached_monitor / "metadata.json").write_text(
        json.dumps(metadata)
    )

    now = pd.Timestamp(date, tz="America/Chicago")

    assert monitor.monitor_update_due(now) == expected

def test_missing_cache(cached_monitor):
    """Allow initial acquisition even on weekends."""

    (cached_monitor / "signals.parquet").unlink()

    now = pd.Timestamp(
        "2026-12-05 18:00",
        tz="America/Chicago",
    )

    assert monitor.monitor_update_due(now)


def test_invalid_metadata(cached_monitor):
    """Request a new update when metadata is invalid."""

    (cached_monitor / "metadata.json").write_text(
        "invalid json"
    )

    now = pd.Timestamp(
        "2026-12-07 09:00",
        tz="America/Chicago",
    )

    assert monitor.monitor_update_due(now)


@pytest.mark.parametrize(
    "current_month, latest_date, expected_month",
    [
        ("2026-12", "2026-12-01", "2026-11"),
        ("2026-12", "2026-12-30", "2026-11"),
        ("2027-01", "2026-12-27", "2026-11"),
        ("2027-01", "2027-01-04", "2026-12"),
    ],
)
def test_completed_month_data(
    current_month,
    latest_date,
    expected_month,
):
    """Exclude months until subsequent observations are available."""

    clean = pd.DataFrame({
        "date_": pd.to_datetime([
            "2026-10-30",
            "2026-11-30",
            "2026-12-01",
            latest_date,
        ])
    })

    result = monitor.completed_month_data(
        clean,
        pd.Period(current_month, freq="M"),
    )

    latest_month = (
        result["date_"].dt.to_period("M").max()
    )

    assert latest_month == pd.Period(
        expected_month,
        freq="M",
    )

@pytest.fixture
def raw_observations(monkeypatch):
    """Construct simplified raw observations for merge tests."""

    monkeypatch.setattr(
        monitor,
        "tidy_types",
        lambda frame: frame.reset_index(drop=True),
    )

    def make_frame(rows):
        frame = pd.DataFrame(
            rows,
            columns=["futcode", "date_", "settlement"],
        )
        frame["date_"] = pd.to_datetime(frame["date_"])
        return frame

    return make_frame


def test_incremental_new_month(raw_observations):
    """New monthly observations extend the existing cache."""

    cached = raw_observations([
        (1, "2026-11-30", 100.0),
    ])

    incoming = raw_observations([
        (1, "2026-12-01", 105.0),
    ])

    result = monitor.merge_monitor_data(
        cached, incoming, "2024-12-01"
    )

    assert len(result) == 2
    assert result["settlement"].tolist() == [100.0, 105.0]


def test_incremental_newer_settlement(raw_observations):
    """Newer observations replace earlier ones in the same month."""

    cached = raw_observations([
        (1, "2026-12-01", 100.0),
    ])

    incoming = raw_observations([
        (1, "2026-12-02", 105.0),
    ])

    result = monitor.merge_monitor_data(
        cached, incoming, "2024-12-01"
    )

    assert len(result) == 1
    assert result.iloc[0]["settlement"] == 105.0


def test_incremental_revision(raw_observations):
    """Incoming revisions take priority on identical dates."""

    cached = raw_observations([
        (1, "2026-12-01", 100.0),
    ])

    incoming = raw_observations([
        (1, "2026-12-01", 102.0),
    ])

    result = monitor.merge_monitor_data(
        cached, incoming, "2024-12-01"
    )

    assert len(result) == 1
    assert result.iloc[0]["settlement"] == 102.0


def test_incremental_idempotency(raw_observations):
    """Repeated acquisitions do not create duplicate observations."""

    cached = raw_observations([
        (1, "2026-11-30", 100.0),
        (1, "2026-12-01", 105.0),
    ])

    result = monitor.merge_monitor_data(
        cached, cached.copy(), "2024-12-01"
    )

    pd.testing.assert_frame_equal(result, cached)


def test_incremental_rolling_window(raw_observations):
    """Remove observations outside the rolling historical window."""

    cached = raw_observations([
        (1, "2024-11-30", 90.0),
        (1, "2024-12-31", 95.0),
    ])

    incoming = raw_observations([
        (1, "2026-12-01", 105.0),
    ])

    result = monitor.merge_monitor_data(
        cached, incoming, "2024-12-01"
    )

    assert len(result) == 2
    assert result["date_"].min() >= pd.Timestamp("2024-12-01")


def test_incremental_empty_response(raw_observations):
    """Preserve cached observations when WRDS returns nothing new."""

    cached = raw_observations([
        (1, "2026-12-01", 100.0),
    ])

    result = monitor.merge_monitor_data(
        cached, cached.iloc[:0], "2024-12-01"
    )

    pd.testing.assert_frame_equal(result, cached)

def test_daily_merge_preserves_multiple_dates():
    """Daily caching must preserve observations within the same month."""
    from update_monitor import merge_daily_data

    cached = pd.DataFrame({
        "futcode": [1, 1],
        "date_": pd.to_datetime(["2026-11-25", "2026-11-26"]),
        "settlement": [100.0, 101.0],
    })

    incoming = pd.DataFrame({
        "futcode": [1, 1],
        "date_": pd.to_datetime(["2026-11-26", "2026-11-27"]),
        "settlement": [102.0, 103.0],
    })

    result = merge_daily_data(
        cached, incoming, "2026-11-01"
    )

    assert len(result) == 3
    assert result["settlement"].tolist() == [100.0, 102.0, 103.0]


def test_daily_merge_rolling_window():
    """Daily caching must discard observations outside the window."""
    from update_monitor import merge_daily_data

    cached = pd.DataFrame({
        "futcode": [1, 1],
        "date_": pd.to_datetime(["2026-09-01", "2026-11-26"]),
        "settlement": [100.0, 101.0],
    })

    result = merge_daily_data(
        cached, cached.iloc[:0], "2026-09-07"
    )

    assert len(result) == 1
    assert result["settlement"].iloc[0] == 101.0


def test_weekly_comparison_matches_identical_contracts():
    """Weekly changes must compare the same contracts and latest dates."""
    from update_monitor import weekly_curve_comparison

    daily = pd.DataFrame({
        "ticker": ["CT"] * 5,
        "futcode": [1, 1, 2, 1, 3],
        "delivery_month": [
            "2027-03", "2027-03", "2027-05",
            "2027-03", "2027-07",
        ],
        "date_": pd.to_datetime([
            "2026-11-26",
            "2026-11-27",
            "2026-11-27",
            "2026-12-01",
            "2026-12-01",
        ]),
        "settlement": [95.0, 100.0, 105.0, 110.0, 120.0],
    })

    previous, current, comparison = weekly_curve_comparison(
        daily, "CT"
    )

    assert previous["date_"].max() == pd.Timestamp("2026-11-27")
    assert current["date_"].max() == pd.Timestamp("2026-12-01")

    assert len(comparison) == 1
    assert comparison["futcode"].iloc[0] == 1
    assert comparison["price_change"].iloc[0] == 10.0
    assert comparison["pct_change"].iloc[0] == pytest.approx(0.10)


def test_weekly_comparison_missing_previous_week():
    """Do not substitute an older week when the preceding week is missing."""
    from update_monitor import weekly_curve_comparison

    daily = pd.DataFrame({
        "ticker": ["CT", "CT"],
        "futcode": [1, 1],
        "delivery_month": ["2027-03", "2027-03"],
        "date_": pd.to_datetime([
            "2026-11-20",
            "2026-12-01",
        ]),
        "settlement": [100.0, 110.0],
    })

    previous, current, comparison = weekly_curve_comparison(
        daily, "CT"
    )

    assert previous.empty
    assert not current.empty
    assert comparison.empty

def test_latest_curve_excludes_expired_contracts(monkeypatch):
    """Latest curves must exclude post-expiry settlement observations."""

    monkeypatch.setattr(monitor, "MONITOR_TICKERS", ["CT"])

    selected = pd.DataFrame({
        "series_id": ["CT"],
        "commodity": ["Cotton"],
    })

    clean = pd.DataFrame({
        "futcode": [1, 2, 3, 4],
        "date_": pd.to_datetime([
            "2026-11-30",
            "2026-12-01",
            "2026-12-01",
            "2026-12-02",
        ]),
        "lasttrddate": pd.to_datetime([
            "2027-03-31",
            "2027-05-31",
            "2026-12-01",
            "2026-11-30",
        ]),
        "settlement": [100.0, 105.0, 110.0, 95.0],
    })

    monkeypatch.setattr(
        monitor,
        "clean_commodity",
        lambda raws, rows: (clean.copy(), []),
    )

    panel = pd.DataFrame({
        "month": [pd.Period("2026-11", freq="M")],
    })

    monkeypatch.setattr(
        monitor,
        "panel_and_returns",
        lambda *args: (panel.copy(), pd.DataFrame()),
    )

    monkeypatch.setattr(
        monitor,
        "signals_from_returns",
        lambda returns: pd.DataFrame(),
    )

    _, _, _, curves, coverage = monitor.build_monitor_dataset(
        {},
        selected,
        pd.Period("2026-12", freq="M"),
    )

    assert set(curves["futcode"]) == {2, 3}
    assert curves["date_"].max() == pd.Timestamp("2026-12-01")
    assert coverage.iloc[0]["latest_date"] == "2026-12-01"
    assert coverage.iloc[0]["n_contracts"] == 2

@pytest.fixture
def snapshot_datasets(tmp_path, monkeypatch):
    """Create synthetic datasets for snapshot publication tests."""

    monkeypatch.setattr(monitor, "MONITOR_DIR", tmp_path)

    return {
        name: pd.DataFrame({"value": [1.0]})
        for name in [
            "panel",
            "returns",
            "signals",
            "latest_curves",
            "daily_curves",
            "coverage",
        ]
    }


def test_publish_complete_snapshot(snapshot_datasets):
    """Publish all datasets and their corresponding metadata."""

    metadata = {
        "updated_utc": "2026-12-06T18:00:00+00:00"
    }

    snapshot = monitor.publish_snapshot(
        snapshot_datasets, metadata
    )

    assert monitor.current_snapshot_dir() == snapshot

    for name, expected in snapshot_datasets.items():
        actual = pd.read_parquet(
            snapshot / f"{name}.parquet"
        )
        pd.testing.assert_frame_equal(actual, expected)

    assert json.loads(
        (snapshot / "metadata.json").read_text()
    ) == metadata


def test_failed_snapshot_preserves_previous(
    snapshot_datasets, monkeypatch
):
    """A failed refresh must not replace the previous snapshot."""

    old_metadata = {
        "updated_utc": "2026-12-05T18:00:00+00:00"
    }

    previous = monitor.publish_snapshot(
        snapshot_datasets, old_metadata
    )

    original_write = monitor.to_parquet

    def failing_write(frame, path):
        if path.name == "signals.parquet":
            raise OSError("Simulated write failure")

        original_write(frame, path)

    monkeypatch.setattr(
        monitor, "to_parquet", failing_write
    )

    new_datasets = {
        name: pd.DataFrame({"value": [2.0]})
        for name in snapshot_datasets
    }

    new_metadata = {
        "updated_utc": "2026-12-06T18:00:00+00:00"
    }

    with pytest.raises(OSError, match="Simulated write failure"):
        monitor.publish_snapshot(
            new_datasets, new_metadata
        )

    assert monitor.current_snapshot_dir() == previous

    # All previous datasets must remain unchanged.
    for name, expected in snapshot_datasets.items():
        actual = pd.read_parquet(
            previous / f"{name}.parquet"
        )
        pd.testing.assert_frame_equal(actual, expected)

    # The previous successful timestamp must remain unchanged.
    assert json.loads(
        (previous / "metadata.json").read_text()
    ) == old_metadata

    # The failed snapshot must be removed.
    assert list(previous.parent.iterdir()) == [previous]


def test_successful_snapshot_replaces_pointer(snapshot_datasets):
    """Publish new data without modifying the previous snapshot."""

    previous = monitor.publish_snapshot(
        snapshot_datasets,
        {"updated_utc": "2026-12-05T18:00:00+00:00"},
    )

    new_datasets = {
        name: pd.DataFrame({"value": [2.0]})
        for name in snapshot_datasets
    }

    current = monitor.publish_snapshot(
        new_datasets,
        {"updated_utc": "2026-12-06T18:00:00+00:00"},
    )

    assert current != previous
    assert monitor.current_snapshot_dir() == current

    for name in snapshot_datasets:
        old = pd.read_parquet(previous / f"{name}.parquet")
        new = pd.read_parquet(current / f"{name}.parquet")

        assert old["value"].iloc[0] == 1.0
        assert new["value"].iloc[0] == 2.0