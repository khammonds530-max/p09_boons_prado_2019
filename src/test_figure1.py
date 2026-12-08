"""Regression tests for Figure 1 cumulative log returns."""

import numpy as np
import pandas as pd

import run_figure1
from table1 import SIGNALS


def test_cumulative_log_returns_preserve_gaps_and_basis_sign(
    monkeypatch, tmp_path
):
    """Inspect the plotted data for common-month gaps and reversed basis."""

    monthly = pd.DataFrame([
        {
            "holding_month": month,
            "signal": signal,
            "metric": "nearby",
            "portfolio": "High4-Low4",
            "value": value,
        }
        for month, values in [
            ("2010-01", [0.10, -0.05, 0.02]),
            ("2010-02", [0.20, np.nan, 0.03]),
            # March is missing altogether.
            ("2010-04", [0.30, -0.10, -0.01]),
        ]
        for signal, value in zip(SIGNALS, values)
    ])

    original = monthly.copy(deep=True)
    captured = {}
    original_subplots = run_figure1.plt.subplots

    def capture_subplots(*args, **kwargs):
        fig, axes = original_subplots(*args, **kwargs)
        captured["axes"] = axes
        return fig, axes

    monkeypatch.setattr(
        run_figure1.plt,
        "subplots",
        capture_subplots,
    )

    filename = tmp_path / "figure1.png"

    run_figure1.plot_figure1(
        monthly,
        "2010-01",
        "2010-04",
        filename,
    )

    assert filename.is_file()

    # The first three lines are the strategy return series.
    lines = captured["axes"][0].get_lines()[:len(SIGNALS)]
    assert len(lines) == 3

    first = np.log1p([0.10, 0.05, 0.02])

    last = first + np.log1p(
        [0.30, 0.10, -0.01]
    )

    for i, line in enumerate(lines):
        months = pd.DatetimeIndex(
            line.get_xdata()
        ).to_period("M").astype(str)

        assert list(months) == [
            "2009-12",
            "2010-01",
            "2010-02",
            "2010-03",
            "2010-04",
        ]

        np.testing.assert_allclose(
            line.get_ydata(),
            [
                0.0,
                first[i],
                np.nan,
                np.nan,
                last[i],
            ],
            atol=1e-12,
            rtol=0,
            equal_nan=True,
        )

    assert (
        lines[SIGNALS.index("basis")].get_label()
        == "Basis (reversed)"
    )

    pd.testing.assert_frame_equal(monthly, original)