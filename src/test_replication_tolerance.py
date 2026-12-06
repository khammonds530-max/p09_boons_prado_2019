"""Replicated numbers against the paper, under the tolerance in replication_tolerance.py.

One test per comparison: post-1986 estimates must lie within two of the paper's
standard errors and have the paper's statistical significance (both significant
with the same sign, or both not); full-sample-only estimates (Tables 4 and 5)
must have the paper's sign where it is significant (the rule is described in
the module docstring). Cells outside it are listed in KNOWN_DIFFERENCES with the
reason, marked as expected failures (strict, so a cell that starts passing is
reported), never loosened.

The unit tests of the rule run in CI; the comparisons need the outputs of
``doit table1 table2 table4 table5 table9`` and skip when they are missing.
"""

import numpy as np
import pandas as pd
import pytest

import replication_tolerance as rt

# Every known difference concerns basis as a predictor of spreading returns (and
# the momentum coefficient beside it). Basis-momentum itself is within tolerance.
BASIS_GAP = ("known difference: basis predicts spreading returns more strongly in "
             "Datastream than in the paper's CRB data (significant here, not in the paper); "
             "it comes from five seasonal markets (doit basis_diagnostic), and Szymanowska "
             "et al. (2014) find the same; basis-momentum itself matches")
KNOWN_DIFFERENCES = {
    ("1", "Spreading: Basis High4-Low4"): BASIS_GAP,
    ("2", "spreading, (7), basis"): BASIS_GAP,
    ("2", "nearby, (7), basis"): "known difference: basis is not subsumed by basis-momentum "
                                 "in our sample: 12.2 (t 2.8) vs the paper's 3.6 (t 1.0), "
                                 "same sign",
    ("2", "spreading, (7), momentum"): "known difference: within the 2-SE band but not "
                                       "significant here (t -0.6), unlike the paper's "
                                       "(t -2.45)",
}


# ---------------------------------------------------------------------------
# The rule itself (runs in CI)
# ---------------------------------------------------------------------------


def rows(**columns):
    """A one-row comparison frame."""
    base = {"paper_value": 10.0, "paper_t": 5.0, "ours": 10.0, "our_t": 5.0, "check": "2 SE"}
    return pd.DataFrame([{**base, **columns}])


def test_estimate_within_two_paper_standard_errors_passes():
    # SE = 10 / 5 = 2, so the band is 10 +/- 4.
    assert rt.judge(rows(ours=13.9, our_t=4.0)).passes.item()
    assert not rt.judge(rows(ours=14.1, our_t=4.0)).passes.item()


def test_significant_paper_estimate_needs_significance_and_sign():
    assert not rt.judge(rows(ours=8.0, our_t=1.5)).passes.item()  # in band, not significant
    assert rt.judge(rows(paper_value=1.0, paper_t=1.0, ours=-0.5, our_t=-0.3)).passes.item()


def test_insignificant_paper_estimate_must_stay_insignificant():
    """Same significance both ways: a paper t of 1.0 must not become significant."""
    paper = {"paper_value": 1.0, "paper_t": 1.0}  # SE 1, band 1 +/- 2
    assert rt.judge(rows(ours=1.5, our_t=1.2, **paper)).passes.item()
    judged = rt.judge(rows(ours=2.5, our_t=2.5, **paper))
    assert judged.within_band.item() and not judged.same_significance.item()
    assert not judged.passes.item()


def test_full_sample_values_compare_signs_only():
    sign = {"check": "sign"}
    assert rt.judge(rows(ours=1.0, our_t=0.5, **sign)).passes.item()  # far below, same sign
    assert not rt.judge(rows(ours=-1.0, our_t=-0.5, **sign)).passes.item()
    assert rt.judge(rows(paper_t=1.0, ours=-3.0, our_t=-2.0, **sign)).passes.item()  # not signif.
    # Significance is reported for full-sample values but not required.
    assert not rt.judge(rows(ours=1.0, our_t=0.5, **sign)).same_significance.item()
    assert np.isnan(rt.judge(rows(**sign)).tolerance.item())


# ---------------------------------------------------------------------------
# The comparisons (need the replication outputs)
# ---------------------------------------------------------------------------


def comparisons():
    """Every comparison, or nothing if the replication outputs are missing."""
    needed = [rt.OUTPUT_DIR / "table1" / "table1_statistics.csv",
              *[rt.OUTPUT_DIR / name / "paper_comparison.csv"
                for name in ["table2", "table4", "table5", "table9"]]]
    if not all(path.exists() for path in needed):
        return []
    return list(rt.build_comparison().itertuples(index=False))


CASES = comparisons()


def case_id(row):
    return f"T{row.table}:{row.item}"


@pytest.mark.skipif(not CASES, reason="Run `doit table1 table2 table4 table5 table9` first")
def test_table1_has_all_twelve_post1986_targets():
    table1 = [row for row in CASES if row.table == "1"]
    assert len(table1) == 12
    assert all(np.isfinite(row.ours) for row in table1)


@pytest.mark.parametrize(
    "row",
    [pytest.param(row, id=case_id(row),
                  marks=pytest.mark.xfail(reason=KNOWN_DIFFERENCES[(row.table, row.item)],
                                          strict=True))
     if (row.table, row.item) in KNOWN_DIFFERENCES else pytest.param(row, id=case_id(row))
     for row in CASES] or [pytest.param(None, marks=pytest.mark.skip(
         reason="Run `doit table1 table2 table4 table5 table9` first"))],
)
def test_replicated_value_matches_the_paper(row):
    """Tolerance (set 2026-12-06): see replication_tolerance.py."""
    if row.check == "2 SE":
        assert abs(row.ours - row.paper_value) <= row.tolerance, (
            f"{row.ours:.2f} vs paper {row.paper_value:.2f} (band +/- {row.tolerance:.2f})")
    assert row.passes, (f"significance or sign differs: ours t = {row.our_t:.2f}, "
                        f"paper t = {row.paper_t:.2f}")


def test_basis_diagnostic_keeps_the_reported_sample_first():
    """The diagnostic's first row is the reported (all-21) Table 1 basis result."""
    path = rt.REPLICATION_DIR / "basis_spreading_diagnostic.csv"
    table1 = rt.OUTPUT_DIR / "table1" / "table1_statistics.csv"
    if not (path.exists() and table1.exists()):
        pytest.skip("Run `doit basis_diagnostic table1` first")
    diag = pd.read_csv(path)
    assert diag.removed.fillna("").iloc[0] == ""
    stats = pd.read_csv(table1)
    row = stats.loc[stats.period.eq("paper_comparison") & stats.signal.eq("basis")
                    & stats.portfolio.eq("High4-Low4") & stats.metric.eq("spreading")].iloc[0]
    assert diag.spreading.iloc[0] == pytest.approx(row.avg_ret, abs=1e-9)


def test_exhibits_that_build_the_same_portfolio_agree():
    """Table 9's factors equal Table 5's High4-Low4 futures returns in every month."""
    needed = [rt.OUTPUT_DIR / "table9" / "factors_monthly.csv",
              rt.OUTPUT_DIR / "table5" / "table5_monthly.csv"]
    if not all(path.exists() for path in needed):
        pytest.skip("Run `doit table5 table9` first")
    checks = rt.cross_checks()
    assert (checks.matched_obs > 300).all()
    assert (checks.max_abs_difference < 1e-12).all()
    assert (checks.availability_mismatches == 0).all()
