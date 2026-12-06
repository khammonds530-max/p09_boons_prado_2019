# Tables 2 and 9 — Pooled regressions and factor spanning tests

Course **Table 2** is the pooled-regression table
(JF Table II; Table 3 in the 2017 manuscript). Course **Table 9** is
*Basis-momentum factors versus benchmark commodity factors* in the
[2017 author manuscript](https://conference.nber.org/confer/2016/CEMf16/Boons_Prado.pdf),
which is Table III in the published JF version. The manuscript's Table 9 reports
post-1986 alphas, which are the comparable targets for our 1986+ sample.

## Run from a clean clone

```bash
python -m pip install -r requirements.txt
doit table2 table9        # runs the futures pull and cleaning first if needed
python -m pytest -q src/test_table2.py src/test_table9.py
```

WRDS access is required only for the first data pull (see
[data methods](data_pull_methodology.md)).

## How it builds on the existing pipeline

| Step | Code reused | Added here |
|---|---|---|
| WRDS records | the shared clean Datastream futures (`_data/futures/clean`) | nothing; no second download |
| Month-end panel and same-contract returns | the shared `build_futures_panel`, `build_monthly_returns` | nonpositive-price guard (same as Tables 4/5) |
| Basis, momentum, basis-momentum | the shared signals file (`build_futures_signals.py`), read by every exhibit | `M^T2`, `B^T2`, `Curv`, `dSlope` |
| High4/Mid/Low4 portfolios | the shared `sort_members`, `portfolio_mean` | the seven benchmark factors |
| Sample window | `analysis_config.SAMPLE_START/END` (1986-01 to 2014-02 holding months) | nothing |

`table2.py` adds three things on top of the shared signals:

- **Second-nearby momentum:** `M^T2 = M - BM`. This is exact because the shared
  momentum and basis-momentum use the same 12 consecutive realized months.
- **Second slope:** `B^T2 = F3/F2 - 1`.
- **Curvature and change in slope** (Equations 6–7):
  `Curv_t = sum_{s=t-11}^{t-1} (B^T2_s - B_s)` and `dSlope_t = B^T2_{t-12} - B_t`.
  Both are computed on a full monthly calendar, so missing months are never bridged.

## Table 2 method

Equation (5) is estimated by OLS with explicit month and commodity dummies.
Returns are in percent per month and characteristics are in decimals, which
puts the coefficients on the paper's scale. The reported R² is therefore the
LSDV R² that the paper reports. Standard errors are clustered by month, as in
the paper's footnote 10.

- **Panels A–B:** models (1)–(7) for nearby (R1) and spreading (R1 − R2) returns.
- **Panel C:** the first- vs second-nearby momentum split, and the curvature vs
  change-in-slope split, both with both fixed effects.
- **Restriction test:** a clustered Wald test of `lambda_M = -lambda_M^T2`,
  written to `table2_restriction_test.csv`.

## Table 9 method

The factors are monthly equal-weighted portfolios, labelled by holding month:

| Factor | Definition |
|---|---|
| `bm_nb`, `bm_spr` | basis-momentum High4 − Low4, nearby and spreading returns |
| `basis_nb` | basis High4 − Low4, nearby returns |
| `basis_spr_high4`, `basis_spr_low4` | spreading returns of the basis High4 and Low4 portfolios |
| `mom_nb` | momentum High4 − Low4, nearby returns |
| `avg_nb` | equal-weighted nearby return of every commodity with an observable return |

Sorts use a common universe in which all three signals are available, and
require at least eight commodities. A portfolio-month is missing if any
preselected member's return is missing; there is no reweighting after
outcomes are observed.

- **Panel A:** annualized mean and standard deviation (%), skewness, raw
  kurtosis, AR(1) and correlations.
- **Panel B:** regressions of `bm_nb` and `bm_spr` on the Szymanowska et al.
  (2014) model (`basis_nb`, `basis_spr_high4`, `basis_spr_low4`) and on the
  Bakshi, Gao and Rossi (2017) model (`basis_nb`, `avg_nb`, `mom_nb`).
  Alphas are annualized (×1200). t statistics are Newey-West with 1 lag.
- **Joint test that both alphas are zero:** the classic GRS F, plus a HAC
  Wald χ²(2). The JF caption states its GRS inference is robust to
  conditional heteroskedasticity, and the Wald test is our robust analogue.

## Results versus the paper (generated in `results.md`)

The headline comparable numbers (post-1986) line up closely:

| Statistic | Paper post-1986 | This replication |
|---|---|---|
| Table 2 (7) λ_BM, nearby | 8.22 (4.09) | 8.74 (4.16) |
| Table 2 (7) λ_BM, spreading | 2.75 (5.10) | 3.02 (5.39) |
| Table 9 BM nearby α, Szymanowska | 14.10 (3.72) | 14.72 (3.74) |
| Table 9 BM nearby α, BGR | 12.46 (3.65) | 13.83 (4.05) |
| Table 9 BM spreading α, Szymanowska | 4.50 (5.43) | 5.73 (6.46) |
| Table 9 BM spreading α, BGR | 4.61 (5.19) | 4.97 (5.70) |

This table is written by hand for the reader. The authoritative values come
from code, in `paper_comparison.csv` and `results.md`.

**What matches the paper.** The comparable column covers the same holding months
(January 1986 to February 2014) and the same 21 "small sample" commodities used in
the paper's Tables II and III. The definitions of basis, momentum, basis-momentum
and returns follow Equations (1) to (3). Where the windows coincide exactly,
per-commodity returns reproduce the paper's Table IA.I: Rough Rice volatility is
27.74% against 27.68%.

**Differences worth discussing:**

1. **Basis is not subsumed in our sample.** In model (7) the nearby coefficient is
   12.22 (t 2.76), against the paper's post-1986 3.64 (t 0.96), and the spreading
   coefficient 6.75 (t 3.40) against 1.86 (t 1.21). Basis-momentum itself
   matches (8.74 vs 8.22; 3.02 vs 2.75), and so does its subsumption of momentum.
   See *Basis and spreading returns* below.
2. **Panel C restriction.** `lambda_M = -lambda_M^T2` is not rejected for nearby
   returns. For spreading returns the coefficient sum is −0.34, close to the −0.36
   implied by the paper's own estimates. The test rejects because that small sum
   is estimated precisely, not because of a sign or magnitude reversal.
3. **Change in slope is weaker** than in the paper's full sample, and its
   spreading coefficient has the opposite sign. Curvature remains the dominant
   component of nearby predictability. The paper reports Panel C for 1960–2014
   only, and WRDS Datastream starts around 1977 (1973 for silver, cocoa and orange
   juice), so there is no like-for-like target.
4. **R² convention.** We report the unadjusted R², which includes the fixed
   effects. The paper's values match our adjusted R²: 0.17 against 0.17 for
   nearby and 0.06 against 0.06 for spreading in model (7) post-1986.
5. **Coverage.** Gasoline is spliced from HU to RBOB from the January 2007
   contract, as the paper splices "HU/RB" (see the data methods page). Copper
   starts in 1988-07, the earliest COMEX copper on WRDS.

The paper's full-sample (1960–2014) numbers cannot be replicated from WRDS, so
the post-1986 column is the target. No filters or tolerances were tuned to match
the paper.

## Basis and spreading returns

The paper finds that basis-momentum is "the only robust predictor of spreading
returns" and that basis adds nothing once basis-momentum is included. In our
data basis predicts spreading returns on its own (model (5): 5.48, t 2.94,
against the paper's full-sample 0.26, t 0.24) and alongside basis-momentum
(model (7): 6.75, t 3.40), and Table 1's basis High4–Low4 spreading return is
2.84% (t 3.11) against 0.27% (t 0.28). Basis-momentum's own coefficient barely
changes when basis is added (3.11 to 3.00), so in our data the two carry largely
separate information: basis-momentum is distinct, but basis is not redundant.

**Ruled out.** Our code (it reproduces the paper's basis *nearby* sort, −6.39 vs
−6.07, and every basis-momentum spreading number); the sample period (we compare
with the paper's own 1986–2014 column); the energy roll rule (2.88 to 2.84); and
Datastream data errors (from 2010 Datastream's settlements equal the exchange's,
per the Databento validation, for exactly the commodities that drive the gap).

**Where it comes from.** `doit basis_diagnostic` reruns the Table 1 sorts without
selected commodities (`_output/replication/basis_spreading_diagnostic.csv`). No
single market explains the gap, but together five markets with strongly seasonal
curves (lean hogs, lumber, oats, rough rice, wheat) do: without them the basis
spreading return is 1.14% (t 1.62), no longer significant. The effect is also
concentrated in 2000–2014. This is a diagnostic, not an alternative replication:
every reported result uses all 21 commodities, and the exclusion moves the basis
*nearby* return away from the paper (−8.89 vs −6.07), so no subset matches
everything.

**The literature disagrees on this point.** The paper's footnote 17 notes that
Szymanowska et al. (2014) find the basis predicts spreading returns, and
attributes it to their bi-monthly sampling; the paper also says its data are
substantially identical to Szymanowska et al.'s for 1986–2010. Szymanowska et
al. report basis-sorted term (spreading) premia of 1–3% a year; ours, sampled
monthly like the paper's, is 2.84%.

**A likely mechanism, not yet tested.** For seasonal commodities the first two
contracts straddle a harvest or production season, so the basis swings with the
season and then narrows predictably as the contracts approach delivery, which is
a spreading return. The regressions' commodity fixed effects remove each
commodity's average level but not its calendar-month pattern, so seasonal basis
variation can still predict returns. Adding commodity-by-calendar-month fixed
effects would test this. The paper's CRB data may also record a different set of
contract months for seasonal commodities than the exchange lists, which would
change the measured second-nearby contract; we cannot test that without the CRB
data.

## Validation against Table 5 (`replication/cross_checks.csv`)

Every exhibit reads the same signals file, so Tables 1, 2, 4, 5 and 9 sort on
identical signals. The Table 9 factors and the Table 5 High4 − Low4 returns are
built by separate code, and `cross_checks.csv` confirms they are identical in
every month.

**Signal fix.** An earlier version of `calculate_basis_momentum` and
`calculate_momentum` shifted realized returns by row rather than by calendar
month. Where a contract's row was missing, the 12-month window reached one month
further back instead of leaving the signal missing. In the reported sample this
affected one commodity-month (Rough Rice 1987-11, holding month 1987-12: its
second-nearby row is missing in 1986-11); four pre-1986 commodity-months were also
affected. The functions now compound on a full monthly calendar, as the Table
4/5 code always did. The fix moved model (7) λ_BM nearby from 8.50 (t 4.06) to
8.74 (t 4.16) and the Szymanowska nearby alpha from 14.84 (t 3.77) to 14.72
(t 3.74); every tolerance pass or fail is unchanged.

(Before the HU/RBOB splice, gasoline 2006-10 also differed, because the HU
series ended there; the splice removed that case.)

## Roll rule and robustness

The paper rolls out of a contract "if the nth-nearby contract is expiring in
month t + 2" (Section 2.1), so a contract must expire after t+2.
`build_futures_panel` requires both the last trading day and the delivery month
to be after t+2. Crude oil, heating oil and gasoline expire the month before
delivery; an earlier version filtered on delivery month only, which held their
first nearby one contract too close to expiry in almost every month. The
delivery-month condition is kept because Datastream gives a few contracts a last
trading day after delivery (Gold Dec-2008, Silver Apr-2004). the Table 4/5 roll check
accepts a roll on either the delivery or the expiry month.

Under the old delivery-month rule the conclusions are the same:

| Statistic | Paper post-1986 | Paper rule (reported) | Delivery-month rule |
|---|---|---|---|
| Table 2 (7) λ_BM, nearby | 8.22 (4.09) | 8.74 (4.16) | 8.38 (4.11) |
| Table 2 (7) λ_BM, spreading | 2.75 (5.10) | 3.02 (5.39) | 2.79 (5.30) |
| Table 9 BM nearby α, Szymanowska | 14.10 (3.72) | 14.72 (3.74) | 14.33 (3.67) |
| Table 9 BM nearby α, BGR | 12.46 (3.65) | 13.83 (4.05) | 12.35 (3.73) |
| Table 9 BM spreading α, Szymanowska | 4.50 (5.43) | 5.73 (6.46) | 5.23 (5.65) |
| Table 9 BM spreading α, BGR | 4.61 (5.19) | 4.97 (5.70) | 4.34 (4.88) |

The delivery-month column was computed before the signal fix described above (it
moves the reported column by one Rough Rice observation). The delivery-month rule happens to sit closer to the paper's Table 9 alphas.
We report the paper's stated rule rather than the one that matches better.

## Outputs

All generated files are ignored by Git. Table 2 writes to `_output/table2/`
(`run_table2.py`) and Table 9 to `_output/table9/` (`run_table9.py`):

- `table2` and `table2_panel_c`; `table9`, `table9_panel_a` and
  `table9_correlations`; each as CSV, LaTeX and HTML.
- `table2_statistics.csv` and `table9_spanning_statistics.csv`: unrounded
  coefficients, t statistics, N, dates and the effect of a one-SD move.
- `table9_joint_tests.csv` (GRS and HAC Wald) and
  `table2_restriction_test.csv`.
- `factors_monthly.csv` and `factor_memberships.csv`: the full monthly audit trail.
- `paper_comparison.csv` in each folder: diagnostic differences, not pass/fail.
  `report_tables.py` puts the like-for-like rows of both side by side
  (`_output/report/paper_comparison_post1986.tex`).
- `results.md`, `table2_macros.tex` / `table9_macros.tex` and `run_manifest.json`.
- `_output/replication/cross_checks.csv`: Table 9's factors against Table 5's
  High4 − Low4 returns.

The report section `reports/table2_table9_section.tex` inputs the LaTeX tables
and cites every statistic through a generated macro. A test
(`src/test_report.py`) fails if the section uses a macro the code does not
generate.

## Tests

`src/test_table2.py` and `src/test_table9.py` check:

- the M^T2 identity, and that no signal uses the return it predicts;
- Equations 6–7, including gap handling;
- recovery of a known slope under two-way fixed effects, and the LSDV R²;
- clustered t statistics against statsmodels;
- factor construction, outcome-independent sorts, and invalidation when a
  selected member's return is missing;
- that GRS with one asset equals the classical t², and that the robust Wald
  test with one asset equals the HAC t²;
- recovery of a planted alpha.

CI runs them in `.github/workflows/exhibit-tests.yml`. The real-data
check that Table 9's factors equal Table 5's High4 − Low4 returns
(`src/test_replication_tolerance.py`) skips without the WRDS cache.
