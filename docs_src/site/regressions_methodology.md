# Tables 2 and 9 — Pooled regressions and factor spanning tests

Owner: Manan Dedhia. Course **Table 2** is the pooled-regression table
(JF Table II; Table 3 in the 2017 manuscript). Course **Table 9** is
*Basis-momentum factors versus benchmark commodity factors* in the
[2017 author manuscript](https://conference.nber.org/confer/2016/CEMf16/Boons_Prado.pdf),
which is Table III in the published JF version. The manuscript's Table 9 reports
post-1986 alphas, which are the comparable targets for our 1986+ sample.

## Run from a clean clone

```bash
python -m pip install -r requirements.txt
doit regressions        # runs futures_pull, futures_clean and part4 first if needed
python -m pytest -q src/test_table2_table9.py
```

WRDS access is required only for the first data pull (see
[data methods](data_pull_methodology.md)).

## How it builds on the existing pipeline

| Step | Code reused | Added here |
|---|---|---|
| WRDS records | the shared clean Datastream futures (`_data/futures/clean`) | nothing; no second download |
| Month-end panel and same-contract returns | Kayla's `build_futures_panel`, `build_monthly_returns` | nonpositive-price guard (same as Part 4) |
| Basis, momentum, basis-momentum | Kayla's `calculate_basis`, `calculate_momentum`, `calculate_basis_momentum` | `M^T2`, `B^T2`, `Curv`, `dSlope` |
| High4/Mid/Low4 portfolios | Doris's `sort_members`, `portfolio_mean` | the seven benchmark factors |
| Sample window | `part4_config.SAMPLE_START/END` (1986-01 to 2014-02 holding months) | nothing |

`build_regression_data.py` adds three things on top of Kayla's signals:

- **Second-nearby momentum:** `M^T2 = M - BM`. This is exact because Kayla's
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
| Table 2 (7) λ_BM, nearby | 8.22 (4.09) | 8.50 (4.06) |
| Table 2 (7) λ_BM, spreading | 2.75 (5.10) | 3.00 (5.38) |
| Table 9 BM nearby α, Szymanowska | 14.10 (3.72) | 14.84 (3.77) |
| Table 9 BM nearby α, BGR | 12.46 (3.65) | 13.93 (4.07) |
| Table 9 BM spreading α, Szymanowska | 4.50 (5.43) | 5.73 (6.47) |
| Table 9 BM spreading α, BGR | 4.61 (5.19) | 4.99 (5.72) |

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
   12.31 (t 2.78), against the paper's post-1986 3.64 (t 0.96). The gap is about
   1.5 combined standard errors, with the same sign. A likely cause, not tested
   here, is a difference between CRB and Datastream curve prices. The energy roll
   rule is not the cause: the coefficient is 12.52 (t 2.85) under the old rule.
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

## Validation against Part 4 (`cross_checks.csv`)

Kayla's signals equal Doris's independently coded signals to machine
precision on every jointly available observation. Basis-momentum availability
differs in one commodity-month:

- **Rough Rice 1987-11.** A second-nearby row is missing in 1986-11.
  `calculate_basis_momentum` shifts realized returns by row, not by calendar
  month, so it bridges the gap and uses one stale return. Part 4 correctly
  leaves this value missing.

(Before the HU/RBOB splice, gasoline 2006-10 also differed, because the HU
series ended there; the splice removed that case.)

The only factor-month affected is holding month 1987-12. Every other month
equals Doris's Table 5 High4 − Low4 series exactly. **To discuss with Kayla:**
reindexing to a full calendar inside `calculate_basis_momentum`, as Part 4
does, would remove this case.

## Roll rule and robustness

The paper rolls out of a contract "if the nth-nearby contract is expiring in
month t + 2" (Section 2.1), so a contract must expire after t+2.
`build_futures_panel` requires both the last trading day and the delivery month
to be after t+2. Crude oil, heating oil and gasoline expire the month before
delivery; an earlier version filtered on delivery month only, which held their
first nearby one contract too close to expiry in almost every month. The
delivery-month condition is kept because Datastream gives a few contracts a last
trading day after delivery (Gold Dec-2008, Silver Apr-2004). Part 4's roll check
accepts a roll on either the delivery or the expiry month.

Under the old delivery-month rule the conclusions are the same:

| Statistic | Paper post-1986 | Paper rule (reported) | Delivery-month rule |
|---|---|---|---|
| Table 2 (7) λ_BM, nearby | 8.22 (4.09) | 8.50 (4.06) | 8.38 (4.11) |
| Table 2 (7) λ_BM, spreading | 2.75 (5.10) | 3.00 (5.38) | 2.79 (5.30) |
| Table 9 BM nearby α, Szymanowska | 14.10 (3.72) | 14.84 (3.77) | 14.33 (3.67) |
| Table 9 BM nearby α, BGR | 12.46 (3.65) | 13.93 (4.07) | 12.35 (3.73) |
| Table 9 BM spreading α, Szymanowska | 4.50 (5.43) | 5.73 (6.47) | 5.23 (5.65) |
| Table 9 BM spreading α, BGR | 4.61 (5.19) | 4.99 (5.72) | 4.34 (4.88) |

The delivery-month rule happens to sit closer to the paper's Table 9 alphas.
We report the paper's stated rule rather than the one that matches better.

## Outputs

All generated files are in `_output/regressions/` and ignored by Git:

- `table2`, `table2_panel_c`, `table9`, `table9_panel_a` and
  `table9_correlations`, each as CSV, LaTeX and HTML.
- `table2_statistics.csv` and `table9_spanning_statistics.csv`: unrounded
  coefficients, t statistics, N, dates and the effect of a one-SD move.
- `table9_joint_tests.csv` (GRS and HAC Wald) and
  `table2_restriction_test.csv`.
- `factors_monthly.csv` and `factor_memberships.csv`: the full monthly audit trail.
- `paper_comparison.csv`: diagnostic differences, not pass/fail;
  `paper_comparison_post1986.tex` shows the like-for-like rows.
- `cross_checks.csv`, `results.md`, `results_macros.tex` and `run_manifest.json`.

The report section `reports/table2_table9_section.tex` inputs the LaTeX tables
and cites every statistic through a macro in `results_macros.tex`, written by
`src/regression_latex.py`. A test fails if the section uses a macro the code
does not generate.

## Tests

`src/test_table2_table9.py` checks:

- the M^T2 identity, and that no signal uses the return it predicts;
- Equations 6–7, including gap handling;
- recovery of a known slope under two-way fixed effects, and the LSDV R²;
- clustered t statistics against statsmodels;
- factor construction, outcome-independent sorts, and invalidation when a
  selected member's return is missing;
- that GRS with one asset equals the classical t², and that the robust Wald
  test with one asset equals the HAC t²;
- recovery of a planted alpha.

One real-data test skips without the WRDS cache. CI runs this file in
`.github/workflows/regressions-tests.yml`.
