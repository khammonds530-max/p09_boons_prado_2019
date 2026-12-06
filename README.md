Basis-Momentum: replication, update and extension
=================================================

A reproducible replication of Boons and Porras Prado (2019), *Basis-Momentum*
(Journal of Finance 74(1)). Basis-momentum is the past-year return on the
first-nearby commodity future minus that on the second-nearby; the paper shows it
predicts commodity returns better than basis or momentum.

This repository rebuilds the paper's Tables 1, 2, 4, 5 and 9 and Figure 1 from WRDS Datastream, updates the underlying dataset with Databento, and validates the data against a second source. The project extension, the **Basis-Momentum Monitor**, combines two complementary tools: a Strategy Monitor for portfolio-level analysis and a Live Market Monitor for ongoing soft commodity market analysis.

One command, `doit`, runs the replication pipeline from the data pull to the LaTeX report. The interactive Streamlit dashboard integrates both monitors alongside the historical data exploration tools.

## Quick start

**You need:** Python 3.12, a LaTeX distribution with `latexmk` and `xelatex`
(e.g. [TeX Live](https://tug.org/texlive/) or [MacTeX](https://tug.org/mactex/)), a
WRDS account, and a Databento API key (course subscription).

```bash
# 1. Environment (either one)
conda env create -f environment.yml && conda activate p09_boons_prado_2019
# or: python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 2. Credentials
cp .env.example .env        # set WRDS_USERNAME and DATABENTO_API_KEY
                            # (the WRDS password goes in ~/.pgpass, created by wrds.Connection())

# 3. Build everything: pull, clean, validate, replicate, update, extension, report
doit

# 4. Optional
python -m pytest -q src/          # all tests
streamlit run dashboard/app.py    # the Basis-Momentum Monitor dashboard
```

Run `doit` inside the environment: the tasks call `python`, so a different
interpreter on your `PATH` will fail. The first run downloads the data; later runs
reuse the local caches, need no connection, and rebuild only what changed.

**Results:** the report is `reports/basis_momentum_report.pdf`; tables, figures and
generated findings (`results.md`) are in `_output/`, one folder per exhibit.

## What `doit` builds

| Stage | `doit` task | Code (`src/`) | Output |
|---|---|---|---|
| Pull WRDS Datastream | `futures_pull` | `pull_datastream_futures.py` | `_data/futures/raw/` |
| Pull Databento (CME) | `futures_databento_pull` | `pull_databento_futures.py` | `_data/futures/databento/` |
| Clean each source | `futures_clean`, `futures_databento_clean` | `clean_datastream_futures.py`, `clean_databento_futures.py` | one tidy file per commodity |
| Combine sources | `futures_combine` | `combine_futures_sources.py` | `_data/futures/clean/` |
| Validate the data | `futures_validation` | `validate_databento.py` | `_output/validation/` |
| Shared dataset | `futures_dataset` | `build_futures_dataset.py` (panel, returns, signals) | `_data/futures/*.parquet` |
| Data overview | `futures_overview` | `build_commodity_overview.py`, `plot_futures_coverage.py` | `_output/` |
| **Table 1** | `table1` | `table1.py`, `run_table1.py` | `_output/table1/` |
| **Figure 1** | `figure1` | `run_figure1.py` | `_output/figure1/` |
| **Table 2** | `table2` | `table2.py`, `run_table2.py` | `_output/table2/` |
| **Table 4** | `table4` | `table4.py`, `run_table4.py` | `_output/table4/` |
| **Table 5** | `table5` | `table5.py`, `run_table5.py` | `_output/table5/` |
| **Table 9** | `table9` | `table9.py`, `run_table9.py` | `_output/table9/` |
| Comparison with the paper | `replication_tolerance`, `basis_diagnostic` | `replication_tolerance.py`, `basis_spreading_diagnostic.py` | `_output/replication/` |
| Update | `update` | `run_update.py` | `_output/update/` |
| Extension | `extension` | `extension_analysis.py`, `run_extension.py` | `_output/extension/` |
| Live Market Monitor (optional) | `update_monitor` | `update_monitor.py` | `_data/monitor/` |
| Report | `report_tables`, `compile_latex_docs` | `report_tables.py`, `reports/*.tex` | `reports/basis_momentum_report.pdf` |

Every exhibit reads the same shared dataset, so basis, momentum and basis-momentum
are computed once (`build_futures_signals.py`). The High4/Mid/Low4 portfolio rules
(`portfolio_sorts.py`) and the output helpers (`exhibit_tools.py`) are shared too.
Settings live in two files: `analysis_config.py` (samples, portfolio and inference
choices, output folders) and `data_config.py` (data paths and the series map).

## Data

| Source | Commodities | Period used | Access |
|---|---|---|---|
| **WRDS Datastream** (`tr_ds_fut`) | all 21 | 1973 to its last complete month (the CME contracts end in March 2026 in the current WRDS snapshot; the ICE softs run to the present) | `WRDS_USERNAME` in `.env`, password in `~/.pgpass` |
| **Databento** (`GLBX.MDP3`, CME Globex) | the 17 CME Group commodities | from June 2010: after Datastream ends, and to validate Datastream where both exist | `DATABENTO_API_KEY` in `.env` |

The replication sample (1986–2014) is pure Datastream; Databento brings the CME
commodities up to date for the update and the monitor. The 21 commodities and the
Datastream series behind each one, including the rough rice, gasoline and lumber
splices, are in `data_manual/datastream_series.csv`. Licensed data and credentials
are never committed: everything pulled goes to the git-ignored `_data/`.

The data window is fixed in `src/settings.py` (`START_DATE`, `PAPER_END_DATE`,
`END_DATE`), never read from `.env`, so everyone who builds a commit gets the same
numbers.

**Validation.** The 17 CME commodities are reconciled against Databento, an
independent source, over 2010–2026 (settlements and first-nearby returns, with
tolerances fixed in advance): all 17 pass, and the few exceptions are listed in
`_output/validation/databento_exceptions.csv`. The four ICE softs (cotton, coffee,
cocoa, orange juice) are not on Databento's CME feed; they rely on the checks that
run for all 21 commodities (no missing months, no price-unit breaks, rank order
equal to delivery order, enough contracts each month).
Details: [data methods](docs_src/site/data_pull_methodology.md).

## Replication

The sample is holding months 1986-01 to 2014-02, the paper's post-1986 column, with
the paper's 21 commodities. A contract enters the panel only if both its delivery
month and its last trading day are after month t+2 (paper, Section 2.1). Missing
returns are never imputed, and a portfolio-month is missing if any member's return
is missing.

| Exhibit | What it shows | Paper | Ours |
|---|---|---|---|
| Table 1 | BM High4–Low4, nearby / spreading (% a year, 1986–2014) | 16.77 / 5.17 | 17.65 / 5.46 |
| Table 2 | λ_BM in model (7), nearby / spreading | 8.22 / 2.75 | 8.74 / 3.02 |
| Table 4 | farther-maturity BM sorts (bm23, bm34) still predict returns | yes | yes, same sign in all 12 cells |
| Table 5 | BM High4–Low4 futures return ≈ spot + roll (% a year) | 18.38 ≈ −2.83 + 21.53 | 18.05 ≈ −2.91 + 21.05 |
| Table 9 | BM nearby alpha vs Szymanowska et al. / Bakshi–Gao–Rossi (% a year) | 14.10 / 12.46 | 14.72 / 13.83 |

Table 5's paper values are for 1960–2014 (the paper reports no post-1986 column),
and the small spot × roll cross term is left out of the sum. Figure 1 plots the cumulative
returns of the Table 1 portfolios.

**Tolerance tests** (`src/test_replication_tolerance.py`):

- *Post-1986 values* (Tables 1, 2 and 9): within two of the paper's standard errors
  **and** with the paper's statistical significance (|t| ≥ 1.96 in both with the
  same sign, or below it in both). **18 of 22 pass**, including every
  basis-momentum estimate and all Table 9 alphas.
- *Full-sample-only values* (Tables 4 and 5, 1960–2014): the paper's sign wherever
  it is significant (our sample is 26 years shorter). **24 of 24 pass.**

The four known differences all concern **basis as a predictor of spreading returns**:
Table 1's basis spreading return and the Table 2 basis coefficients are significant
here but not in the paper, and Table 2's spreading momentum is in the band but not
significant here. They are marked as expected failures with their reasons, not
loosened. The effect comes from five markets with seasonal curves
(`doit basis_diagnostic`, a diagnostic only: every reported result uses all 21
commodities), and Szymanowska et al. (2014), whose data the paper says it largely
shares, also find that basis predicts spreading returns. The rule is the
conventional 95% band, applied to every statistic alike.

Other differences, all documented in the methods pages: gasoline is spliced from HU
to RBOB from the January 2007 contract (as the paper splices HU/RB); copper starts
in July 1988, the earliest on WRDS; and the paper's Table 2 R² values match our
adjusted R².

Methods, outputs and tests: [Table 1 and Figure 1](docs_src/site/table1_figure1_methodology.md) ·
[Tables 2 and 9](docs_src/site/table2_table9_methodology.md) ·
[Tables 4 and 5](docs_src/site/table4_table5_methodology.md).

## Update: did the result hold up?

`doit update` reruns the Table 1 sorts through `END_DATE` and compares the paper's
sample, the years after it, and the years since publication (February 2019):
`_output/update/update_table.csv`, an extended Figure 1 (`update_cumulative.png`)
and a generated conclusion (`results.md`).

**It weakened after publication.** Through November 2026, the basis-momentum
High4–Low4 portfolio earned about 11% a year in nearby returns and about 1% in
spreading returns since March 2019, both positive but not statistically significant
over 93 months, against about 18% and 5% (t above 4) in the paper's sample. Over the
full 1986–2026 sample both remain strongly significant. The exact numbers are
regenerated with each refresh.

## Extension: Basis-Momentum Monitor

The **Basis-Momentum Monitor** turns the replication into an interactive tool
for commodity investors and researchers. The extension consists of two
complementary components:

| Component | Coverage | Frequency | Purpose |
|---|---|---|---|
| Strategy Monitor | All 21 commodities | Monthly | Portfolio positions, strategy performance, trading costs and robustness |
| Live Market Monitor | Cotton, Coffee, Cocoa and Orange Juice | Daily and monthly | Incremental market data acquisition, current signals and weekly futures curve comparisons |

Both monitors are integrated into the same Streamlit dashboard and reuse the
replication's underlying methodology. They maintain separate update tasks and
data directories so that live market updates do not modify the historical
replication datasets.

### Strategy Monitor

The Strategy Monitor answers three questions the paper leaves open: *what does
basis-momentum hold now and is it still working, can you earn it after trading
costs, and does it depend on a few markets?*

```bash
doit                                 # builds the replication and the monitor
python src/refresh_monitor.py        # one command: move to the newest month and rebuild
streamlit run dashboard/app.py       # Launch the combined dashboard
```

#### Why it is needed

| | |
|---|---|
| **What the paper claims** | Sorting commodities on basis-momentum earns large returns, beyond basis and momentum (1960–2014). |
| **What it does not do** | It reports **gross** returns only, stops in 2014, and never shows whether the result rests on particular commodities. Its strategy rolls futures every few months, but the cost of rolling never enters. |
| **What we built** | A monitor on the exact Table 1 sorts: current positions and out-of-sample tracking, returns after trading costs with rolls counted as trades, robustness to dropping markets, and two case studies. |
| **Who would use it** | A commodity portfolio manager or researcher deciding whether to trade or build on basis-momentum: what to hold this month, whether it still pays after costs, and how fragile it is. |
| **How we know it worked** | 20 tests (`src/test_extension.py`), run in CI: turnover and roll counting, net returns, exclusions, the drawdown and refresh logic on hand-built inputs, and checks on the real data that the monitor's returns equal Table 1's High4−Low4 exactly. |

#### What it adds

| Question | Output (`_output/extension/`) | Dashboard tab |
|---|---|---|
| What does the signal hold now? | `monitor_current_positions.csv` | Strategy Monitor |
| Is it still working? | `monitor_tracking.csv` (paper sample, since 2014, since publication, last 36 and 12 months); `monitor_cumulative.png` with a 60-month rolling t statistic | Strategy Monitor |
| Can you trade it? | `costs_net_returns.csv` / `.png`: turnover on contracts (a roll is a trade), net returns at 0–50 bps per unit traded, break-even cost | Trading Costs (cost slider) |
| Is it fragile? | `robustness_exclusions.csv` / `.png`: without each commodity, each sector, or the five thinnest markets | Robustness (drop any commodities, pick any window) |
| When did it fail, and why? | `case_study_drawdown.csv`, `case_study_contributions.csv`, `case_study_drawdown.png` | Strategy Monitor (case study) |

#### What we found

Exact values are written to `_output/extension/results.md`; the statements below are
rounded so they stay true as the data are refreshed.

- **It is robust across markets.** Dropping any single commodity or sector leaves the
  paper-sample nearby return well above 13% a year, with t statistics above 3.5.
- **It is weaker since publication.** Since 2019 the nearby High4−Low4 return is still
  positive but no longer statistically significant.
- **Rolls dominate trading.** About 70% of the strategy's turnover comes from rolling
  contracts, not from changes in what it holds.

**Case study 1: the spreading premium mostly disappears after costs.** The spreading
strategy earns about 5% a year gross in 1986–2014, but it trades two contracts per
commodity, so its break-even cost is **under 10 bps** per unit traded; at 10 bps it
loses money. The nearby strategy survives costs much better (break-even around
45–55 bps). The spreading premium is better read as a measure of the term structure
than as a tradable return.

**Case study 2: the worst drawdown.** Nearby basis-momentum lost **about two-thirds**
of its value from mid-2016 to the 2020–21 trough, its worst fall since 1986, and did
not regain its peak until 2025. The short leg did most of the damage; the largest
single loss was being **short lumber** during the 2020 lumber boom, mostly between
July and November 2020. The monitor's rolling t statistic fell below zero in this
period, the warning a user of the signal would have seen.

#### Refreshing

`python src/refresh_monitor.py` asks WRDS (ICE softs) and Databento (CME commodities)
how far each source goes, moves `END_DATE` in `src/settings.py` to the newest month
complete for **all** commodities, runs `doit` and prints the new findings; commit the
one-line change it makes. It changes nothing if there is no new complete month.
`--check` only reports, and `--month YYYY-MM` sets the month by hand. A refresh
downloads only the new month-end.

#### Limitations

Turnover ignores weight drift within the month and charges each leg of a spreading
position separately (exchange calendar-spread orders are usually cheaper, so the
spreading break-even is conservative). There is no market-impact model. Liquidity is
ranked by total open interest in contracts, which differ in size across commodities.
Sectors follow the paper's names, with cotton and lumber assigned to industrial
materials by us.

Method, outputs and tests: [Basis-Momentum Monitor methods](docs_src/site/extension_methodology.md).

### Live Market Monitor

The dashboard includes a Live Market Monitor tab for four commodities with
recent settlement data available through WRDS Datastream:

- Cotton (CT)
- Coffee (KC)
- Cocoa (CC)
- Orange Juice (OJ)

The monitor extends the historical replication with updated market
observations while keeping the original replication sample and
methodology unchanged.

#### Launch the Dashboard

From the repository root, activate the project environment and run:

```bash
streamlit run dashboard/app.py
```

First-time users must configure their WRDS credentials and complete
the historical data pipeline (`doit`) before launching the dashboard.

Select the **Live Market Monitor** tab to access:

- Latest monthly basis, momentum, and basis-momentum rankings.
- Latest available futures settlement curves.
- Weekly futures curve comparisons.
- Absolute and percentage settlement price changes for identical contracts.
- Recent monthly characteristic trends.
- Data coverage and freshness information.

#### Automatic Data Updates

The monitor automatically checks for scheduled updates every hour
while the dashboard session is active.

- Scheduled acquisition: 6:00 PM Central Time, Monday through Friday.
- Initial acquisition: automatically triggered when cached data is missing.
- Manual acquisition: select **Refresh market data** at any time.
- Weekend acquisition: skipped unless manually requested or the initial
  cache is missing.

The acquisition schedule determines when WRDS is queried, not when
new settlement observations become available. Data availability
depends on the WRDS publication schedule.

Users can also update the monitor without launching the dashboard:

```bash
doit update_monitor
```

#### Closing and Restarting the Dashboard

To stop the dashboard, press `Ctrl+C` in the terminal where Streamlit
is running. The terminal may display `^C` when the process stops.

All downloaded and processed data are preserved locally. Closing the
dashboard does not delete the cache or affect other users running
their own instances.

Automatic acquisition pauses while the dashboard is closed. When
the dashboard is reopened, it checks whether a scheduled update
was missed and performs an incremental update when due.

To restart the dashboard, run:

```bash
streamlit run dashboard/app.py
```

Each user runs an independent local instance using their own WRDS
credentials. The monitor does not depend on another user's computer
remaining online.

#### Incremental Data Acquisition

The monitor maintains two separate rolling caches:

- Monthly observations: 24-month lookback plus the current month.
- Daily settlements: 90-calendar-day rolling window.

The initial acquisition downloads the required history. Subsequent
updates retrieve observations beginning seven calendar days before
the latest cached observation, allowing recent revisions to be
incorporated without downloading the entire historical dataset.

Monthly observations are deduplicated by contract and month.
Daily observations are deduplicated by contract and observation date.
Recent incoming observations replace matching cached observations.

Monitor data are stored separately from the historical replication
under `_data/monitor/` using the default configuration. All licensed
WRDS data remain local and are excluded from Git.

Processed monitor datasets are published as consistent snapshots.
All six Parquet files and their corresponding metadata are written
to a new snapshot directory before `current.json` is atomically
replaced. If an update fails, the dashboard continues displaying
the previous successful snapshot. Previous snapshots are retained
locally to support concurrent dashboard readers.

#### Weekly Futures Curve Comparison

The weekly comparison uses the latest available settlement date
from each of two consecutive calendar weeks.

Both the latest futures curves and daily curves exclude settlement
observations recorded after a contract's last trading date.

Both observation dates are displayed explicitly. Absolute and
percentage price changes are calculated only for identical futures
contracts, avoiding differences caused by contract rolls.

If the preceding calendar week is unavailable, the monitor does
not substitute an older week.

#### Validation and Testing

The monitor reuses the historical replication's cleaning and
characteristic calculation functions.

Validation performed during development includes:

- Exact agreement across 96 comparable characteristic values
  between the monitor and historical replication.
- Monthly acquisition reduced from 1,362 to 98 retrieved rows
  during an incremental update (92.8% reduction).
- Daily acquisition reduced from 2,953 to 245 retrieved rows
  during an incremental update (91.7% reduction).
- Successful weekly comparison of 49 identical futures contracts
  across the November 27 and December 1, 2026 settlement dates.
- 36 monitor-specific unit tests covering scheduling, caching,
  completed-month selection, weekly contract comparisons,
  expired-contract filtering, and consistent snapshot publication,
  including preservation of previous data after a failed refresh.
  These tests are included in the extension GitHub Actions workflow.

Run the monitor tests with:

```bash
python -m pytest -q src/test_monitor.py
```

Run the complete project test suite with:

```bash
python -m pytest -q src/
```


#### Limitations

- The monitor uses daily settlement observations, not real-time
  intraday prices.
- Coverage is limited to the four commodities with recent
  observations available through the selected WRDS series.
- Monthly characteristics exclude incomplete observation months.
- The four-commodity universe is insufficient to construct the
  paper's High4-Low4 portfolios.
- Historical revisions outside the incremental overlap window
  are not automatically incorporated.
- Automatic acquisition requires an active dashboard session
  and authorized WRDS access.

## Tests

```bash
python -m pytest -q src/
```

Each exhibit has its own test file (`src/test_table1.py` ... `src/test_table9.py`);
the shared code, data, validation, update, extension and report have theirs. Tests that need the licensed data skip without it, and GitHub Actions runs the rest on every push and pull request (`.github/workflows/`). `src/test_report.py` checks that every number and figure in the report is generated by the pipeline.

Following the integration of both monitors and subsequent review
fixes on December 6, 2026, the full test suite returned 215 passed
and 4 expected failures, including all 36 live market monitor tests.
The full PyDoit pipeline and incremental WRDS monitor refresh also
completed successfully. The expected failures concern existing
replication discrepancies rather than the monitor integration.

## Repository layout

```
dodo.py                    the pipeline (doit tasks)
src/                       pull_*, clean_* and build_futures_* (data); tableN.py and run_*.py
                           (exhibits); replication, update and extension scripts; settings and
                           configs; test_*.py
dashboard/app.py           the combined Streamlit dashboard
dashboard/live_monitor.py  live soft commodity market monitoring
reports/                   the LaTeX report and its sections
data_manual/               the one committed input: the Datastream series map, which also
                           defines the 21 commodities
docs_src/site/             methods pages (the ChartBook site)
chartbook.toml             ChartBook registration of dataframes and notebooks
_data/, _output/           pulled data and generated outputs (git-ignored, rebuilt by doit)
```

`_data/` and `_output/` can be deleted at any time; `doit` recreates them. Their
locations can be moved with `DATA_DIR` and `OUTPUT_DIR` in `.env`.

Project overview and the map from each exhibit to its code:
[project overview](docs_src/site/project_overview.md). Code is linted with
[Ruff](https://docs.astral.sh/ruff/) (`ruff check src dashboard`).
