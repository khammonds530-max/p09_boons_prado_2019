p09_boons_prado_2019
====================

## About this project

Replication of Boons and Prado (2019) - Basis-Momentum.

## Data: WRDS Datastream and Databento futures

Two licensed sources, combined into one monthly contract panel:

| Source | Commodities | Period used | Access |
|---|---|---|---|
| **WRDS Datastream** (`tr_ds_fut`) | all 21 | from 1973 to its last complete month (CME contracts end in March 2026 in the current WRDS snapshot; the ICE softs run to the present) | `WRDS_USERNAME` in `.env`, password in `~/.pgpass` |
| **Databento** (`GLBX.MDP3`, CME Globex) | the 17 CME Group commodities | from June 2010; used after Datastream ends, and to validate Datastream where both exist | `DATABENTO_API_KEY` in `.env` (course subscription) |

The replication sample (1986–2014) is therefore pure Datastream, and Databento
brings the CME commodities up to date for the update and the monitor.

```bash
cp .env.example .env     # set WRDS_USERNAME and DATABENTO_API_KEY
doit                     # pulls (first run only), cleans, combines, validates, builds everything
python -m pytest -q src/
streamlit run dashboard/app.py
```

Later runs reuse the local caches and need no connection. Licensed data and
credentials are never committed: everything pulled goes to the git-ignored
`_data/futures/`.

**Pipeline.**

| Task | What it does |
|---|---|
| `futures_pull` | WRDS Datastream: last settlement of every contract in every month, 32 series (`src/pull_datastream_futures.py`) |
| `futures_clean` | Datastream cleaning rules and splices (`src/clean_datastream_futures.py`) → `_data/futures/clean_datastream/` |
| `futures_databento_pull` | Databento: final settlement of every outright CME contract at each month-end, priced with `get_cost` first; only new month-ends are downloaded (`src/pull_databento_futures.py`) |
| `futures_databento_clean` | Databento into the same contract-month schema (`src/clean_databento_futures.py`) → `_data/futures/databento/clean/` |
| `futures_combine` | Datastream through its last complete month, then Databento; contracts matched by delivery month (`src/combine_futures_sources.py`) → `_data/futures/clean/`, `sources.csv` |
| `futures_validation` | Datastream vs Databento on the overlap: settlements and first-nearby returns, with tolerances fixed in advance (`src/validate_databento.py`) → `_output/validation/` |
| `futures_dataset` | the four-nearby panel, same-contract returns and signals (`futures_monthly_*.parquet`), read by every exhibit and the dashboard |
| `futures_overview` | `_output/commodity_overview.csv` and `_output/futures_data_coverage.png` |

The window is committed in `src/settings.py` (`START_DATE`, `PAPER_END_DATE`,
`END_DATE`), never read from `.env`; `python src/refresh_monitor.py` moves
`END_DATE` to the newest month both sources cover. The 21 commodities and the
Datastream series behind each one, including the rough rice, gasoline and
lumber splices, are in `data_manual/datastream_series.csv`. See
[data methods](docs_src/site/data_pull_methodology.md).

## Live Soft Commodities Monitor

The dashboard includes a Live Monitor tab for four commodities with
recent settlement data available through WRDS Datastream:

- Cotton (CT)
- Coffee (KC)
- Cocoa (CC)
- Orange Juice (OJ)

The monitor extends the historical replication with updated market
observations while keeping the original replication sample and
methodology unchanged.

### Launch the Dashboard

From the repository root, activate the project environment and run:

```bash
streamlit run dashboard/app.py
```

First-time users must configure their WRDS credentials and complete
the historical data pipeline (`doit`) before launching the dashboard.

Select the **Live Monitor** tab to access:

- Latest monthly basis, momentum, and basis-momentum rankings.
- Latest available futures settlement curves.
- Weekly futures curve comparisons.
- Absolute and percentage settlement price changes for identical contracts.
- Recent monthly characteristic trends.
- Data coverage and freshness information.

### Automatic Data Updates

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

### Closing and Restarting the Dashboard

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

### Incremental Data Acquisition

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

### Weekly Futures Curve Comparison

The weekly comparison uses the latest available settlement date
from each of two consecutive calendar weeks.

Both observation dates are displayed explicitly. Absolute and
percentage price changes are calculated only for identical futures
contracts, avoiding differences caused by contract rolls.

If the preceding calendar week is unavailable, the monitor does
not substitute an older week.

### Validation and Testing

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
- 32 monitor-specific unit tests covering scheduling, caching,
  completed-month selection, and weekly contract comparisons.

Run the monitor tests with:

```bash
python -m pytest -q src/test_monitor.py
```

Run the complete project test suite with:

```bash
python -m pytest -q src/
```

At the completion of the monitor extension, all 109 project tests passed.

### Limitations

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

## Part 2 — Table 1 and Figure 1

Replicates the basis, momentum and basis-momentum portfolio sorts using
the shared monthly futures panel and returns. Commodities are sorted into
High4, Mid and Low4 portfolios, with nearby and spreading returns evaluated
using a common eligible commodity universe at portfolio formation.

From the repository root:

```bash
doit part2
python -m pytest -q src/test_part2_analysis.py
```

Results are saved to `_output/part2/`, including:

- `table1.csv`, `table1.tex` and `table1.html`: portfolio statistics.
- `table1_statistics.csv`: statistics across historical and extended periods.
- `figure1_all_historical.png`: historical cumulative log portfolio returns.
- `monthly_portfolio_returns.csv`: monthly portfolio returns.
- `table1_memberships.csv`: portfolio formation audit trail.
- `high4_low4.csv`: monthly long-short factor returns.

The historical evaluation covers January 1986 through February 2014.
Missing returns are not imputed. Figure 1 uses common observed months
across the three strategies within each panel.

Tests verify portfolio construction and consistency with the Table 5
nearby futures portfolios over jointly available observations.

## Doris: Part 4 — Tables 4 and 5

This branch adds the maturity tests (supplied IA.XI) and spot/roll decomposition
(supplied IA.XV), based on Kayla's shared WRDS panel/return functions.
Install `requirements.txt`, set up WRDS access as above, then run from the
repository root:

```bash
doit part4
python -m pytest -q src/test_part4.py
```

Results: `_output/part4/table4.html` and `table5.html` (also CSV/LaTeX/PNG),
with generated findings in `_output/part4/results.md` and monthly audit trails.
Inputs are the clean futures in ignored `_data/futures/`. No passwords or raw
WRDS data are committed. The historical evaluation is 1986-01 through 2014-02, not a
current-data update. Sample/source differences and overlap-convention
sensitivity are explicit; exact matching to paper numbers is not claimed.

See [Part 4 methods, setup and limitations](docs_src/site/part4_methodology.md)
and `src/04_part4_analysis.ipynb.py` for the analysis tour. The shared report
can include `reports/part4_section.tex` after building the outputs.
Local test and fresh-clone evidence is recorded in
[Part 4 verification](docs_src/site/part4_verification.md).

## Manan: Tables 2 and 9

This adds the pooled predictive regressions (course Table 2 = JF Table II) and the
basis-momentum factor spanning tests (course Table 9 = 2017 manuscript Table 9 = JF
Table III Panel B). It reuses the shared Datastream futures data, Kayla's panel/return/signal
functions, and Doris's High4/Low4 portfolio rules. From the repository root:

```bash
doit regressions
python -m pytest -q src/test_table2_table9.py
```

Results are written to `_output/regressions/`: `table2`, `table2_panel_c`, `table9` and
`table9_panel_a` (as CSV, report-ready LaTeX and HTML), plus `results.md`, `paper_comparison.csv` and
`cross_checks.csv`. On 1986-01 to 2014-02 holding months, the basis-momentum coefficients
and spanning alphas are close to the paper's post-1986 estimates. Differences are reported,
not tuned away. See [Tables 2 and 9 methods](docs_src/site/regressions_methodology.md).

The report section is [reports/table2_table9_section.tex](reports/table2_table9_section.tex).
Add it to the main report with `\input{table2_table9_section.tex}` (needs `booktabs`);
all of its numbers are generated macros, so rerunning `doit regressions` updates the text.

**Setup.** `doit regressions` depends on `futures_clean`, so a first run needs WRDS
access; later runs reuse the local cache. Run `doit` inside the project
environment: the task calls `python`, and a different interpreter on your `PATH` will fail.

**Headline results** (post-1986, the paper's comparable column):

| | Paper | Ours |
|---|---|---|
| λ_BM nearby, model (7) | 8.22 (t 4.09) | 8.50 (t 4.06) |
| λ_BM spreading, model (7) | 2.75 (t 5.10) | 3.00 (t 5.38) |
| BM nearby alpha vs Szymanowska et al. / Bakshi–Gao–Rossi | 14.10 / 12.46 | 14.84 / 13.93 |

Basis-momentum predicts nearby and spreading returns, momentum is subsumed, and neither
benchmark model spans the basis-momentum factors, as in the paper.

**Known differences** (details in the methodology page):

- *Sample and universe match the paper's post-1986 column:* holding months 1986-01 to
  2014-02 and the paper's 21 "small sample" commodities. Comparisons with the paper's
  1960–2014 numbers show lower t statistics and factor means because the sample is shorter.
- *Basis coefficient:* 12.31 (t 2.78) vs 3.64 (t 0.96) in model (7). It has the same sign
  and is about 1.5 standard errors apart. A likely cause, not tested here, is CRB vs
  Datastream curve prices.
- *Panel C (spreading):* the paper reports it for 1960–2014 only. WRDS Datastream starts
  around 1977, so there is no like-for-like target.
- *R²:* we report unadjusted R². The paper's values match our adjusted R² (0.17 vs 0.17
  nearby, 0.06 vs 0.06 spreading).
- *Coverage:* gasoline is spliced from HU to RBOB from the January 2007 contract, as the paper
  splices HU/RB; copper starts in 1988-07, the earliest available on WRDS.

**Roll rule:** a contract enters the panel only if both its delivery month and its last
trading day are after month t+2, as in the paper (Section 2.1). Crude oil, heating oil and
gasoline expire the month before delivery, so filtering on delivery month alone held them one
contract too close to expiry; the old rule is kept as a robustness note in the methodology page.

**Open upstream item (Kayla's code, unchanged here):** `calculate_basis_momentum` can bridge a one-month
gap (Rough Rice, 1987-11, recorded in `_output/regressions/cross_checks.csv`).

## Extension: Basis-Momentum Monitor

The **Basis-Momentum Monitor** turns the replication into a tool a commodity investor can use
every month. It answers the three questions the paper leaves open: *what does
basis-momentum hold now and is it still working, can you actually earn it after
trading costs, and does it depend on a few markets?*

```bash
doit                                 # builds the replication and Basis-Momentum Monitor
python src/refresh_monitor.py        # one command: newest WRDS month, rebuild
streamlit run dashboard/app.py       # Monitor, Trading Costs and Robustness tabs first
```

### Why it is needed

| | |
|---|---|
| **What the paper claims** | Sorting commodities on basis-momentum earns large returns, beyond basis and momentum (1960–2014). |
| **What it does not do** | It reports **gross** returns only, stops in 2014, and never shows whether the result rests on particular commodities. Its strategy rolls futures contracts every few months, but the cost of rolling never enters. |
| **What we built** | A monitor on top of the exact Table 1 sorts: current positions and out-of-sample tracking, returns after trading costs with rolls counted as trades, robustness to dropping markets, and two case studies. |
| **Who would use it** | A commodity portfolio manager or researcher deciding whether to trade or build on basis-momentum: what to hold this month, whether it still pays after costs, and how fragile it is. |
| **How we know it worked** | 20 tests (`src/test_extension.py`), run in CI: turnover and roll counting, net returns, exclusions, the drawdown and refresh logic on hand-built inputs, and checks on the real data that Basis-Momentum Monitor's returns equal Table 1's High4−Low4 exactly. |

### What it adds

| Question | Output (`_output/extension/`) | Dashboard |
|---|---|---|
| What does the signal hold now? | `monitor_current_positions.csv` | Monitor |
| Is it still working? | `monitor_tracking.csv`: paper sample, since 2014, since publication (2019), last 36 and 12 months; `monitor_cumulative.png` with a 60-month rolling t statistic | Monitor |
| Can you trade it? | `costs_net_returns.csv` / `.png`: turnover on contracts (a roll is a trade), net returns for 0–50 bps per unit traded, break-even cost | Trading Costs (cost slider) |
| Is it fragile? | `robustness_exclusions.csv` / `.png`: without each commodity, each sector, or the five thinnest markets | Robustness (live: drop any commodities, pick any window) |
| When did it fail, and why? | `case_study_drawdown.csv`, `case_study_contributions.csv`, `case_study_drawdown.png` | Monitor (case study) |

### What we found

Exact, current values are written by the code to `_output/extension/results.md`;
the statements below are rounded so they stay true as the data are refreshed.

- **It is robust across markets.** Dropping any single commodity or sector leaves
  the paper-sample nearby return well above 13% a year with t statistics above 3.5.
- **It is weaker since publication.** Since 2019 the nearby High4−Low4 return is
  still positive but no longer statistically significant.
- **Rolls dominate trading.** About 70% of the strategy's turnover comes from rolling
  contracts, not from changes in what it holds.

**Case study 1: the spreading premium mostly disappears after costs.** The paper's
spreading strategy earns about 5% a year gross in our 1986–2014 sample, but it
trades two contracts per commodity, so its break-even cost is **under 10 bps** per
unit traded; at 10 bps it loses money. The nearby strategy survives costs much
better (break-even around 45–55 bps). An investor should treat the spreading
premium as a measure of the term structure, not a tradable return.

**Case study 2: the worst drawdown.** Nearby basis-momentum lost **about two-thirds**
of its value from mid-2016 to the 2020–21 trough, its worst fall since 1986, and
did not regain its peak until 2025. The short leg did most of the damage, and the
largest single loss was being **short lumber** during the 2020 lumber boom: the
signal kept lumber in its short portfolio while the price surged, and most of that
loss came between July and November 2020. The monitor shows
the rolling t statistic falling below zero in this period, which is the warning a
user of the signal would have seen.

### Refreshing

`END_DATE` is a committed constant in `src/settings.py`, as the course requires.
`python src/refresh_monitor.py` asks WRDS (ICE softs) and Databento (CME
commodities) how far each source goes, moves `END_DATE` to the newest month
complete for **all** commodities, runs `doit`,
and prints the new findings; commit the one-line change it makes. It changes
nothing if there is no new complete month. `--check` only reports, and `--month
YYYY-MM` sets the month by hand. The CME commodities are dated from Databento
(current to the latest session) and the ICE softs from WRDS, so the monitor runs
through November 2026; a refresh next month downloads only the new month-end.

### Limitations

Turnover ignores weight drift within the month and charges each leg of a spreading
position separately (exchange calendar-spread orders are usually cheaper, so the
spreading break-even is conservative). There is no market-impact model. Liquidity
is ranked by total open interest in contracts, which differ in size across
commodities. Sector membership follows the paper's sector names, with cotton and
lumber assigned to industrial materials by us.

Method, outputs and tests: [Basis-Momentum Monitor methods](docs_src/site/extension_methodology.md).
Code: `src/extension_analysis.py` (analysis), `src/run_extension.py` (outputs),
`src/refresh_monitor.py` (refresh), `dashboard/app.py` (tabs).

## Quick Start

The quickest way to run code in this repo is to use the following steps.

You must have TexLive (or another LaTeX distribution) installed on your computer and available in your path.
You can do this by downloading and installing it from here ([windows](https://tug.org/texlive/windows.html#install)
and [mac](https://tug.org/mactex/mactex-download.html) installers).


First, you must have the `conda` package manager installed (e.g., via Anaconda). However, I recommend using `mamba`, via [miniforge](https://github.com/conda-forge/miniforge) as it is faster and more lightweight than `conda`.

Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate p09_boons_prado_2019
```

Finally, run the project tasks:
```bash
doit
```
And that's it!


### Other commands

#### Unit Tests and Doc Tests

You can run the unit test, including doctests, with the following command:
```
pytest --doctest-modules
```

You can build the documentation with:
```
rm ./src/.pytest_cache/README.md
jupyter-book build -W ./
```
Use `del` instead of rm on Windows


#### Setting Environment Variables

You can [export your environment variables](https://stackoverflow.com/questions/43267413/how-to-set-environment-variables-from-env-file)
from your `.env` files like so, if you wish. This can be done easily in a Linux or Mac terminal with the following command:
```bash
set -a  # automatically export all variables
source .env
set +a
```
On Windows (PowerShell):
```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
```

### Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting Python code.

```bash
# Auto-fix linting issues (e.g., unused imports, undefined names)
ruff check . --fix

# Format code (consistent style, spacing, line length)
ruff format .

# Sort imports, then fix linting issues, then format
ruff format . && ruff check --select I --fix . && ruff check --fix .
```

- `ruff check --fix` applies safe auto-fixes for linting violations
- `ruff format` formats code similar to Black
- `--select I` targets only import sorting rules (isort-compatible)

### General Directory Structure

 - The `assets` folder is used for things like hand-drawn figures or other
   pictures that were not generated from code. These things cannot be easily
   recreated if they are deleted.

 - The `_output` folder, on the other hand, contains dataframes and figures that are
   generated from code. The entire folder should be able to be deleted, because
   the code can be run again, which would again generate all of the contents.

 - The `data_manual` is for data that cannot be easily recreated. This data
   should be version controlled. Anything in the `_data` folder or in
   the `_output` folder should be able to be recreated by running the code
   and can safely be deleted.

 - I'm using the `doit` Python module as a task runner. It works like `make` and
   the associated `Makefile`s. To rerun the code, install `doit`
   (https://pydoit.org/) and execute the command `doit` from the repository
   directory. Note that doit is very flexible and can be used to run code
   commands from the command prompt, thus making it suitable for projects that
   use scripts written in multiple different programming languages.

 - I'm using the `.env` file as a container for absolute paths that are private
   to each collaborator in the project. You can also use it for private
   credentials, if needed. It should not be tracked in Git.

### Data and Output Storage

I'll often use a separate folder for storing data. Any data in the data folder
can be deleted and recreated by rerunning the PyDoit command (the pulls are in
the dodo.py file). Any data that cannot be automatically recreated should be
stored in the "data_manual" folder. Because of the risk of manually-created data
getting changed or lost, I prefer to keep it under version control if I can.
Thus, data in the "_data" folder is excluded from Git (see the .gitignore file),
while the "data_manual" folder is tracked by Git.

Output is stored in the "_output" directory. This includes dataframes, charts, and
rendered notebooks. When the output is small enough, I'll keep this under
version control. I like this because I can keep track of how dataframes change as my
analysis progresses, for example.

Of course, the _data directory and _output directory can be kept elsewhere on the
machine. To make this easy, I always include the ability to customize these
locations by defining the path to these directories in environment variables,
which I intend to be defined in the `.env` file, though they can also simply be
defined on the command line or elsewhere. The `settings.py` is responsible for
loading these environment variables and doing some preprocessing on them.
The `settings.py` file is the entry point for all other scripts to these
definitions. That is, all code that references these variables and others are
loaded by importing `config`.

### Naming Conventions

 - **`pull_` vs `load_`**: Files or functions that pull data from an external
 data source are prepended with "pull_", as in "pull_fred.py". Functions that
 load data that has been cached in the "_data" folder are prepended with "load_".
 For example, inside of the `pull_CRSP_Compustat.py` file there is both a
 `pull_compustat` function and a `load_compustat` function. The first pulls from
 the web, whereas the other loads cached data from the "_data" directory.


### Dependencies and Virtual Environments

#### Working with `conda` environments

This project uses conda for environment management. The dependencies are stored in `environment.yml`.

To create/update the environment:
```bash
conda env create -f environment.yml
# or to update an existing environment:
conda env update -f environment.yml
```

To activate the environment:
```bash
conda activate p09_boons_prado_2019
```

To export the current environment:
```bash
conda env export > environment.yml
```

**Tip:** Consider using `mamba` instead of `conda` for faster package resolution. Install via [miniforge](https://github.com/conda-forge/miniforge).

