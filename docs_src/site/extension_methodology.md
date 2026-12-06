# Basis-Momentum Monitor: the extension

The Basis-Momentum Monitor tracks the signal's positions and performance, with trading costs, robustness checks and
two case studies, built on the exact Table 1 sorts.

The paper shows that basis-momentum sorts earned large **gross** returns through
February 2014. A commodity investor who wants to use the signal today needs
three answers the paper does not give:

1. **Is it still working?** Which commodities does the signal hold now, and how
   has it done since the paper's sample ended and since publication?
2. **Can you trade it?** How much does it trade once contract rolls are counted,
   what is left after costs, and at what cost does it stop paying?
3. **How robust is it?** Does the result depend on one commodity, one sector, or
   the thinnest markets?

The extension answers all three with the exact Table 1 sorts
(`table1_figure1.portfolios_from_combined`), so every number lines up with the
replication. Results are in `_output/extension/` and in three dashboard tabs
(`streamlit run dashboard/app.py`: Monitor, Trading Costs, Robustness).

## Run

```bash
doit extension                     # or plain `doit`, which builds everything
python src/refresh_monitor.py      # move END_DATE to the newest WRDS month and rebuild
python -m pytest -q src/test_extension.py
streamlit run dashboard/app.py
```

`_output/extension/results.md` states the current findings. It is generated, so
no number on this page is typed by hand.

## 1. Monitor

- **Current positions** (`monitor_current_positions.csv`): the High4, Mid and
  Low4 portfolios formed at the end of the latest month, with each commodity's
  signal and rank. These are the positions to hold next month.
- **Tracking** (`monitor_tracking.csv`): annualized mean, t statistic and Sharpe
  ratio for the paper sample (1986-02 to 2014-02, the paper's post-1986 column),
  since the paper's sample (from 2014-03), since publication (from 2019-03), and
  the last 36 and 12 months.
- **Rolling significance** (`monitor_rolling.csv`, `monitor_cumulative.png`):
  60-month rolling mean and t statistic on a full calendar. A window needs at
  least 90% of its months; gaps are never bridged.

**Refreshing.** `END_DATE` is a committed constant in `src/settings.py`, as the
course requires. `python src/refresh_monitor.py` queries WRDS for each
commodity's latest settlement, takes the newest month that is complete for
every commodity (the data must reach the month's last business day), rewrites
the `END_DATE` line, and runs `doit`. Every task depends on `settings.py`, so the
pull downloads the new window and all outputs, including the monitor, are
rebuilt. The script changes nothing if there is no new complete month; `--check`
only reports and `--month YYYY-MM` skips WRDS. Commit the one-line change.

## 2. Trading costs

Turnover is measured on **contracts**, not commodities. After each formation
month the strategy holds signed weights on futures contracts:

- nearby strategy: +1/4 on each High4 commodity's first-nearby contract, −1/4 on
  each Low4 commodity's;
- spreading strategy: each commodity long its first and short its second nearby
  (reversed for Low4), 1/4 per leg.

Turnover in month t is Σ|w_t − w_{t−1}| over contracts. Because weights are keyed
by contract code, rolling into the next contract is a trade like any other. The
split in `costs_turnover.csv` attributes trades of a commodity held on the same
side in both months to **rolls**, and the rest to **rebalancing**. After a month
with no portfolio, positions are rebuilt from cash.

Net return = gross return − cost × turnover, for costs of 0 to 50 bps per unit of
notional traded (one way). The **break-even cost** is mean gross return divided
by mean turnover (`costs_net_returns.csv`, `costs_net_returns.png`).

**Limitations.** Weight drift within the month is ignored. Each leg of a
spreading position is charged separately; exchange calendar-spread orders are
usually cheaper, so the spreading break-even is conservative. No market impact
or capacity model is applied.

## 3. Robustness

`robustness_exclusions.csv` reruns the Table 1 sorts after dropping:

- each commodity in turn (leave one out);
- each of seven sectors, following the paper's sector groups (energy, grains,
  oilseeds, meats, metals, softs, industrial materials);
- the five markets with the lowest median total open interest (all listed
  contracts summed, 1986–2014; `robustness_liquidity.csv`).

The panel's own contract is not used to measure liquidity: the paper's roll rule
often selects an off-cycle month (for silver, a median of 44 contracts of open
interest), so open interest is summed over all listed contracts. Contract sizes
differ across commodities, so this ranks markets only roughly.

The Robustness tab reruns the sorts live for any set of excluded commodities and
any window of formation months. A window never uses signals from outside it.

## 4. Case studies

- **The worst drawdown** (`case_study_drawdown.csv`, `case_study_contributions.csv`,
  `case_study_drawdown.png`): the deepest fall of nearby High4−Low4 wealth since
  the paper's sample, with its peak, trough, recovery and duration, and each
  commodity's summed contribution while held (+1/4 of its return in High4,
  −1/4 in Low4). Contributions are summed, not compounded, so the two legs add
  up to the summed long-short return over the episode.
- **The spreading premium after costs**: the paper-sample spreading return at
  0, 5 and 10 bps per unit traded and its break-even, against the nearby
  strategy (from `costs_net_returns.csv`).

The findings are stated in the generated `results.md`.

## Tests (`src/test_extension.py`)

- Turnover: a replaced commodity and a rolled contract each trade the expected
  notional; an unchanged book trades nothing; a book is rebuilt after a gap.
- Spreading weights net to zero within each commodity.
- Net returns and the break-even cost on hand-computed inputs.
- Excluded commodities never enter a portfolio; with no exclusion the sorts equal
  Table 1 exactly; a window uses no signals from outside it.
- Current positions come from the latest formation month only.
- Rolling statistics need 90% of their window.
- The drawdown's peak, trough and recovery on a hand-built series, and episode
  contributions that add up to the long-short return.
- The refresh's month rule (the last business day must be covered; the common
  month is the minimum across commodities), that it rewrites only the
  `END_DATE` line, and that `--check` changes nothing.
- Validation on the real outputs (skipped without data): the monitor series
  equals Table 1's High4−Low4 to 1e-12, the robustness baseline equals Table 1's
  statistics, and turnover stays within its mechanical bounds.
