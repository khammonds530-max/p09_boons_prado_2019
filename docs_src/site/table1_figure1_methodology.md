# Table 1 and Figure 1 — Portfolio sorts

Table 1 reports the returns of commodity portfolios sorted on basis-momentum,
with sorts on basis and momentum as benchmarks; Figure 1 plots their cumulative
High4-minus-Low4 returns. Both come from one set of monthly portfolio returns:
`run_table1.py` writes them and `run_figure1.py` plots them.

## Run

```bash
doit table1 figure1
python -m pytest -q src/test_table1.py
```

## Method

- **Signals** at the end of month *t*, from the shared signals file: basis
  (F2/F1 − 1), momentum (twelve months' compounded first-nearby return) and
  basis-momentum (first- minus second-nearby momentum).
- **Common universe.** Each month, only commodities with all three signals are
  sorted, so the three sorts are compared on the same commodities.
- **Portfolios** (`portfolio_sorts.sort_members`): High4 and Low4 hold the four
  highest- and lowest-ranked commodities, Mid the rest; ties are broken by name.
  A month needs at least eight commodities.
- **Returns** in month *t+1*, equal-weighted: nearby (first-nearby same-contract
  return) and spreading (first-nearby minus second-nearby). If any preselected
  member's return is missing, the portfolio-month is missing: commodities are
  never replaced after outcomes are seen.
- **Statistics** (`portfolio_sorts.summarize`): annualized mean (percent),
  iid t statistic, annualized Sharpe ratio, and a HAC(1) t statistic as a
  sensitivity check.
- **Periods** (holding months, from `analysis_config`): the replication sample
  (1986-01 to 2014-02), the paper's post-1986 column (1986-02 to 2014-02), after
  the paper's sample, before and since publication, and the full sample to
  `END_DATE`.
- **Figure 1** plots cumulative log returns of the High4-minus-Low4 portfolios,
  nearby and spreading, 1986–2014. Basis is reversed (long low basis), as in the
  paper; months with a missing return are left as gaps, not filled.

## Comparison with the paper

The paper's post-1986 Table 1 values are transcribed in
`data_manual/paper_table1_post1986.csv` and compared by
`replication_tolerance.py` (within two of the paper's standard errors, with the
same statistical significance). Basis-momentum matches; the basis spreading
return is the one cell outside the band, explained on the
[Tables 2 and 9 page](table2_table9_methodology.md#basis-and-spreading-returns).
The update (`run_update.py`) reruns these sorts through `END_DATE`.

## Tests (`src/test_table1.py`)

- The sorts on a hand-built cross-section: the right High4 and Low4 members,
  equal weights and the High4-minus-Low4 return.
- On the real outputs: the nearby portfolio returns equal the futures returns of
  the same portfolios in Table 5 in every month both report.

## Outputs

`_output/table1/`: `table1_statistics.csv` (every portfolio, period and
statistic), `table1.csv`, `.html` and `.tex`, `monthly_portfolio_returns.csv`,
`table1_memberships.csv` (the audit trail of which commodities each portfolio
held) and `high4_low4.csv`. `_output/figure1/`: `figure1_all_historical.png`.
