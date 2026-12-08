# Table 1 and Figure 1 — Portfolio sorts and extended performance

Table 1 reports the returns of commodity portfolios sorted on basis-momentum,
with sorts on basis and momentum as benchmarks. Figure 1 plots their cumulative
High4-minus-Low4 returns. The numerical targets correspond to the post-1986
sample in the [earlier author manuscript](https://conference.nber.org/confer/2016/CEMf16/Boons_Prado.pdf).

Both exhibits use the same set of monthly portfolio returns:
`run_table1.py` constructs the portfolios and `run_figure1.py` plots them.
The update extends these results beyond the original sample through `END_DATE`
in `src/settings.py`.

## Run from a clean clone

From the repository root, install `requirements.txt` in the project environment
and configure data access as described in
[data methods](data_pull_methodology.md).

```bash
doit table1 figure1 update
python -m pytest -q src/test_table1.py
```

The interactive exhibits and accompanying website can be generated with:

```bash
doit build_chartbook_site
```

## Data and shared pipeline

The historical replication uses WRDS Datastream futures data. The extended
sample incorporates Databento observations according to the source combination
rules described in [data methods](data_pull_methodology.md).

Table 1 reuses the shared futures panel, returns, and signals rather than
constructing a separate commodity dataset.

The panel is post-roll: both the delivery month and the last trading day
must be strictly after formation month t+2. Returns are calculated by
repricing the same selected contract in the following month.

This prevents price differences between contracts with different maturities
from being incorrectly treated as realized holding-period returns.

The panel is unbalanced because commodities have different listing histories,
contract availability, and signal warmup periods.

## Signal construction

Three signals are calculated using information available at the end of
formation month t.

### Basis

Basis measures the slope of the nearby futures curve:

$$
B_{i,t} = \frac{F^{(2)}_{i,t}}{F^{(1)}_{i,t}} - 1.
$$

Positive basis indicates that the second-nearby futures price exceeds
the first-nearby price. Negative basis indicates the opposite.

### Momentum

Momentum is the compounded first-nearby futures return over the preceding
twelve months:

$$
M^{(1)}_{i,t}
=
\prod_{j=0}^{11}(1+r^{(1)}_{i,t-j})-1.
$$

Here the returns are indexed by their realization month, so only returns
known by formation month t enter the signal.

### Basis-momentum

Basis-momentum (BM12) is the difference between the compounded returns of
the first- and second-nearby futures contracts:

$$
BM_{i,t}
=
\prod_{j=0}^{11}(1+r^{(1)}_{i,t-j})
-
\prod_{j=0}^{11}(1+r^{(2)}_{i,t-j}).
$$

The distinction from conventional momentum is that basis-momentum measures
relative historical performance across nearby maturities rather than
directional commodity performance alone.

The paper relates this characteristic to the shape of the futures term
structure and imbalances in the supply and demand for futures contracts.

## Portfolio construction

The sorting and aggregation rules are implemented in `table1.py` and
`portfolio_sorts.py`.

- **Common universe:** only commodities with all three signals available
  in formation month t enter the sorts. This ensures that the strategies
  are compared over the same formation-time investment universe.
- **High4 and Low4:** the four highest- and four lowest-ranked commodities,
  respectively. Mid contains the remaining eligible commodities.
- **Minimum universe:** at least eight eligible commodities are required.
  Mid is empty if exactly eight commodities are available.
- **Tie-breaking:** commodities with identical signal values are ranked
  deterministically by commodity name.
- **Weights:** equal within each portfolio.
- **Timing:** portfolios are formed at the end of month t and evaluated
  using returns realized during month t+1.

The High4-minus-Low4 return is

$$
r^{H-L}_{t+1}
=
\frac{1}{4}\sum_{i\in H_t}r_{i,t+1}
-
\frac{1}{4}\sum_{i\in L_t}r_{i,t+1}.
$$

Portfolio membership is fixed before the holding-period outcomes are
observed. If a preselected member has a missing return, the corresponding
portfolio-month is missing. We do not rerank commodities or redistribute
portfolio weights using next-month return availability.

The full formation-month membership history is exported in
`table1_memberships.csv`, providing an audit trail for the portfolio returns.

## Nearby and spreading returns

Table 1 evaluates two return measures.

Nearby returns are realized first-nearby same-contract returns:

$$
r^{nearby}_{i,t+1}=r^{(1)}_{i,t+1}.
$$

Spreading returns are the difference between first- and second-nearby returns:

$$
r^{spread}_{i,t+1}
=
r^{(1)}_{i,t+1}-r^{(2)}_{i,t+1}.
$$

Nearby returns capture directional futures performance, whereas spreading
returns capture relative performance across contract maturities.

The distinction is important because a signal that predicts nearby returns
does not necessarily predict spreading returns. The latter provides evidence
about predictability along the futures curve beyond outright commodity
price movements.

## Summary statistics

Statistics are calculated using `portfolio_sorts.summarize`.

For monthly decimal returns, the annualized arithmetic mean return in
percent is `1200 * mean(return)`.

The conventional t statistic and annualized Sharpe ratio are

$$
t=\frac{\bar r}{s_r/\sqrt{N}},
\qquad
SR=\sqrt{12}\frac{\bar r}{s_r},
$$

where N is the number of valid monthly observations and the standard
deviation is calculated from monthly returns.

A calendar-aware HAC(1) t statistic is also exported as a sensitivity
check for serial dependence. Missing observations are not treated as
adjacent calendar months.

The number of valid observations can differ across return measures,
portfolios, and evaluation windows.

## Comparison with the paper

The historical replication window runs from January 1986 through February
2014. The exact comparison with the paper's post-1986 Table 1 column
begins in February 1986.

The paper's annualized High4-minus-Low4 mean returns and t statistics are
transcribed in `run_table1.paper_targets()`:

| Signal | Nearby (%) | Nearby t | Spreading (%) | Spreading t |
|---|---:|---:|---:|---:|
| Basis-momentum | 16.77 | 4.23 | 5.17 | 5.60 |
| Basis | -6.07 | -1.48 | 0.27 | 0.28 |
| Momentum | 14.53 | 2.92 | 0.36 | 0.41 |

These are the authors' benchmark values, not our replication estimates.
Our estimates are generated in `table1_statistics.csv`.

The comparison in `replication_tolerance.py` evaluates whether the
replicated estimates fall within two of the paper's standard errors
and whether the statistical significance agrees.

The replication supports the paper's central finding that basis-momentum
predicts both nearby and spreading returns. The spreading result is
particularly notable because conventional momentum exhibits much weaker
predictive power for relative returns across maturities in the paper.

The conventional basis spreading return is the principal discrepancy,
falling outside the comparison band. The
[Tables 2 and 9 page](table2_table9_methodology.md#basis-and-spreading-returns)
examines this difference in greater detail.

The authors use CRB/FII data, whereas our historical replication uses
Datastream. Differences in contract coverage, seasonal markets, and
the eligible investment universe can therefore affect the replicated
estimates. The comparison applies consistent numerical tolerances, and
remaining discrepancies are explicitly documented.

## Figure 1

Figure 1 plots cumulative High4-minus-Low4 log returns:

$$
L_T=\sum_{t=1}^{T}\log(1+r_t^{H-L}).
$$

The historical figure evaluates all three strategies over their common
valid months within each return type.

Following the paper, the basis strategy is reversed in the cumulative
figure (long low basis, short high basis). The original High4-minus-Low4
direction is retained in the Table 1 statistics.

Missing months are displayed as gaps rather than interpolated.

Figure 1 complements the summary statistics by showing the timing of
strategy profitability. Similar average returns can conceal substantial
differences in cumulative performance, drawdowns, and the periods in
which the strategies earn their returns.

## Update: out-of-sample and post-publication performance

`run_update.py` applies the same Table 1 sorting rules through `END_DATE`,
without selecting new strategy parameters using the extended sample.

The update separates five evaluation windows:

| Window | Holding months |
|---|---|
| Paper sample | February 1986 – February 2014 |
| After the paper's sample | March 2014 – END_DATE |
| Before publication | March 2014 – February 2019 |
| Since publication | March 2019 – END_DATE |
| Full sample | February 1986 – END_DATE |

February 2019 is the paper's publication-issue date.

Separating the post-sample and post-publication periods follows the
distinction motivated by
[McLean and Pontiff (2016)](https://doi.org/10.1111/jofi.12365),
who examine changes in stock return predictability outside the original
sample and following publication.

### Results and interpretation

The updated results suggest that the original basis-momentum premium
has weakened outside the paper's sample, although the pattern differs
between nearby and spreading returns.

Nearby profitability declines substantially during the interval between
the end of the paper's sample and publication, but partially recovers
following publication. Spreading profitability exhibits a more consistent
decline across these evaluation windows.

Both basis-momentum strategies retain positive average returns in the
post-publication sample in our current results, but neither is statistically
significant at the conventional 5% level.

The distinction between nearby and spreading performance matters for
implementation. A smaller gross spreading premium leaves less room
to absorb trading costs, particularly when the strategy requires
positions in multiple futures contracts.

The exact estimates, t statistics, Sharpe ratios, and observation counts
are generated in `_output/update/update_table.csv`. The associated
`results.md` and `update_macros.tex` are generated directly from these
statistics.

### Limitations

The deterioration in nearby profitability before publication complicates
a simple publication-decay explanation.

Increased investor awareness and competition may contribute to weaker
returns, but changes in commodity market conditions, liquidity, volatility,
and the composition of the eligible investment universe provide alternative
explanations.

The formal publication date also need not correspond to the first date
on which investors could access the research.

The comparisons are descriptive rather than causal. Lower statistical
significance in the shorter evaluation windows does not itself establish
that expected returns have declined.

## Interactive exhibits and extension

The ChartBook gallery contains both the historical Figure 1 and an
interactive version of the extended cumulative performance figure.

The interactive exhibit allows readers to toggle strategies, inspect
individual observations, and zoom into different historical periods.
Vertical dashed lines mark the end of the paper's sample and publication.

Unlike the historical common-month comparison, the extended figure
accumulates each strategy's available returns separately. Missing
observations are excluded from accumulation and displayed as gaps.
The figures may therefore differ slightly over their overlapping dates.

The exhibits are generated by `build_chartbook_charts.py` from existing
pipeline outputs, without additional data pulls or independent portfolio
estimation.

The [Basis-Momentum Monitor](extension_methodology.md) builds on these
same portfolio construction rules to examine rolling performance,
transaction costs, robustness to commodity exclusions, and the
contributions of individual commodities to the worst drawdown.

## Outputs and report handoff

`_output/table1/`:

- `table1_statistics.csv`: statistics by portfolio, period, and return type.
- `table1.csv`, `table1.html`, `table1.tex`: formatted replication table.
- `monthly_portfolio_returns.csv`: underlying monthly portfolio returns.
- `table1_memberships.csv`: formation-month portfolio membership.
- `high4_low4.csv`: monthly long-short factor returns.

`_output/figure1/`:

- `figure1_all_historical.png`: historical cumulative performance.

`_output/update/`:

- `update_table.csv`, `update_table.tex`: extended sample statistics.
- `update_cumulative.png`: extended cumulative performance.
- `update_interactive.html`: interactive ChartBook exhibit.
- `update_macros.tex`: automatically generated LaTeX statistics.
- `results.md`: automatically generated update conclusion.

The LaTeX report imports the generated tables, figures, and macros rather
than transcribing numerical results.

## Tests and verification scope

`src/test_table1.py` checks the portfolio sorts on a hand-built cross-section,
including correct High4 and Low4 membership, equal weights, and the
High4-minus-Low4 return.

On the real analysis outputs, the nearby portfolio returns are compared
with the futures returns of the corresponding portfolios in Table 5 over
months reported by both tables.

The Table 5 consistency check requires the relevant pipeline outputs
to exist locally.

The replication tolerance procedure additionally compares the estimates
against the supplied manuscript benchmarks.