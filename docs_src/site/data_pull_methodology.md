# Data — WRDS Datastream and Databento commodity futures

Every exhibit is built from WRDS Datastream futures (`tr_ds_fut`), extended
for the CME commodities with Databento (`GLBX.MDP3`) after Datastream ends.
This page says what is pulled, how it is cleaned and combined, what the
validation found, and where the data differ from the paper's.

## Run

```bash
cp .env.example .env          # set WRDS_USERNAME; the password lives in ~/.pgpass
doit futures_pull futures_clean futures_dataset futures_overview
python -m pytest -q src/test_datastream_futures.py src/test_futures_dataset.py
```

Every exhibit task (`doit table1`, ... `doit table9`) runs the pull and cleaning first when needed.

| Task | Writes | Used by |
|---|---|---|
| `futures_pull` | `_data/futures/raw/`, `source_manifest.json` | `futures_clean` |
| `futures_clean` | `_data/futures/clean/`, `coverage.csv` | everything below |
| `futures_dataset` | the shared panel, returns and signals, all months through `END_DATE` (`_data/futures/futures_*.parquet`) | dashboard, `futures_overview` |
| `futures_overview` | `_output/commodity_overview.csv` (paper sample), `_output/futures_data_coverage.png` | report |
| `part4`, `regressions` | Tables 4/5 and 2/9 (paper sample) | report |

`futures_dataset` and the regressions build the panel and returns with the same
function (`panel_and_returns` in `src/build_futures_dataset.py`), and a test
checks that their signals are identical.

## The window is a commit, not a setting

`START_DATE`, `PAPER_END_DATE` and `END_DATE` are constants in
`src/settings.py`; `config("END_DATE")` raises, so no `.env` can change them.

| Constant | Value | Use |
|---|---|---|
| `START_DATE` | 1959-07-01 | the paper's start; Datastream begins in 1973, so the pull takes what exists |
| `PAPER_END_DATE` | 2014-02-28 | end of the replication sample (`SAMPLE_END`) |
| `END_DATE` | 2026-03-31 | data cutoff of this edition, for the update |

`END_DATE` is the last month-end with prices for all 21 commodities: in the
current WRDS vintage the CME Group contracts end on 2026-04-03.

**If `END_DATE` changes, what reruns?** `futures_pull` has `src/settings.py` in
its `file_dep`, so `doit` reruns it; the pull's manifest records the window
each file was pulled with, so every series is downloaded again; the new raw
files change the targets that `futures_clean` depends on, and the clean files
change the inputs of `part4` and `regressions`. A second `doit` does nothing.

## What is pulled

`src/pull_datastream_futures.py` downloads, for each series in
`data_manual/datastream_series.csv`, the last settlement of every contract in
every month (plus volume and open interest). That is all the month-end panel
and the same-contract returns of Equation (1) need. Files are saved as pulled
to `_data/futures/raw/{series_id}.parquet`; `_data/futures/source_manifest.json`
records each file's query, window, dates and SHA-256. A series is downloaded
again only when its map row, the window, the query or the saved format
changes, or when the file on disk no longer matches its hash.

## The series map

Datastream retired the CBOT and CME pit series when the pits closed: their
prices stop on 2015-07-02 even where contracts are listed later. The previous
pull used those pit series, so it could not reach the present. Datastream's
**composite** series (pit and electronic) cover the whole history instead and
are used here. Three contracts were delisted and replaced, and are spliced as
the paper splices HU/RB:

| Commodity | Series used | Splice (by delivery month) |
|---|---|---|
| Rough rice | RR, then the ZR composite | RR through Nov 2001, ZR from Dec 2001 |
| Gasoline | HU, then RBOB (RB) | HU through Dec 2006, RB from Jan 2007 |
| Lumber | LBS, then the new CME contract (LBR) | LBS through May 2023, LBR from Jun 2023 |

The splice is by contract, not by date: a month's panel can hold an old and a
new contract, but every return is computed on one contract of one series, so no
return crosses the splice. Eight legacy pit series are also pulled
(`role = check`), only to reconcile against.

## Cleaning rules

`src/clean_datastream_futures.py` applies seven rules, each counted in
`_data/futures/coverage.csv`:

1. A settlement of exactly zero is a placeholder, not a price (8 soybean rows).
   Negative prices are real and kept.
2. An empty last trading day (old wheat and lean hog contracts) is set to the
   contract's last settlement date.
3. `contrdate` (`MMYY`) gets the century nearest its last trading day.
4. A contract whose last trading day is more than two years from its delivery
   carries a placeholder date and is dropped (3 soybean meal, 3 soybean oil).
   Kept, it would rank as a near contract in 2025-26.
5. A settlement 100 times too small or large relative to the commodity's
   13-month price level is a cents/dollars slip and is rescaled (15 rice, 4
   silver); another quote more than five times off is dropped (7 rice, 1 each
   oats, soybean meal, crude oil).
6. Where a delivery month has two codes (soybean meal), the one with more
   observations is kept.
7. The splice above.

## Validation (in `src/test_datastream_futures.py`)

Each tolerance was fixed before the test was first run on the data.

| Check | Tolerance | Result |
|---|---|---|
| Composite vs legacy pit (8 commodities) and rice ZR vs RR: same contract, same month-end | ≥1,000 matches, ≥99% within 1% | passes (all 9 pairs) |
| Months observed per commodity, first month to `END_DATE` | zero missing | passes (all 21) |
| No month-to-month price move of 5× within a contract | zero | passes (after rule 5) |
| Panel rank order equals delivery order | zero violations | passes |
| Two eligible contracts / R1 and R2 returns available | ≥99% / ≥98% of months | passes |

**Findings.** The rice composite quotes some 2002-06 contracts in dollars
rather than cents (rule 5 exists because of it). Legacy pit soybean oil, which
the previous pull used, disagrees with the composite by about 0.36 cents in
1978 and 1986-1991; the legacy series is the faulty one, since over 1986-1991
its spreading return is three times as volatile as the composite's (1.21 vs
0.37 points a month) and negatively autocorrelated, while the two sources agree
exactly for soybeans and soybean meal. The legacy soybean oil series is
therefore no longer pulled or reconciled against; it would fail the check
above. Datastream also gives the March 2007 NYMEX gasoline and heating oil
contracts February's last trading day; the panel's `futcode` tie-break still
orders them correctly.

## Databento (CME Group, from June 2010)

Databento's CME Globex feed covers 17 of the 21 commodities (not the ICE softs)
from 2010-06-06. Like the WRDS pull, the Databento pull keeps one settlement per
contract per month-end; Databento cannot filter that on its side, so each
request is a 36-hour window from the start of the month's last weekday:

- **Contracts:** `symbology.resolve` on each root's parent symbol (`ZC.FUT`,
  free) lists every child symbol; calendar spreads, strips and user-defined
  spreads are dropped and the outright contracts are requested by instrument id
  (raw symbols such as `ZCN0` repeat every decade).
- **Settlements:** `statistics` schema, `stat_type` 3 (settlement) and 9 (open
  interest); the final settlement is preferred to the preliminary one. The
  window holds the final settlement of the last weekday and of the day before
  (a fallback when the last weekday is a holiday).
- **Definitions:** `definition` schema, once per contract, for its expiration
  (last trading day) and maturity (delivery month).
- **Cost and caching:** every request is priced with `metadata.get_cost` first
  and the pull stops if any costs more than $0 (the course subscription makes
  them free). Month-ends already pulled are listed in
  `_data/futures/databento/manifest.json` and never requested again; with
  nothing new the task makes no API call. About 0.3–0.5 GB is downloaded once;
  the stored month-end data are a few MB.

`clean_databento_futures.py` writes the same contract-month schema as the
Datastream cleaning (delivery windows from the series map, so lumber is LBS
then LBR; zero settlements dropped; instrument ids offset so they cannot clash
with Datastream codes).

**Combining.** `combine_futures_sources.py` keeps Datastream through each
commodity's last complete month and appends Databento's later months. A
Databento contract that Datastream also lists takes its Datastream code, so a
position held across the switch is still one contract. With the current WRDS
snapshot the switch is after March 2026 for the CME commodities; the ICE softs
are Datastream throughout. `sources.csv` records each commodity's switch month.

## Validation against Databento (`src/validate_databento.py`)

The course's validation for this project is to reconcile Datastream with
Databento where both exist (June 2010 to Datastream's end). Both report the
exchange's settlements, so they should agree almost exactly. Tolerances were
fixed before the comparison was first run (2026-12-05) and are asserted in
`src/test_databento.py`:

| Check, per commodity | Tolerance |
|---|---|
| Month-end settlements of the same contract on the same date | ≥99% within 0.05% |
| First-nearby monthly returns, each source through the same panel code | ≥95% within 0.10 percentage points; correlation ≥0.99 |
| Same first-nearby contract selected | ≥95% of months |
| Matched months | ≥60 |

Outputs: `_output/validation/databento_validation.csv` (one row per commodity),
`databento_exceptions.csv` (every comparison outside tolerance),
`databento_validation.png` and the generated `results.md`.

**Findings.** All 17 commodities pass every tolerance. Month-end settlements of
the same contract on the same date are identical in the two sources for almost
every observation, and the first-nearby returns built by the same panel code
coincide month by month (correlation 1.00; the 45-degree scatter in
`databento_validation.png`). Both sources report the exchange's settlement, so
this confirms that Datastream's composite series, the cleaning rules and the
contract selection reproduce exchange data. The few exceptions, all listed in
`databento_exceptions.csv`, are of two kinds. Price differences on the same
contract: Datastream's 31 August 2011 gold and silver settlements differ from
the exchange's by 0.15% and 0.75% (Datastream's 1830.2999 is not on the
exchange's price grid), and two copper contracts two years from delivery differ
by 1–2% in 2011. A different first-nearby contract: in soybean oil (May–June
2019) and gold (April 2023) Datastream lacks a contract that Databento has, so
the panel selects a later one. None of these moves a commodity outside
tolerance.

The first run flagged rough rice: every Databento price was exactly 1/100 of
Datastream's, because Databento quotes rice in dollars per hundredweight and
Datastream in cents. Its returns matched exactly. The combining step therefore
converts Databento to Datastream's units with a power-of-ten factor inferred
from the overlap (and refuses any ratio that is not a power of ten); without it,
the switch to Databento would have produced a spurious 99% fall in rice. The
tolerances were not changed: the price check is applied in common units, and
`unit_factor` is reported per commodity.

Two Databento quirks are handled in the pull and cleaning and are covered by
tests: CME reuses a few instrument ids for a different contract years later
(12 of about 2,800 ids), and re-issues the id of a few contracts during their
life. Settlements are therefore matched to contracts by id and expiry, and a
contract is identified by its delivery month. About 30 settlements dated just
after a contract's expiry (mostly feeder cattle's cash settlement) are not
tradable month-end prices and are left out.

## Differences from the paper's data

- Source: Datastream, not the CRB.
- Start: 1973-74 for most commodities (1977-79 for gold, coffee, cotton, the
  meats and heating oil; crude 1983, gasoline 1984, rice 1986, copper 1988),
  not 1959.
- The replication exhibits evaluate 1986-01 to `PAPER_END_DATE`, as before.
