# Data — WRDS Datastream commodity futures

Every exhibit is built from one pull of WRDS Datastream futures (`tr_ds_fut`)
and one cleaning step. This page says what is pulled, how it is cleaned, what
the validation tests found, and where the data differ from the paper's.

## Run

```bash
cp .env.example .env          # set WRDS_USERNAME; the password lives in ~/.pgpass
doit futures_pull futures_clean futures_dataset futures_overview
python -m pytest -q src/test_datastream_futures.py src/test_futures_dataset.py
```

`doit part4` and `doit regressions` run the pull and cleaning first when needed.

| Task | Writes | Used by |
|---|---|---|
| `futures_pull` | `_data/futures/raw/`, `source_manifest.json` | `futures_clean` |
| `futures_clean` | `_data/futures/clean/`, `coverage.csv` | everything below |
| `futures_dataset` | Kayla's panel, returns and signals, all months through `END_DATE` (`_data/futures/futures_*.parquet`) | dashboard, `futures_overview` |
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

## Differences from the paper's data

- Source: Datastream, not the CRB.
- Start: 1973-74 for most commodities (1977-79 for gold, coffee, cotton, the
  meats and heating oil; crude 1983, gasoline 1984, rice 1986, copper 1988),
  not 1959.
- The replication exhibits evaluate 1986-01 to `PAPER_END_DATE`, as before.
