"""Clean the pulled Datastream series into one tidy file per commodity.

The pull (``pull_datastream_futures.py``) saves each Datastream series as it
comes. This script's only job is to turn those files into one contract-month
table per commodity, in the schema that ``build_futures_panel`` and
``build_futures_returns`` read, by applying seven documented rules, in order:

1. **Zero settlements.** A settlement of exactly zero is Datastream's
   placeholder for a far-dated contract that did not trade (it appears on a few
   soybean contracts), not a price, and the row is dropped. Negative prices are
   real (WTI in April 2020) and are kept.
2. **Missing last trading day.** Datastream leaves ``lasttrddate`` empty for
   the older contracts of some composite series (wheat, lean hogs). An expired
   contract's last trading day is its last settlement, so the empty values are
   filled with the contract's last observed date and flagged.
3. **Delivery month.** ``contrdate`` is ``MMYY``. The century is the one that
   puts the delivery year closest to the contract's last trading year.
   (``build_futures_panel`` parses ``MMYY`` with ``%y``, which is correct for
   1969-2068; the cleaned table is checked to read the same way.)
4. **Inconsistent dates.** A contract whose last trading day is more than two
   years from its delivery month carries a placeholder date (Datastream gives
   some far-dated soybean meal and oil contracts a 2026 last trading day for
   2029 delivery). The panel ranks contracts by last trading day, so such a
   contract would jump the queue; it is dropped and counted, and the script
   stops if that would remove more than 1% of a series' contracts.
5. **Scale errors.** Datastream occasionally quotes a contract in dollars
   instead of cents (a rough rice contract for 14 months in 2002-03, a far
   silver contract in 2006), or prints a stray value on a contract's last
   day. Each positive settlement is compared with the commodity's price
   level, the median of its monthly median settlements over the 13 months
   centered on the observation (a window, because in some months several rice
   contracts are mis-quoted at once): a ratio between 1/200 and 1/50, or
   between 50 and 200, is a factor-of-100 slip and is rescaled; any other
   ratio outside 1/5 to 5 is a bad quote and the row is dropped. Both are
   counted. (No commodity here moves by a factor of five within six months,
   not even crude oil in 2008 or 2020.)
6. **One code per contract.** A few series list the same delivery month under
   two codes (soybean meal: a pit and an electronic family). The code with the
   most monthly observations is kept (ties: the lower ``futcode``).
7. **Splice.** A commodity whose contract was delisted (rough rice, gasoline,
   lumber) uses the old series for delivery months up to ``last_delivery`` and
   the successor from ``first_delivery``, as set in the series map. Contracts,
   not dates, are spliced, so every return in the panel is still computed on a
   single contract of a single series: no return ever crosses the splice.

Outputs: ``DATA_DIR/futures/clean_datastream/{ticker}_futures.parquet`` and
``DATA_DIR/futures/coverage.csv``.
"""

import pandas as pd

from datastream_config import (
    COVERAGE_FILE,
    DATASTREAM_CLEAN_DIR,
    RAW_DIR,
    UNIVERSE_FILE,
    clean_path,
    load_series_map,
    raw_path,
)

CLEAN_COLUMNS = [
    "futcode", "contrname", "dsmnem", "contrdate", "lasttrddate", "date_",
    "settlement", "volume", "openinterest", "series_id", "delivery_month",
    "lasttrddate_filled",
]


def fill_last_trade_date(raw):
    """Fill an empty ``lasttrddate`` with the contract's last observed date."""
    raw = raw.reset_index(drop=True)
    raw["lasttrddate"] = pd.to_datetime(raw["lasttrddate"])
    raw["date_"] = pd.to_datetime(raw["date_"])
    last_seen = raw.groupby("futcode")["date_"].transform("max")
    raw["lasttrddate_filled"] = raw["lasttrddate"].isna()
    raw["lasttrddate"] = raw["lasttrddate"].fillna(last_seen)
    return raw


MAX_YEARS_FROM_LAST_TRADE = 2
MAX_SHARE_INCONSISTENT = 0.01


def delivery_month(contrdate, lasttrddate):
    """Delivery month (Period) from ``MMYY`` and the last trading day.

    The two-digit year is placed in the century closest to the last trading
    year. Returns the months and a boolean Series that is True where the
    delivery year is within ``MAX_YEARS_FROM_LAST_TRADE`` of the last trading
    year (False marks a placeholder last trading day). Raises if a month is
    not 01-12, which would mean ``contrdate`` is not ``MMYY``.
    """
    code = contrdate.astype(str).str.zfill(4)
    month = code.str[:2].astype(int)
    yy = code.str[2:].astype(int)
    reference = pd.to_datetime(lasttrddate).dt.year
    candidates = pd.concat([1900 + yy, 2000 + yy], axis=1)
    distance = candidates.sub(reference, axis=0).abs()
    year = candidates.where(distance.eq(distance.min(axis=1), axis=0)).min(axis=1)
    if not month.between(1, 12).all():
        raise ValueError("contrdate is not MMYY")
    consistent = (year - reference).abs().le(MAX_YEARS_FROM_LAST_TRADE)
    months = pd.PeriodIndex.from_fields(year=year.astype(int), month=month, freq="M")
    return pd.Series(months, index=contrdate.index), consistent


def drop_inconsistent_contracts(raw, consistent):
    """Drop contracts with a placeholder last trading day; refuse mass drops."""
    bad = raw.loc[~consistent, "futcode"].unique()
    share = len(bad) / raw.futcode.nunique()
    if share > MAX_SHARE_INCONSISTENT:
        raise ValueError(f"{share:.1%} of contracts have inconsistent dates")
    return raw[~raw.futcode.isin(bad)].copy(), len(bad)


SCALE_SLIP = (1 / 200, 1 / 50)
MAX_RATIO_TO_CURVE = 5
LEVEL_WINDOW_MONTHS = 13


def fix_scale_errors(raw):
    """Rescale factor-of-100 slips and drop other off-curve quotes (rule 5).

    Returns the frame and the numbers of rows rescaled and dropped.
    """
    raw = raw.copy()
    month = raw.date_.dt.to_period("M")
    positive = raw.settlement > 0
    monthly = raw.settlement.where(positive).groupby(month).median()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))
    level = monthly.rolling(LEVEL_WINDOW_MONTHS, center=True, min_periods=1).median()
    curve = month.map(level)
    ratio = raw.settlement / curve
    low = positive & ratio.between(*SCALE_SLIP)
    high = positive & ratio.between(1 / SCALE_SLIP[1], 1 / SCALE_SLIP[0])
    raw.loc[low, "settlement"] *= 100
    raw.loc[high, "settlement"] /= 100
    ratio = raw.settlement / curve
    off = positive & ~ratio.between(1 / MAX_RATIO_TO_CURVE, MAX_RATIO_TO_CURVE)
    return raw[~off].copy(), int(low.sum() + high.sum()), int(off.sum())


def keep_one_code_per_contract(raw):
    """Keep one ``futcode`` per delivery month: the one with most observations."""
    counts = (
        raw.groupby(["delivery_month", "futcode"]).size().rename("n").reset_index()
        .sort_values(["delivery_month", "n", "futcode"], ascending=[True, False, True])
    )
    keep = counts.drop_duplicates("delivery_month").futcode
    return raw[raw.futcode.isin(keep)].copy(), int(counts.futcode.nunique() - len(keep))


def restrict_deliveries(raw, first_delivery="", last_delivery=""):
    """Keep delivery months in ``[first_delivery, last_delivery]`` (blank = open)."""
    mask = pd.Series(True, index=raw.index)
    if first_delivery:
        mask &= raw.delivery_month >= pd.Period(first_delivery, freq="M")
    if last_delivery:
        mask &= raw.delivery_month <= pd.Period(last_delivery, freq="M")
    return raw[mask].copy()


def clean_series(raw, series_row):
    """Apply rules 1-7 to one pulled series. Returns the frame and a log dict."""
    zeros = raw.settlement.eq(0)
    raw = fill_last_trade_date(raw[~zeros])
    raw["delivery_month"], consistent = delivery_month(raw.contrdate, raw.lasttrddate)
    raw, inconsistent = drop_inconsistent_contracts(raw, consistent)
    raw, rescaled, off_curve = fix_scale_errors(raw)
    raw, dropped = keep_one_code_per_contract(raw)
    raw = restrict_deliveries(raw, series_row.first_delivery, series_row.last_delivery)
    raw["series_id"] = series_row.series_id
    log = {
        "series_id": series_row.series_id,
        "zero_settlements_dropped": int(zeros.sum()),
        "inconsistent_dropped": inconsistent,
        "rescaled": rescaled,
        "off_curve_dropped": off_curve,
        "codes_dropped": dropped,
        "lasttrddate_filled": int(raw.drop_duplicates("futcode").lasttrddate_filled.sum()),
    }
    return raw, log


def check_splice_windows(rows):
    """Splice windows of one commodity must be contiguous and not overlap."""
    rows = rows.sort_values("first_delivery")
    for previous, current in zip(rows.itertuples(), rows.iloc[1:].itertuples()):
        if not previous.last_delivery or not current.first_delivery:
            raise ValueError(f"{current.commodity}: open-ended splice window")
        gap = pd.Period(current.first_delivery, "M") - pd.Period(previous.last_delivery, "M")
        if gap.n != 1:
            raise ValueError(f"{current.commodity}: splice windows must be adjacent months")


def clean_commodity(raws, series_rows):
    """Combine the cleaned ``use`` series of one commodity into one table."""
    if len(series_rows) > 1:
        check_splice_windows(series_rows)
    frames, logs = [], []
    for row in series_rows.itertuples(index=False):
        frame, log = clean_series(raws[row.series_id], row)
        frames.append(frame)
        logs.append(log)
    clean = pd.concat(frames, ignore_index=True)
    per_contract = clean.drop_duplicates("futcode")
    if per_contract.delivery_month.duplicated().any():
        raise ValueError("Two contracts for one delivery month after splicing")
    if clean.duplicated(["futcode", "date_"]).any():
        raise ValueError("Duplicate contract-date after cleaning")
    as_builder_reads = pd.to_datetime(
        clean.contrdate.astype(str).str.zfill(4), format="%m%y"
    ).dt.to_period("M")
    if not as_builder_reads.eq(clean.delivery_month).all():
        raise ValueError("build_futures_panel would misread a contract month")
    clean = clean.sort_values(["date_", "lasttrddate", "futcode"]).reset_index(drop=True)
    clean["delivery_month"] = clean["delivery_month"].astype(str)
    return clean[CLEAN_COLUMNS], logs


def rank_inversions(clean):
    """Contracts whose last trading day is not later than the previous delivery's.

    The panel ranks contracts by last trading day; that ranking equals the
    ranking by delivery month only if last trading days increase with
    delivery. Ties are counted too, because the panel then falls back on
    ``futcode``, which need not follow delivery.
    """
    contracts = clean.drop_duplicates("futcode").sort_values("delivery_month")
    return int(pd.to_datetime(contracts.lasttrddate).diff().dt.days.le(0).sum())


def coverage_row(commodity, ticker, clean, logs):
    """One line of the coverage table for a cleaned commodity."""
    months = pd.to_datetime(clean.date_).dt.to_period("M")
    span = pd.period_range(months.min(), months.max(), freq="M")
    return {
        "commodity": commodity,
        "ticker": ticker,
        "series": "/".join(log["series_id"] for log in logs),
        "first_month": str(months.min()),
        "last_month": str(months.max()),
        "months_in_span": len(span),
        "months_missing": len(span.difference(months.unique())),
        "contracts": clean.futcode.nunique(),
        "contract_months": len(clean),
        "zero_settlements_dropped": sum(log["zero_settlements_dropped"] for log in logs),
        "negative_settlements": int(clean.settlement.lt(0).sum()),
        "inconsistent_dropped": sum(log["inconsistent_dropped"] for log in logs),
        "rescaled": sum(log["rescaled"] for log in logs),
        "off_curve_dropped": sum(log["off_curve_dropped"] for log in logs),
        "codes_dropped": sum(log["codes_dropped"] for log in logs),
        "rank_inversions": rank_inversions(clean),
        "lasttrddate_filled": sum(log["lasttrddate_filled"] for log in logs),
    }


def main(raw_dir=RAW_DIR, clean_dir=DATASTREAM_CLEAN_DIR, coverage_file=COVERAGE_FILE):
    """Clean every commodity in the universe and write the coverage table."""
    series_map = load_series_map()
    use = series_map[series_map.role.eq("use")]
    clean_dir.mkdir(parents=True, exist_ok=True)
    coverage = []
    for commodity in pd.read_csv(UNIVERSE_FILE).itertuples(index=False):
        rows = use[use.ticker.eq(commodity.ticker)]
        if rows.empty:
            raise ValueError(f"No 'use' series for {commodity.commodity}")
        raws = {sid: pd.read_parquet(raw_path(sid, raw_dir)) for sid in rows.series_id}
        clean, logs = clean_commodity(raws, rows)
        clean.to_parquet(clean_path(commodity.ticker, clean_dir), index=False)
        coverage.append(coverage_row(commodity.commodity, commodity.ticker, clean, logs))
        print(f"{commodity.commodity}: {coverage[-1]['first_month']} to "
              f"{coverage[-1]['last_month']}, {len(clean):,} contract-months", flush=True)
    pd.DataFrame(coverage).to_csv(coverage_file, index=False)


def load_clean(ticker, clean_dir=DATASTREAM_CLEAN_DIR):
    """Read one commodity's clean contract-month table."""
    return pd.read_parquet(clean_path(ticker, clean_dir))


if __name__ == "__main__":
    main()
