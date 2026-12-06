"""Refresh Basis-Momentum Monitor with one command: move END_DATE forward and rebuild.

    python src/refresh_monitor.py              # ask WRDS, update END_DATE, run doit
    python src/refresh_monitor.py --check      # only report what WRDS has
    python src/refresh_monitor.py --month 2026-06   # set the month by hand

The CME commodities come from Databento (current to the latest session) and the
ICE softs from WRDS Datastream, so each commodity is dated from its own source.

``END_DATE`` is a committed constant in ``src/settings.py`` (two people who
build the same commit must get the same bytes), so a refresh edits that one
line and leaves it for you to commit. The new ``END_DATE`` is the last month
that is complete for every commodity in the universe: a month counts as
complete for a commodity once WRDS has a settlement on or after the month's
last business day. If nothing new is available, nothing changes.

After editing ``settings.py`` the script runs ``doit``. Every task lists
``settings.py`` as a dependency, so the pull downloads the new window and all
tables, the dashboard inputs and the monitor are rebuilt.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_config import complete_month

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / "src" / "settings.py"
END_DATE_LINE = re.compile(
    r'^END_DATE = datetime\.strptime\("(\d{4}-\d{2}-\d{2})", "%Y-%m-%d"\)$', re.MULTILINE
)

LATEST_QUERY = """
SELECT MAX(p.date_) AS last_date
FROM tr_ds_fut.wrds_fut_contract AS p
JOIN tr_ds_fut.wrds_contract_info AS c ON p.futcode = c.futcode
WHERE c.contrname = %(contrname)s
  AND c.exchtickersymb = %(exchtickersymb)s
  AND c.isocurrcode = 'USD'
  AND p.settlement IS NOT NULL
"""


def common_complete_month(last_dates):
    """Latest month complete for every commodity in ``{commodity: last date}``."""
    return min(complete_month(date) for date in last_dates.values())


def current_end_month(text):
    """The month of the END_DATE line in the text of settings.py."""
    match = END_DATE_LINE.search(text)
    if match is None:
        raise ValueError("No END_DATE = datetime.strptime(...) line in settings.py")
    return pd.Period(match.group(1), freq="M")


def with_end_month(text, month):
    """settings.py text with END_DATE set to the last day of ``month``."""
    current_end_month(text)  # raises if the line is missing
    day = pd.Period(month, freq="M").to_timestamp(how="end").strftime("%Y-%m-%d")
    return END_DATE_LINE.sub(f'END_DATE = datetime.strptime("{day}", "%Y-%m-%d")', text, count=1)


def latest_dates_from_wrds():
    """Last settlement date on WRDS for each commodity's in-use series."""
    sys.path.insert(0, str(ROOT / "src"))
    from data_config import load_series_map
    from pull_datastream_futures import connect

    series = load_series_map()
    series = series.loc[series.role.eq("use")]
    db = connect()
    try:
        latest = {}
        for row in series.itertuples(index=False):
            frame = db.raw_sql(LATEST_QUERY, params={
                "contrname": row.contrname, "exchtickersymb": row.exchtickersymb,
            })
            date = pd.to_datetime(frame.last_date.iloc[0])
            # A spliced commodity is as current as its newest series.
            latest[row.commodity] = max(latest.get(row.commodity, date), date)
        return latest
    finally:
        db.close()


def latest_dates_from_databento():
    """Last available Databento date for each CME commodity (GLBX.MDP3 is current).

    Databento serves every listed contract up to the latest session, so a CME
    commodity is as current as the dataset itself.
    """
    sys.path.insert(0, str(ROOT / "src"))
    from data_config import load_series_map
    from pull_databento_futures import DATASET, client_from_env, databento_roots

    end = pd.Timestamp(client_from_env().metadata.get_dataset_range(dataset=DATASET)["end"])
    end = end.tz_localize(None) if end.tzinfo else end
    # The last session is only complete once its final settlement is out.
    last_session = (end - pd.Timedelta(days=1)).normalize()
    return {c: last_session for c in databento_roots(load_series_map()).commodity.unique()}


def latest_dates():
    """Each commodity's latest date from its source: Databento for CME, WRDS otherwise."""
    latest = latest_dates_from_wrds()
    latest.update(latest_dates_from_databento())
    return latest


def main(argv=None):
    """Find the newest complete month, update END_DATE and rebuild with doit."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report only; change nothing")
    parser.add_argument("--month", help="set END_DATE to this month (YYYY-MM) without WRDS")
    args = parser.parse_args(argv)

    text = SETTINGS_FILE.read_text()
    current = current_end_month(text)
    if args.month:
        target = pd.Period(args.month, freq="M")
    else:
        latest = latest_dates()
        for commodity, date in sorted(latest.items(), key=lambda item: item[1]):
            print(f"  {commodity:15} last settlement {date.date()}  complete through "
                  f"{complete_month(date)}")
        target = common_complete_month(latest)
    print(f"END_DATE now {current}; newest month complete for every commodity: {target}")

    if target <= current and not args.month:
        print("Already up to date. Nothing changed.")
        return 0
    if args.check:
        return 0

    SETTINGS_FILE.write_text(with_end_month(text, target))
    print(f"Set END_DATE to {target} in src/settings.py. Running doit...")
    # Run doit with this interpreter's environment, so its `python` actions use it.
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    result = subprocess.run(["doit"], cwd=ROOT, env=env, check=False)
    if result.returncode != 0:
        print("doit failed; END_DATE was changed. Fix the error, or restore it with "
              "`git checkout src/settings.py`.")
        return result.returncode
    from analysis_config import EXTENSION_DIR

    print((EXTENSION_DIR / "results.md").read_text())
    print(f'Done. Commit the new edition:\n  git add src/settings.py && '
          f'git commit -m "Refresh data through {target}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
