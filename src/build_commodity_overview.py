"""Build the commodity overview table for the Basis-Momentum project.

One row per commodity: exchange, first month, number of months with a
first-nearby return, and the mean nearby (R1) and spreading (R1 - R2) returns
in percent per month. Inputs are the returns of ``build_futures_dataset.py``;
the table covers the paper's sample, from each commodity's first month through
``PAPER_END_DATE`` of ``settings.py``.
"""

from pathlib import Path

import pandas as pd

from datastream_config import RETURNS_FILE
from settings import PAPER_END_DATE, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUTPUT_FILE = OUTPUT_DIR / "commodity_overview.csv"
SAMPLE_END = pd.Period(PAPER_END_DATE, freq="M")

EXCHANGE = {
    "Corn": "CBOT", "Wheat": "CBOT", "Oats": "CBOT", "Rough Rice": "CBOT",
    "Soybeans": "CBOT", "Soybean Meal": "CBOT", "Soybean Oil": "CBOT",
    "Feeder Cattle": "CME", "Live Cattle": "CME", "Lean Hogs": "CME", "Lumber": "CME",
    "Crude Oil": "NYMEX", "Gasoline": "NYMEX", "Heating Oil": "NYMEX",
    "Gold": "COMEX", "Silver": "COMEX", "Copper": "COMEX",
    "Coffee": "NYBOT/ICE", "Cocoa": "NYBOT/ICE", "Cotton": "NYBOT/ICE",
    "Orange Juice": "NYBOT/ICE",
}


def build_overview(returns, sample_end=SAMPLE_END):
    """Summarize first- and second-nearby returns by commodity up to ``sample_end``."""
    returns = returns.copy()
    returns["month"] = pd.PeriodIndex(returns.month, freq="M")
    returns = returns[returns.nearby_rank.isin([1, 2]) & returns.month.le(sample_end)]
    wide = returns.pivot(index=["commodity", "month"], columns="nearby_rank",
                         values="monthly_return").rename(
        columns={1: "nearby_return", 2: "second_return"}).reset_index()
    wide["spreading_return"] = wide.nearby_return - wide.second_return
    overview = wide.groupby("commodity").agg(
        sample_start=("month", "min"),
        observations=("nearby_return", "count"),
        mean_nearby_return=("nearby_return", "mean"),
        mean_spreading_return=("spreading_return", "mean"),
    ).reset_index()
    overview[["mean_nearby_return", "mean_spreading_return"]] *= 100
    overview.insert(1, "exchange", overview.commodity.map(EXCHANGE))
    return overview.rename(columns={
        "commodity": "Commodity",
        "exchange": "Exchange",
        "sample_start": "Sample Start",
        "observations": "Months",
        "mean_nearby_return": "Mean Nearby Return (%)",
        "mean_spreading_return": "Mean Spreading Return (%)",
    }).sort_values("Commodity").reset_index(drop=True)


def main():
    """Write the overview to ``OUTPUT_DIR/commodity_overview.csv``."""
    overview = build_overview(pd.read_parquet(RETURNS_FILE))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overview.to_csv(OUTPUT_FILE, index=False)
    print(overview.round(3).to_string(index=False))
    print(f"\nSaved to {OUTPUT_FILE} ({len(overview)} commodities, through {SAMPLE_END})")


if __name__ == "__main__":
    main()
