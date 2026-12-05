"""Plot data and signal coverage for all 21 commodities.

Each row is a commodity; a grey square marks a month with futures data and a
blue square a month in which basis, momentum and basis-momentum are all
available. Inputs are the signals of ``build_futures_dataset.py``, which cover
every month of the clean data, through ``END_DATE`` of ``settings.py``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from datastream_config import SIGNALS_FILE
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUTPUT_FILE = OUTPUT_DIR / "futures_data_coverage.png"
SIGNALS = ["basis", "momentum", "basis_momentum"]


def plot_coverage(signals, output_file=OUTPUT_FILE):
    """Draw one row of monthly squares per commodity and save the figure."""
    df = signals.copy()
    df["month"] = pd.to_datetime(df.month.astype(str))
    df["complete"] = df[SIGNALS].notna().all(axis=1)
    commodities = sorted(df.commodity.unique())

    fig, ax = plt.subplots(figsize=(13, 9))
    for i, commodity in enumerate(commodities):
        subset = df[df.commodity.eq(commodity)]
        ax.scatter(subset.month, [i] * len(subset), color="lightgray", marker="s", s=14,
                   label="Futures data available" if i == 0 else None)
        complete = subset[subset.complete]
        ax.scatter(complete.month, [i] * len(complete), color="steelblue", marker="s", s=14,
                   label="All three signals available" if i == 0 else None)

    ax.set_yticks(range(len(commodities)))
    ax.set_yticklabels(commodities)
    ax.invert_yaxis()
    ax.set_xlabel("Year")
    ax.set_title(f"Futures data and signal coverage "
                 f"({df.month.min():%Y-%m} to {df.month.max():%Y-%m})")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Plot the coverage of the current signals file."""
    plot_coverage(pd.read_parquet(SIGNALS_FILE))
    print("Saved figure to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
