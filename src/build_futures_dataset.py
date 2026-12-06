"""Build the futures panel, returns and signals for every commodity and month.

Runs the shared panel, return and signal builders on the clean Datastream files of
``clean_datastream_futures.py``:

* ``build_futures_panel``      -> month-end four-nearby panel (contracts that
  expire after t+2, ranked by last trading day);
* ``build_monthly_returns``    -> same-contract returns, labelled by formation
  month (the paper's Equation (1));
* ``calculate_basis``, ``calculate_momentum``, ``calculate_basis_momentum``
  -> B_t = F2/F1 - 1, M_t, and BM_t = prod(1+R1) - prod(1+R2) over 12 months;
  ``maturity_signals`` -> bm23 and bm34, basis-momentum between the second
  and third and the third and fourth nearby contracts (Table 4).

The files cover everything the clean data cover, through ``END_DATE`` of
``settings.py``; the replication exhibits restrict themselves to the paper's
sample. They are written to ``DATA_DIR/futures`` (see ``data_config``)
and every exhibit reads them (``load``), so all tables and figures use the
same panel, returns and signals.
"""

import numpy as np
import pandas as pd

from build_futures_panel import build_futures_panel
from build_futures_returns import build_monthly_returns
from build_futures_signals import (
    calculate_basis,
    calculate_basis_momentum,
    calculate_momentum,
    maturity_signals,
)
from data_config import (
    CLEAN_DIR,
    PANEL_FILE,
    RETURNS_FILE,
    SIGNALS_FILE,
    UNIVERSE_FILE,
    clean_path,
)

SIGNAL_COLUMNS = ["basis", "momentum", "basis_momentum"]
MATURITY_COLUMNS = ["bm23", "bm34"]
PERIOD_COLUMNS = ["month", "contract_month", "next_month"]


def panel_and_returns(raw, commodity, ticker):
    """The shared panel and same-contract returns for one commodity's clean file.

    A return whose start or end price is not positive is set to missing: a
    simple return is not defined there (Tables 4/5 applies the same rule).
    """
    panel = build_futures_panel(raw)
    panel["commodity"], panel["ticker"] = commodity, ticker
    returns = build_monthly_returns(raw, panel)
    bad = returns.settlement.le(0) | returns.next_settlement.le(0)
    returns.loc[bad, "monthly_return"] = np.nan
    # Drop the helper keys left by the merges inside build_monthly_returns.
    returns = returns.drop(columns=["month_matched", "month_date"], errors="ignore")
    return panel, returns


def signals_from_returns(returns):
    """Basis, momentum and basis-momentum, one row per commodity-month.

    An outer merge keeps a month even when a signal is missing (momentum needs
    12 months of history, so the first year of each commodity has none). The
    farther-maturity bm23 and bm34 are added on the same rows.
    """
    frames = [calculate_basis(returns), calculate_momentum(returns),
              calculate_basis_momentum(returns)]
    for frame in frames:
        frame["month"] = pd.PeriodIndex(frame.month, freq="M")
    signals = frames[0]
    for frame in frames[1:]:
        signals = signals.merge(frame, on=["commodity", "month"], how="outer",
                                validate="one_to_one")
    signals = signals.merge(maturity_signals(returns)[["commodity", "month", *MATURITY_COLUMNS]],
                            on=["commodity", "month"], how="left", validate="one_to_one")
    return signals[["commodity", "month", *SIGNAL_COLUMNS, *MATURITY_COLUMNS]].sort_values(
        ["commodity", "month"]).reset_index(drop=True)


def build_dataset(universe_file=UNIVERSE_FILE, clean_dir=CLEAN_DIR):
    """Panel, returns and signals for the 21-commodity universe."""
    panels, returns = [], []
    for row in pd.read_csv(universe_file).itertuples(index=False):
        path = clean_path(row.ticker, clean_dir)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `doit futures_clean` (the pull needs WRDS credentials)."
            )
        panel, ret = panel_and_returns(pd.read_parquet(path), row.commodity, row.ticker)
        panels.append(panel)
        returns.append(ret)
    panel = pd.concat(panels, ignore_index=True)
    returns = pd.concat(returns, ignore_index=True)
    for frame in [panel, returns]:
        frame["month"] = pd.PeriodIndex(frame.month, freq="M")
        if frame.duplicated(["commodity", "month", "nearby_rank"]).any():
            raise ValueError("Non-unique commodity-month-nearby_rank")
    return panel, returns, signals_from_returns(returns)


def to_parquet(frame, path):
    """Write parquet, storing monthly periods as ``YYYY-MM`` strings."""
    frame = frame.copy()
    for column in frame:
        if isinstance(frame[column].dtype, pd.PeriodDtype):
            frame[column] = frame[column].astype(str)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def load(path):
    """Read a file written by ``to_parquet``, restoring the monthly periods."""
    frame = pd.read_parquet(path)
    for column in PERIOD_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.PeriodIndex(frame[column], freq="M")
    return frame


def main():
    """Build and save the three files, and print a short coverage summary."""
    panel, returns, signals = build_dataset()
    for frame, path in [(panel, PANEL_FILE), (returns, RETURNS_FILE), (signals, SIGNALS_FILE)]:
        to_parquet(frame, path)
        print(f"Saved {len(frame):,} rows to {path}")
    complete = signals.dropna(subset=SIGNAL_COLUMNS)
    print(f"{signals.commodity.nunique()} commodities, {panel.month.min()} to "
          f"{panel.month.max()}; {len(complete):,} commodity-months with all three signals")


if __name__ == "__main__":
    main()
