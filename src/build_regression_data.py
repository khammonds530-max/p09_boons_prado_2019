"""Build the commodity-month characteristic panel used by Tables 2 and 9.

Everything upstream is Kayla's code, unchanged:

* ``build_futures_panel``      -> month-end four-nearby panel (t+2 roll rule)
* ``build_monthly_returns``    -> same-contract returns, labelled by formation month
* ``calculate_basis``          -> B_t = F2/F1 - 1
* ``calculate_momentum``       -> M_t, 12 realized first-nearby returns
* ``calculate_basis_momentum`` -> BM_t = prod(1+R1) - prod(1+R2)

Inputs are the clean Datastream contract-month files written by
``clean_datastream_futures.py`` (one per commodity, spliced across series), so
no data is downloaded twice. This module only adds what
the paper's Table 2 needs on top of Kayla's signals:

* second-nearby momentum, M^T2_t = M_t - BM_t (exact, since both use the same
  12 consecutive realized months);
* the second slope B^T2_t = F3/F2 - 1 and the decomposition of Equations (6)-(7):
  Curv_t = sum_{s=t-11}^{t-1} (B^T2_s - B_s) and dSlope_t = B^T2_{t-12} - B_t;
* next-month nearby (R1) and spreading (R1 - R2) returns.

Rows are labelled by formation month t; ``holding_month`` = t + 1.
"""

import pandas as pd

from build_futures_dataset import panel_and_returns
from build_futures_signals import (
    calculate_basis,
    calculate_basis_momentum,
    calculate_momentum,
)
from datastream_config import clean_path
from regression_config import CLEAN_DIR, DATA_DIR, UNIVERSE_FILE


def kayla_returns_for_commodity(raw, commodity, ticker):
    """Kayla's returns for one commodity, built as in ``build_futures_dataset``."""
    _, returns = panel_and_returns(raw, commodity, ticker)
    return returns[
        ["commodity", "ticker", "month", "nearby_rank", "futcode", "settlement",
         "monthly_return"]
    ]


def load_kayla_returns(universe_file=UNIVERSE_FILE, clean_dir=CLEAN_DIR):
    """Concatenate Kayla's returns frame across the committed 21-commodity universe."""
    frames = []
    for row in pd.read_csv(universe_file).itertuples(index=False):
        path = clean_path(row.ticker, clean_dir)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `doit futures_clean` (the pull needs WRDS credentials)."
            )
        frames.append(kayla_returns_for_commodity(pd.read_parquet(path), row.commodity, row.ticker))
    returns = pd.concat(frames, ignore_index=True)
    returns["month"] = pd.PeriodIndex(returns.month, freq="M")
    if returns.duplicated(["commodity", "month", "nearby_rank"]).any():
        raise ValueError("Non-unique commodity-month-nearby_rank in Kayla returns")
    return returns


def second_slope(returns):
    """B^T2_t = F3/F2 - 1, the slope between the second and third nearby contracts."""
    prices = returns.pivot(
        index=["commodity", "month"], columns="nearby_rank", values="settlement"
    ).reindex(columns=[1, 2, 3, 4])
    f2, f3 = prices[2], prices[3]
    return (f3 / f2 - 1).where((f2 > 0) & (f3 > 0)).rename("basis_t2").reset_index()


def curvature_and_slope_change(slopes):
    """Equations (6)-(7) on a full calendar, so missing months are never bridged.

    ``slopes`` has columns commodity, month (Period), basis, basis_t2.
    """
    frames = []
    for commodity, group in slopes.groupby("commodity"):
        g = group.set_index("month")[["basis", "basis_t2"]].sort_index()
        g = g.reindex(pd.period_range(g.index.min(), g.index.max(), freq="M"))
        spread = (g.basis_t2 - g.basis).shift(1)  # s = t-1, ..., t-11
        out = pd.DataFrame(index=g.index)
        out["curv"] = spread.rolling(11, min_periods=11).sum()
        out["dslope"] = g.basis_t2.shift(12) - g.basis
        out["commodity"] = commodity
        out.index.name = "month"
        frames.append(out.reset_index())
    return pd.concat(frames, ignore_index=True)


def next_month_returns(returns):
    """Nearby R1 and spreading R1-R2 returns from t to t+1, labelled by t."""
    wide = returns.pivot(
        index=["commodity", "month"], columns="nearby_rank", values="monthly_return"
    ).reindex(columns=[1, 2, 3, 4])
    out = pd.DataFrame({"ret_nb": wide[1], "ret_spr": wide[1] - wide[2]})
    return out.reset_index()


def build_characteristics(returns):
    """Merge Kayla's signals with the Table 2 additions and next-month returns."""
    basis = calculate_basis(returns)
    momentum = calculate_momentum(returns)
    basis_momentum = calculate_basis_momentum(returns)
    for frame in [basis, momentum, basis_momentum]:
        frame["month"] = pd.PeriodIndex(frame.month, freq="M")
    signals = (
        basis.merge(momentum, on=["commodity", "month"], how="outer", validate="one_to_one")
        .merge(basis_momentum, on=["commodity", "month"], how="outer", validate="one_to_one")
        .merge(second_slope(returns), on=["commodity", "month"], how="left", validate="one_to_one")
    )
    signals["momentum_t2"] = signals.momentum - signals.basis_momentum
    signals = signals.merge(
        curvature_and_slope_change(signals[["commodity", "month", "basis", "basis_t2"]]),
        on=["commodity", "month"], how="left", validate="one_to_one",
    ).merge(next_month_returns(returns), on=["commodity", "month"], how="left",
            validate="one_to_one")
    signals["holding_month"] = signals.month + 1
    columns = ["commodity", "month", "holding_month", "basis", "momentum",
               "basis_momentum", "momentum_t2", "basis_t2", "curv", "dslope",
               "ret_nb", "ret_spr"]
    return signals[columns].sort_values(["commodity", "month"]).reset_index(drop=True)


def save(characteristics, returns, data_dir=DATA_DIR):
    """Write parquet with periods stored as YYYY-MM strings (Part 4 convention)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [("characteristics", characteristics), ("kayla_returns", returns)]:
        frame = frame.copy()
        for column in frame:
            if isinstance(frame[column].dtype, pd.PeriodDtype):
                frame[column] = frame[column].astype(str)
        frame.to_parquet(data_dir / f"{name}.parquet", index=False)


def main():
    """Build and cache the characteristic panel."""
    returns = load_kayla_returns()
    characteristics = build_characteristics(returns)
    save(characteristics, returns)
    print(characteristics.drop(columns=["commodity"]).describe().T.to_string())
    return characteristics


if __name__ == "__main__":
    main()
