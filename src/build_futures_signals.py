"""Futures signals for the basis-momentum replication: the one implementation.

Every exhibit uses these functions, so basis, momentum and basis-momentum are
computed the same way everywhere:

* ``calculate_basis``: B_t = F2/F1 - 1 from first- and second-nearby prices;
* ``maturity_signals``: 12-month trailing compounded returns of each nearby
  contract, giving momentum M_t (first nearby) and basis-momentum between
  adjacent maturities, bm12 = BM_t, bm23 and bm34 (Table 4);
* ``calculate_momentum`` and ``calculate_basis_momentum``: M_t and BM_t on the
  rows where the inputs exist.

Rows are labelled by formation month t. The return stored at t-1 (from t-1 to
t) becomes known at t, so the window for t holds the returns stored at
t-12, ..., t-1. Windows are counted in calendar months: a missing month or a
missing return leaves the signal missing rather than reaching further back.
"""

import numpy as np
import pandas as pd

RANKS = [1, 2, 3, 4]


def calculate_basis(df):
    """Calculate basis using first- and second-nearby prices."""

    prices = df.pivot(
        index=["commodity", "month"],
        columns="nearby_rank",
        values="settlement",
    )

    # First- and second-nearby settlement prices
    first = prices[1]
    second = prices[2]

    # Basis = F2 / F1 - 1
    basis = (second / first - 1).where(
        (first > 0) & (second > 0)
    )

    result = basis.rename("basis").reset_index()

    return result


def maturity_signals(returns):
    """Compound 12 realized calendar months, then difference nearby momentums.

    One row per commodity and calendar month between its first and last
    observation, with ``momentum`` and ``bm12``, ``bm23``, ``bm34``.
    """
    frames = []
    for commodity, group in returns.groupby("commodity"):
        wide = group.assign(month=pd.PeriodIndex(group.month, freq="M")).pivot(
            index="month", columns="nearby_rank", values="monthly_return"
        )
        wide = wide.reindex(
            index=pd.period_range(wide.index.min(), wide.index.max(), freq="M"),
            columns=RANKS,
        )
        # At formation t, the return stored at t-1 has just become observable.
        momentum = (1 + wide.shift(1)).rolling(12, min_periods=12).apply(
            np.prod, raw=True
        ) - 1
        out = pd.DataFrame(index=wide.index)
        out["commodity"] = commodity
        out["momentum"] = momentum[1]
        for a, b in [(1, 2), (2, 3), (3, 4)]:
            out[f"bm{a}{b}"] = momentum[a] - momentum[b]
        out.index.name = "month"
        frames.append(out.reset_index())
    return pd.concat(frames, ignore_index=True)


def observed_rows(df, ranks):
    """Commodity-months that have a row for any of the given nearby ranks."""
    rows = df.loc[df.nearby_rank.isin(ranks), ["commodity", "month"]].drop_duplicates()
    return rows.assign(month=pd.PeriodIndex(rows.month, freq="M"))


def calculate_momentum(df):
    """M_t: 12 realized first-nearby returns, compounded (first-nearby rows)."""
    signals = maturity_signals(df)
    rows = observed_rows(df, [1])
    out = rows.merge(signals[["commodity", "month", "momentum"]],
                     on=["commodity", "month"], how="left", validate="one_to_one")
    return out.sort_values(["commodity", "month"]).reset_index(drop=True)


def calculate_basis_momentum(df):
    """BM_t: first- minus second-nearby trailing return (rows with either contract)."""
    signals = maturity_signals(df).rename(columns={"bm12": "basis_momentum"})
    rows = observed_rows(df, [1, 2])
    out = rows.merge(signals[["commodity", "month", "basis_momentum"]],
                     on=["commodity", "month"], how="left", validate="one_to_one")
    return out.sort_values(["commodity", "month"]).reset_index(drop=True)
