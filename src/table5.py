"""Table 5 (IA.XV): basis-momentum returns decomposed into spot and roll.

Pure, auditable calculations. Each commodity's first-nearby return is split as
futures = spot + roll + spot x roll (``decomposition``), then the components
are averaged within the High4/Mid/Low4 portfolios (``table5_series``).

All rows are labelled by formation month: monthly_return at t is the
same-contract return t -> t+1, as in the shared futures dataset. Sorts use information
at t only. A missing selected asset's outcome invalidates the portfolio-month;
we never replace it with the next best asset after observing outcomes.
"""

import numpy as np
import pandas as pd

from analysis_config import IDENTITY_ATOL
from portfolio_sorts import portfolio_mean, sort_members


def decomposition(raw, panel, returns):
    """Trace the previously held first contract to the current roll-date price.

    The shared panel is post-roll (delivery and expiry both after t+2). The OLD
    contract is last month's selected first contract, not today's post-roll
    second contract. Verify that it left the panel because its delivery or
    expiry month is t+2 (energy contracts expire the month before delivery),
    then price old/new on the exact common formation date. No roll = 0;
    unobservable previous holdings or unmatched prices = missing, never zero.
    """
    panel = panel.copy()
    panel["month"] = pd.PeriodIndex(panel.month, freq="M")
    first = panel.loc[panel.nearby_rank.eq(1)].sort_values("month").copy()
    previous = first[["month", "futcode", "contract_month", "lasttrddate"]].copy()
    previous["month"] += 1
    previous = previous.rename(
        columns={
            "futcode": "old_futcode",
            "contract_month": "old_contract_month",
            "lasttrddate": "old_lasttrddate",
        }
    )
    first = first.merge(previous, on="month", how="left", validate="one_to_one")
    raw = raw.copy()
    raw["date_"] = pd.to_datetime(raw.date_)
    prices = raw[["futcode", "date_", "settlement"]].rename(
        columns={"futcode": "old_futcode", "settlement": "old_settlement"}
    )
    if prices.duplicated(["old_futcode", "date_"]).any():
        raise ValueError("Duplicate raw contract-date prices")
    first = first.merge(
        prices, on=["old_futcode", "date_"], how="left", validate="many_to_one"
    )
    known = first.old_futcode.notna()
    first["is_roll"] = known & first.futcode.ne(first.old_futcode)
    old_expiry_month = pd.to_datetime(first.old_lasttrddate).dt.to_period("M")
    expected = first.old_contract_month.eq(first.month + 2) | old_expiry_month.eq(
        first.month + 2
    )
    first["roll_status"] = np.select(
        [
            ~known,
            first.is_roll & ~expected,
            first.is_roll & first.old_settlement.isna(),
        ],
        ["no_previous_month", "unexpected_contract_change", "missing_old_price"],
        default="ok",
    )
    first["roll_return"] = np.nan
    first.loc[known & ~first.is_roll, "roll_return"] = 0.0
    valid_roll = (
        first.is_roll & expected & first.old_settlement.gt(0) & first.settlement.gt(0)
    )
    first.loc[valid_roll, "roll_return"] = (
        first.loc[valid_roll, "old_settlement"] / first.loc[valid_roll, "settlement"]
        - 1
    )
    ret = returns.loc[returns.nearby_rank.eq(1), ["month", "monthly_return"]].copy()
    ret["month"] = pd.PeriodIndex(ret.month, freq="M")
    first = first.merge(ret, on="month", validate="one_to_one")
    first["spot_return"] = (1 + first.monthly_return) / (1 + first.roll_return) - 1
    first["cross_term"] = first.spot_return * first.roll_return
    valid = first[["monthly_return", "roll_return", "spot_return"]].notna().all(axis=1)
    np.testing.assert_allclose(
        first.loc[valid, "monthly_return"],
        first.loc[valid, "spot_return"]
        + first.loc[valid, "roll_return"]
        + first.loc[valid, "cross_term"],
        atol=IDENTITY_ATOL,
        rtol=0,
    )
    return first[
        [
            "commodity",
            "month",
            "date_",
            "futcode",
            "old_futcode",
            "settlement",
            "old_settlement",
            "is_roll",
            "roll_status",
            "monthly_return",
            "roll_return",
            "spot_return",
            "cross_term",
        ]
    ]


def table5_series(signals, components):
    """Sort at t then average each commodity's futures, spot, roll and product."""
    cols = [
        "commodity",
        "month",
        "monthly_return",
        "spot_return",
        "roll_return",
        "cross_term",
    ]
    merged = signals.merge(
        components[cols], on=["commodity", "month"], how="left", validate="one_to_one"
    )
    records, memberships = [], []
    for month, group in merged.groupby("month"):
        # Basis and momentum benchmarks use the same known-signal universe.
        group = group.dropna(subset=["bm12", "basis", "momentum"])
        for signal in ["bm12", "basis", "momentum"]:
            members = sort_members(group, signal)
            if members is None or not members["Mid"]:
                continue
            for side, names in members.items():
                memberships.extend(
                    {
                        "month": str(month),
                        "signal": signal,
                        "side": side,
                        "commodity": c,
                    }
                    for c in names
                )
            values = group.set_index("commodity")
            # Keep all return components on exactly the same portfolio-months.
            complete = (
                values[["monthly_return", "spot_return", "roll_return", "cross_term"]]
                .apply(np.isfinite)
                .all(axis=1)
            )
            for metric, column in [
                ("futures", "monthly_return"),
                ("spot", "spot_return"),
                ("roll", "roll_return"),
                ("cross_term", "cross_term"),
            ]:
                means = {}
                for side, names in members.items():
                    means[side] = (
                        portfolio_mean(values[column], names)
                        if complete.all()
                        else np.nan
                    )
                means["High4-Low4"] = means["High4"] - means["Low4"]
                for side, value in means.items():
                    if signal != "bm12" and side != "High4-Low4":
                        continue
                    records.append(
                        {
                            "month": str(month),
                            "holding_month": str(month + 1),
                            "signal": signal,
                            "portfolio": side,
                            "metric": metric,
                            "value": value,
                            "eligible_commodities": len(group),
                        }
                    )
    return pd.DataFrame(records), pd.DataFrame(memberships)


