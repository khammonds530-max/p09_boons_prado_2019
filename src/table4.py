"""Table 4 (IA.XI): basis-momentum between farther-maturity contracts.

Pure, auditable calculations. At formation month t, basis-momentum is measured
between adjacent nearby contracts (bm12, bm23, bm34, from the shared signals);
commodities are sorted into High4/Low4 on each, and the next-month outright
(R2, R3) and spreading (R2-R3, R3-R4) returns of the High4-minus-Low4
portfolios are recorded. Conditional rows keep only months in which a farther
sort overlaps little with the bm12 sort.

All rows are labelled by formation month. Sorts use information at t only. A
missing selected asset's outcome invalidates the portfolio-month; we never
replace it with the next best asset after observing outcomes.
"""

import pandas as pd

from analysis_config import OVERLAP_MODE
from portfolio_sorts import portfolio_mean, sort_members


def overlap_count(reference, alternative, mode="same_side"):
    """Count same-side agreement or unsigned overlap among the eight extremes."""
    if mode == "same_side":
        return sum(
            len(set(reference[side]) & set(alternative[side]))
            for side in ["High4", "Low4"]
        )
    if mode == "union":
        return len(
            set(reference["High4"] + reference["Low4"])
            & set(alternative["High4"] + alternative["Low4"])
        )
    raise ValueError(f"Unknown overlap convention: {mode}")


def table4_series(signals, returns):
    """Build the exact five row blocks and four columns in the supplied table."""
    wide = (
        returns.assign(month=pd.PeriodIndex(returns.month, freq="M"))
        .pivot(
            index=["commodity", "month"], columns="nearby_rank", values="monthly_return"
        )
        .reindex(columns=[1, 2, 3, 4])
    )
    outcomes = pd.DataFrame(
        {
            "R2": wide[2],
            "R2-R3": wide[2] - wide[3],
            "R3": wide[3],
            "R3-R4": wide[3] - wide[4],
        }
    ).reset_index()
    merged = signals.merge(
        outcomes, on=["commodity", "month"], how="left", validate="one_to_one"
    )
    records, memberships = [], []
    for month, group in merged.groupby("month"):
        # Common, formation-time signal universe for comparable maturity sorts.
        group = group.dropna(subset=["bm12", "bm23", "bm34"])
        sorts = {s: sort_members(group, s) for s in ["bm12", "bm23", "bm34"]}
        if sorts["bm12"] is None:
            continue
        for signal, columns in [
            ("bm12", ["R2", "R2-R3", "R3", "R3-R4"]),
            ("bm23", ["R2", "R2-R3"]),
            ("bm34", ["R3", "R3-R4"]),
        ]:
            members = sorts[signal]
            same = overlap_count(sorts["bm12"], members, "same_side")
            union = overlap_count(sorts["bm12"], members, "union")
            for side in ["High4", "Low4"]:
                memberships.extend(
                    {
                        "month": str(month),
                        "signal": signal,
                        "side": side,
                        "commodity": c,
                    }
                    for c in members[side]
                )
            for column in columns:
                values = group.set_index("commodity")[column]
                value = portfolio_mean(values, members["High4"]) - portfolio_mean(
                    values, members["Low4"]
                )
                base = {
                    "month": str(month),
                    "holding_month": str(month + 1),
                    "metric": column,
                    "value": value,
                    "eligible_commodities": len(group),
                    "overlap_same_side": same,
                    "overlap_union": union,
                }
                records.append(dict(**base, block=signal))
                if (
                    signal != "bm12"
                    and (same if OVERLAP_MODE == "same_side" else union) <= 3
                ):
                    records.append(dict(**base, block=f"{signal}|bm12"))
                if signal != "bm12" and union <= 3:
                    records.append(
                        dict(**base, block=f"{signal}|bm12_union_sensitivity")
                    )
    return pd.DataFrame(records), pd.DataFrame(memberships)
