"""Monthly commodity factor returns for the Table 9 spanning tests.

Factors (all equal-weighted, rebalanced monthly; labelled by holding month):

* ``bm_nb`` / ``bm_spr``: nearby / spreading High4-minus-Low4 return, BM sort
* ``basis_nb``:           nearby High4-minus-Low4 return, basis sort
* ``basis_spr_high4``:    spreading return of the High4 basis portfolio
* ``basis_spr_low4``:     spreading return of the Low4 basis portfolio
* ``mom_nb``:             nearby High4-minus-Low4 return, momentum sort
* ``avg_nb``:             equal-weighted nearby return of all commodities

The portfolio rules are the shared ones (``table4_table5``): fixed High4/Mid/Low4 sorts
on information at t, alphabetical tie-breaks, a common signal universe, and a
portfolio-month is missing if any preselected member's outcome is missing (no
reweighting after observing outcomes). Reusing them keeps these factors equal
to the High4-Low4 series in the Table 5 in every common month except where
the shared and the Table 4/5 signal availability differ (see ``cross_checks.csv``).
"""

import numpy as np
import pandas as pd

from analysis_config import N_EXTREME
from portfolio_sorts import portfolio_mean, sort_members

SIGNALS = {"basis_momentum": "bm", "basis": "basis", "momentum": "mom"}
FACTORS = ["bm_nb", "bm_spr", "basis_nb", "basis_spr_high4", "basis_spr_low4",
           "mom_nb", "avg_nb"]


def factor_returns(characteristics, n=N_EXTREME):
    """Return (monthly factor frame, membership frame) from the characteristic panel."""
    records, memberships = [], []
    for month, group in characteristics.groupby("month"):
        universe = group.dropna(subset=list(SIGNALS))
        values = group.set_index("commodity")
        row = {"month": month, "holding_month": month + 1,
               "n_sort_universe": len(universe)}
        # Market factor: every commodity with an observable next-month return.
        row["avg_nb"] = values.ret_nb.mean() if values.ret_nb.notna().any() else np.nan
        sorts = {signal: sort_members(universe, signal, n) for signal in SIGNALS}
        if any(members is None for members in sorts.values()):
            continue
        for signal, prefix in SIGNALS.items():
            members = sorts[signal]
            for side in ["High4", "Low4"]:
                memberships.extend(
                    {"month": month, "signal": signal, "side": side, "commodity": c}
                    for c in members[side]
                )
            hi_nb = portfolio_mean(values.ret_nb, members["High4"])
            lo_nb = portfolio_mean(values.ret_nb, members["Low4"])
            hi_spr = portfolio_mean(values.ret_spr, members["High4"])
            lo_spr = portfolio_mean(values.ret_spr, members["Low4"])
            row[f"{prefix}_nb"] = hi_nb - lo_nb
            if prefix == "bm":
                row["bm_spr"] = hi_spr - lo_spr
            if prefix == "basis":
                row["basis_spr_high4"] = hi_spr
                row["basis_spr_low4"] = lo_spr
        records.append(row)
    factors = pd.DataFrame(records)
    columns = ["month", "holding_month", "n_sort_universe", *FACTORS]
    return factors.reindex(columns=columns), pd.DataFrame(memberships)
