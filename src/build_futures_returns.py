"""Same-contract monthly futures returns, and the next-month returns the exhibits predict."""

import pandas as pd


def build_monthly_returns(raw, panel):
    """Match selected contracts to their next-month settlement prices."""
    raw = raw.copy()
    raw["date_"] = pd.to_datetime(raw["date_"])
    raw["month"] = raw["date_"].dt.to_period("M")

    # Last available settlement for each contract in each month
    monthly_prices = (
        raw.sort_values("date_")
        .groupby(["futcode", "month"], as_index=False)
        .tail(1)
        [["futcode", "month", "settlement"]]
        .rename(columns={"settlement": "next_settlement"})
    )

    panel = panel.copy()
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    panel["next_month"] = panel["month"] + 1

    # Match by exact contract, not nearby rank
    result = panel.merge(
        monthly_prices,
        left_on=["futcode", "next_month"],
        right_on=["futcode", "month"],
        how="left",
        suffixes=("", "_matched"),
        validate="many_to_one",
    )

    # Identify the final trading date for each commodity-month
    month_end_dates = raw.groupby("month")["date_"].max()

    # Identify the actual date of each matched contract price
    contract_end_dates = (
        raw.groupby(["futcode", "month"])["date_"]
        .max()
        .rename("next_price_date")
        .reset_index()
    )

    result = result.merge(
        contract_end_dates,
        left_on=["futcode", "next_month"],
        right_on=["futcode", "month"],
        how="left",
        suffixes=("", "_date"),
        validate="many_to_one",
    )

    result["expected_next_date"] = result["next_month"].map(
        month_end_dates
    )

    # Only calculate returns when both prices represent month-end
    valid_next_price = (
        result["next_price_date"] == result["expected_next_date"]
    )

    result["monthly_return"] = (
        result["next_settlement"] / result["settlement"] - 1
    ).where(valid_next_price)

    return result


def next_month_returns(returns):
    """Nearby (R1) and spreading (R1 - R2) returns from t to t+1, labelled by t."""
    wide = returns.pivot(
        index=["commodity", "month"], columns="nearby_rank", values="monthly_return"
    ).reindex(columns=[1, 2, 3, 4])
    out = pd.DataFrame({"ret_nb": wide[1], "ret_spr": wide[1] - wide[2]})
    return out.reset_index()
