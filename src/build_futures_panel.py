"""Construct monthly four-nearby futures panels from WRDS data."""

import pandas as pd


def build_futures_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Select month-end prices and rank contracts expiring after t+2."""

    df = df.copy()
    df["date_"] = pd.to_datetime(df["date_"])
    df["lasttrddate"] = pd.to_datetime(df["lasttrddate"])
    df["month"] = df["date_"].dt.to_period("M")

    # Select one common observation date per commodity-month.
    month_end_dates = df.groupby("month")["date_"].transform("max")
    df = df[df["date_"] == month_end_dates].copy()

    # Paper's rule: expiration must be after month t+2.
    # Parse the contract month (MMYY format)
    df["contract_month"] = pd.to_datetime(
        df["contrdate"].astype(str).str.zfill(4),
        format="%m%y",
        errors="coerce"
    ).dt.to_period("M")

    # Boons and Prado (Section 2.1) roll out of a contract that expires in
    # month t+2, so a contract must expire after t+2. Energy contracts expire
    # in the month before delivery, so the delivery month alone is not enough.
    # The delivery month is checked too, because Datastream gives a few
    # contracts a last trading day after delivery (Gold Dec-2008).
    expiry_month = df["lasttrddate"].dt.to_period("M")
    df = df[
        (expiry_month > df["month"] + 2) & (df["contract_month"] > df["month"] + 2)
    ].copy()

    # Ensure contracts have not stopped trading
    df = df[df["lasttrddate"] >= df["date_"]].copy()


    # Rank eligible contracts by expiration.
    df = df.sort_values(["month", "lasttrddate", "futcode"])
    df["nearby_rank"] = df.groupby("month").cumcount() + 1

    # Retain the first four eligible contracts.
    df = df[df["nearby_rank"] <= 4].copy()

    assert not df.duplicated(["month", "nearby_rank"]).any()
    assert df.groupby("month")["date_"].nunique().eq(1).all()

    return df.reset_index(drop=True)
