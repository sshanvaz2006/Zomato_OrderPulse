"""Build a provisional, fictional order-ID mapping."""

import pandas as pd


def build_candidate_order_id_mapping(orders: pd.DataFrame) -> pd.DataFrame:
    """Map timestamped source orders to fictional API-shaped IDs.

    IDs are repeatable for the same set of rows, but adding rows may change
    existing assignments. This is not a persistent or production registry.
    Missing placement timestamps remain unmapped.
    """
    if not orders.columns.is_unique:
        raise ValueError("Order columns must be unique")

    if not {"ID", "order_placed_at"}.issubset(orders.columns):
        raise ValueError("Orders require ID and order_placed_at")

    ids = orders["ID"].astype("string").reset_index(drop=True)
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("Source order IDs must be non-missing and unique")

    timestamps = orders["order_placed_at"].reset_index(drop=True)
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        raise TypeError("Placement timestamps must be timezone-aware")

    mapping = pd.DataFrame(
        {
            "source_order_id": ids,
            "candidate_order_id": pd.Series(pd.NA, index=ids.index, dtype="string"),
            "mapping_status": pd.Series(
                "MISSING_PLACEMENT_TIME",
                index=ids.index,
                dtype="string",
            ),
        }
    )

    dates = timestamps.dt.tz_convert("Asia/Kolkata").dt.strftime("%Y%m%d")
    eligible = mapping.loc[dates.notna(), ["source_order_id"]].copy()
    eligible["date_code"] = dates.loc[dates.notna()]
    eligible = eligible.sort_values(["date_code", "source_order_id"], kind="stable")

    sequence = eligible.groupby("date_code").cumcount() + 1
    if (sequence > 999999).any():
        raise ValueError("More than six digits required for a date")

    candidate_ids = (
        "ZMT-SIM-"
        + eligible["date_code"]
        + "-"
        + sequence.astype("string").str.zfill(6)
    )

    mapping.loc[eligible.index, "candidate_order_id"] = candidate_ids
    mapping.loc[eligible.index, "mapping_status"] = "MAPPED"
    return mapping
