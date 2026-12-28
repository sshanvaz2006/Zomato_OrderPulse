"""Extend a frozen fictional order-ID mapping using source dates."""

import pandas as pd


def extend_candidate_mapping(
    orders: pd.DataFrame,
    existing_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Add date-only IDs without changing existing candidate IDs.

    IDs remain fictional. A source date does not supply a placement time.
    The existing mapping must be retained to avoid renumbering prior IDs.
    """
    if not orders.columns.is_unique or not existing_mapping.columns.is_unique:
        raise ValueError("Input columns must be unique")

    order_columns = {"ID", "Order_Date", "order_placed_at"}
    mapping_columns = {"source_order_id", "candidate_order_id", "mapping_status"}

    if not order_columns.issubset(orders.columns):
        raise ValueError("Orders are missing required columns")
    if not mapping_columns.issubset(existing_mapping.columns):
        raise ValueError("Mapping is missing required columns")
    if not isinstance(orders["order_placed_at"].dtype, pd.DatetimeTZDtype):
        raise TypeError("Placement timestamps must be timezone-aware")

    source = orders.loc[:, ["ID", "Order_Date", "order_placed_at"]].copy()
    source["ID"] = source["ID"].astype("string")

    result = existing_mapping.copy().reset_index(drop=True)
    result["source_order_id"] = result["source_order_id"].astype("string")
    result["candidate_order_id"] = result["candidate_order_id"].astype("string")
    result["mapping_status"] = result["mapping_status"].astype("string")

    order_ids = source["ID"]
    mapping_ids = result["source_order_id"]

    if (
        order_ids.isna().any()
        or order_ids.str.strip().eq("").any()
        or order_ids.duplicated().any()
        or mapping_ids.isna().any()
        or mapping_ids.str.strip().eq("").any()
        or mapping_ids.duplicated().any()
        or set(order_ids) != set(mapping_ids)
    ):
        raise ValueError("Orders and mapping need matching unique source IDs")

    work = result.loc[
        :, ["source_order_id", "candidate_order_id", "mapping_status"]
    ].merge(
        source,
        left_on="source_order_id",
        right_on="ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    source_date = pd.to_datetime(work["Order_Date"], errors="coerce").dt.strftime(
        "%Y%m%d"
    )
    placement_date = (
        work["order_placed_at"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.strftime("%Y%m%d")
    )

    comparable = source_date.notna() & placement_date.notna()
    if (comparable & (source_date != placement_date)).any():
        raise ValueError("Source date and placement date disagree")

    existing = work["candidate_order_id"].astype("string")
    statuses = work["mapping_status"].astype("string")
    mapped = existing.notna()

    allowed = {"MAPPED", "MAPPED_SOURCE_DATE_ONLY", "MISSING_PLACEMENT_TIME"}
    if statuses.isna().any() or not statuses.isin(allowed).all():
        raise ValueError("Unexpected mapping status")
    if (mapped & statuses.eq("MISSING_PLACEMENT_TIME")).any():
        raise ValueError("Mapped rows cannot have a missing-time status")
    if ((~mapped) & ~statuses.eq("MISSING_PLACEMENT_TIME")).any():
        raise ValueError("Unmapped rows must have a missing-time status")
    if ((~mapped) & work["order_placed_at"].notna()).any():
        raise ValueError("An unmapped row has a placement timestamp")
    if existing[mapped].duplicated().any():
        raise ValueError("Existing candidate IDs must be unique")

    parts = existing.str.extract(r"^ZMT-SIM-(\d{8})-(\d{6})$")
    occupied = parts.loc[mapped]

    if occupied.isna().any().any():
        raise ValueError("Unexpected existing candidate ID format")
    if source_date.loc[mapped].isna().any() or (
        occupied[0] != source_date.loc[mapped]
    ).any():
        raise ValueError("Existing candidate ID does not match source date")

    occupied_numbers = pd.to_numeric(occupied[1], errors="raise").astype("int64")
    if (occupied_numbers < 1).any():
        raise ValueError("Existing sequence numbers must be positive")

    max_by_date = occupied_numbers.groupby(occupied[0]).max()

    pending = work.loc[(~mapped) & source_date.notna(), ["source_order_id"]].copy()
    pending["date_code"] = source_date.loc[pending.index]
    pending = pending.sort_values(["date_code", "source_order_id"], kind="stable")

    sequence = (
        pending.groupby("date_code").cumcount()
        + 1
        + pending["date_code"].map(max_by_date).fillna(0).astype("int64")
    )

    if (sequence > 999999).any():
        raise ValueError("More than six digits required for a date")

    new_ids = (
        "ZMT-SIM-"
        + pending["date_code"]
        + "-"
        + sequence.astype("string").str.zfill(6)
    )

    extended = existing.copy()
    extended.loc[pending.index] = new_ids

    if not extended.loc[mapped].equals(existing.loc[mapped]):
        raise ValueError("An existing candidate ID changed")
    if extended.dropna().duplicated().any():
        raise ValueError("Extended candidate IDs must be unique")

    result["candidate_order_id"] = extended
    result.loc[pending.index, "mapping_status"] = "MAPPED_SOURCE_DATE_ONLY"
    return result
