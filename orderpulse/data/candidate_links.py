"""Link provisional order-related tables using fictional candidate IDs."""

import pandas as pd


def link_candidate_tables(
    orders: pd.DataFrame,
    prep: pd.DataFrame,
    pings: pd.DataFrame,
    tickets: pd.DataFrame,
    mapping: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return linked copies without changing or saving input tables.

    Candidate IDs and customers are fictional. Missing placement times remain
    missing. This is not a complete PRD package or a production ID registry.
    """
    requirements = (
        ("orders", orders, {"ID", "Order_Date", "order_placed_at", "customer_id"}),
        ("prep", prep, {"source_order_id"}),
        ("pings", pings, {"order_id"}),
        ("tickets", tickets, {"order_id", "customer_id", "ticket_id"}),
        (
            "mapping",
            mapping,
            {"source_order_id", "candidate_order_id", "mapping_status"},
        ),
    )

    for name, frame, required in requirements:
        if not frame.columns.is_unique or not required.issubset(frame.columns):
            raise ValueError(f"{name} has missing or duplicate columns")

    if orders.empty:
        raise ValueError("Orders must not be empty")
    if not isinstance(orders["order_placed_at"].dtype, pd.DatetimeTZDtype):
        raise TypeError("Placement timestamps must be timezone-aware")
    if "order_id" in orders.columns or "id_mapping_status" in orders.columns:
        raise ValueError("Orders already contain candidate mapping columns")
    if "order_id" in prep.columns:
        raise ValueError("Prep logs already contain order_id")
    if "source_order_id" in pings.columns or "source_order_id" in tickets.columns:
        raise ValueError("Pings or tickets already contain source_order_id")

    source_ids = orders["ID"].astype("string")
    mapping_sources = mapping["source_order_id"].astype("string")
    candidate_ids = mapping["candidate_order_id"].astype("string")
    statuses = mapping["mapping_status"].astype("string")

    if (
        source_ids.isna().any()
        or source_ids.str.strip().eq("").any()
        or source_ids.duplicated().any()
        or mapping_sources.isna().any()
        or mapping_sources.duplicated().any()
        or set(source_ids) != set(mapping_sources)
    ):
        raise ValueError("Orders and mapping need matching unique source IDs")

    if (
        candidate_ids.isna().any()
        or candidate_ids.duplicated().any()
        or not candidate_ids.str.fullmatch(r"ZMT-SIM-\d{8}-\d{6}").all()
    ):
        raise ValueError("Candidate IDs must be unique and correctly formatted")

    if statuses.isna().any() or not statuses.isin(
        ["MAPPED", "MAPPED_SOURCE_DATE_ONLY"]
    ).all():
        raise ValueError("Every mapping needs a valid mapped status")

    id_lookup = pd.Series(
        candidate_ids.to_numpy(),
        index=mapping_sources.to_numpy(),
    )
    status_lookup = pd.Series(
        statuses.to_numpy(),
        index=mapping_sources.to_numpy(),
    )

    linked_orders = orders.copy()
    linked_orders["order_id"] = source_ids.map(id_lookup)
    linked_orders["id_mapping_status"] = source_ids.map(status_lookup)

    source_date = pd.to_datetime(
        linked_orders["Order_Date"], errors="coerce"
    ).dt.strftime("%Y%m%d")
    placement_date = (
        linked_orders["order_placed_at"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.strftime("%Y%m%d")
    )

    if source_date.isna().any() or (
        linked_orders["order_id"].str.slice(8, 16) != source_date
    ).any():
        raise ValueError("Candidate ID does not match source date")

    comparable = placement_date.notna()
    if (comparable & (placement_date != source_date)).any():
        raise ValueError("Placement date does not match source date")

    date_only = linked_orders["id_mapping_status"].eq("MAPPED_SOURCE_DATE_ONLY")
    if (date_only != linked_orders["order_placed_at"].isna()).any():
        raise ValueError("Mapping status does not match placement availability")

    prep_sources = prep["source_order_id"].astype("string")
    if (
        prep_sources.isna().any()
        or prep_sources.duplicated().any()
        or set(prep_sources) != set(source_ids)
    ):
        raise ValueError("Prep logs must contain one row per source order")

    linked_prep = prep.copy()
    linked_prep["order_id"] = prep_sources.map(id_lookup)

    linked_pings = pings.rename(columns={"order_id": "source_order_id"}).copy()
    linked_pings["order_id"] = (
        linked_pings["source_order_id"].astype("string").map(id_lookup)
    )

    linked_tickets = tickets.rename(columns={"order_id": "source_order_id"}).copy()
    linked_tickets["order_id"] = (
        linked_tickets["source_order_id"].astype("string").map(id_lookup)
    )

    if linked_pings["order_id"].isna().any() or linked_tickets["order_id"].isna().any():
        raise ValueError("A ping or ticket references an unknown order")

    if tickets["ticket_id"].isna().any() or tickets["ticket_id"].duplicated().any():
        raise ValueError("Ticket IDs must be non-missing and unique")

    customer_lookup = pd.Series(
        orders["customer_id"].to_numpy(),
        index=source_ids.to_numpy(),
    )
    expected_customer = (
        linked_tickets["source_order_id"].astype("string").map(customer_lookup)
    )
    actual_customer = linked_tickets["customer_id"].astype("string")

    if (
        expected_customer.isna().any()
        or actual_customer.isna().any()
        or (expected_customer.astype("string") != actual_customer).any()
    ):
        raise ValueError("Ticket customer does not match its order")

    return {
        "orders": linked_orders,
        "prep_logs": linked_prep,
        "rider_pings": linked_pings,
        "support_tickets": linked_tickets,
    }
