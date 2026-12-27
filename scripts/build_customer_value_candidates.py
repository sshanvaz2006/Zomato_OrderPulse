"""Build separate preliminary customer and order-value candidate tables."""

import argparse
from pathlib import Path

import pandas as pd

from orderpulse.data.customer_links import (
    add_fictional_customers,
    generate_linked_tickets,
)
from orderpulse.data.order_values import add_fictional_order_values


def main() -> None:
    """Build candidates in a new directory without replacing existing data."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New directory for candidate files; must not already exist.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError("Output directory already exists; refusing to overwrite")

    orders = pd.read_parquet("data/processed/orders_interim.parquet")
    restaurants = pd.read_parquet(
        "data/processed/restaurants_preliminary.parquet"
    )

    candidate = add_fictional_customers(orders, seed=42)
    candidate = add_fictional_order_values(candidate, restaurants, seed=42)
    tickets = generate_linked_tickets(candidate, expected_count=6000, seed=42)

    joined = tickets.merge(
        candidate[["ID", "customer_id"]],
        left_on="order_id",
        right_on="ID",
        how="left",
        validate="one_to_one",
        suffixes=("_ticket", "_order"),
    )

    if (
        joined["customer_id_order"].isna().any()
        or (joined["customer_id_ticket"] != joined["customer_id_order"]).any()
    ):
        raise ValueError("Ticket/customer link check failed")

    output_dir.mkdir(parents=True, exist_ok=False)
    orders_path = output_dir / "orders_customer_value_candidate.parquet"
    tickets_path = output_dir / "tickets_customer_linked_candidate.parquet"
    created: list[Path] = []

    try:
        for path, frame in ((orders_path, candidate), (tickets_path, tickets)):
            with path.open("xb") as handle:
                created.append(path)
                frame.to_parquet(handle, index=False)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        output_dir.rmdir()
        raise

    print("Candidate orders:", orders_path, "rows:", len(candidate))
    print("Candidate tickets:", tickets_path, "rows:", len(tickets))
    print("Fictional development data only; existing tables were not changed.")


if __name__ == "__main__":
    main()
