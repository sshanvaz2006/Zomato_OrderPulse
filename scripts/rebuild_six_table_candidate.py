"""Rebuild a local fictional six-table candidate from a separately supplied CSV."""

import argparse
from pathlib import Path

import pandas as pd

from orderpulse.data.candidate_links import link_candidate_tables
from orderpulse.data.cleaning import clean_orders
from orderpulse.data.coordinates import clean_coordinates
from orderpulse.data.customer_links import (
    add_fictional_customers,
    generate_linked_tickets,
)
from orderpulse.data.enrich import generate_prep_logs
from orderpulse.data.kitchen_notes import add_synthetic_kitchen_notes
from orderpulse.data.labels import add_labels
from orderpulse.data.order_id_mapping import build_candidate_order_id_mapping
from orderpulse.data.order_id_mapping_extension import extend_candidate_mapping
from orderpulse.data.order_values import add_fictional_order_values
from orderpulse.data.restaurant_keys import add_restaurant_key
from orderpulse.data.restaurants import generate_restaurants
from orderpulse.data.rider_pings import generate_rider_pings
from orderpulse.data.timestamps import add_timestamps
from orderpulse.data.zones import add_zone_key
from orderpulse.features.distance import add_distance_feature
from orderpulse.features.eta import add_promised_eta
from orderpulse.features.rolling import add_kitchen_load
from orderpulse.features.temporal import add_temporal_features
from orderpulse.features.zone_rolling import add_zone_order_count
from scripts.build_local_six_table_candidate import write_bundle
from scripts.demo_fictional_corpus import load_fictional_artifacts


def build_interim(raw: pd.DataFrame) -> pd.DataFrame:
    """Mirror the current interim build without writing an intermediate file."""
    orders = clean_orders(raw)
    orders, _summary = clean_coordinates(orders)
    orders = add_timestamps(orders)
    orders = add_restaurant_key(orders)
    orders = add_zone_key(orders)
    orders = add_distance_feature(orders)
    orders = add_promised_eta(orders)
    orders = add_labels(orders)
    orders = add_temporal_features(orders)
    orders = add_kitchen_load(orders)
    orders = add_zone_order_count(orders)

    # The original interim script writes without its index, then other
    # generators reload it. Reset here to reproduce that behaviour.
    return orders.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    """Read a source CSV and write a new local candidate directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw",
        default="data/raw/orders_base.csv",
        help="Separately obtained source CSV; it will only be read.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New output directory; must not already exist.",
    )
    parser.add_argument(
        "--expected-tickets",
        type=int,
        default=6000,
    )
    args = parser.parse_args(argv)

    raw_path = Path(args.raw)
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError("Output directory already exists")
    if args.expected_tickets < 1:
        raise ValueError("Expected ticket count must be positive")
    if not raw_path.is_file():
        raise FileNotFoundError("Source CSV was not found")

    print("Reading the separately supplied source CSV...")
    raw = pd.read_csv(raw_path)
    interim = build_interim(raw)

    print("Generating fictional supporting data...")
    restaurants = generate_restaurants(interim, seed=42)
    prep = generate_prep_logs(interim, seed=42)
    prep = add_synthetic_kitchen_notes(prep, seed=42)
    pings, _ping_summary = generate_rider_pings(interim, seed=42)

    if pings.empty:
        raise ValueError("No eligible orders produced fictional pings")

    orders = add_fictional_customers(interim, seed=42)
    orders = add_fictional_order_values(orders, restaurants, seed=42)
    tickets = generate_linked_tickets(
        orders,
        expected_count=args.expected_tickets,
        seed=42,
    )

    mapping = build_candidate_order_id_mapping(orders)
    mapping = extend_candidate_mapping(orders, mapping)

    if (
        restaurants["restaurant_key"].isna().any()
        or restaurants["restaurant_key"].duplicated().any()
        or not orders["restaurant_key"].isin(restaurants["restaurant_key"]).all()
    ):
        raise ValueError("Restaurant links are invalid")

    linked = link_candidate_tables(orders, prep, pings, tickets, mapping)

    # These are the bundled fictional clauses, not mentor policies.
    load_fictional_artifacts(Path.cwd())
    policy = pd.read_parquet(
        "data/processed/policy_clauses_fictional_embedded.parquet"
    )

    tables = {
        "orders": linked["orders"],
        "restaurants": restaurants,
        "prep_logs": linked["prep_logs"],
        "rider_pings": linked["rider_pings"],
        "support_tickets": linked["support_tickets"],
        "policy_clauses": policy,
    }

    write_bundle(output_dir, tables, mapping)

    print("\nCreated local candidate bundle:", output_dir)
    for name, frame in tables.items():
        print(f"  {name}: {len(frame):,} rows")
    print("The script read the source CSV and did not write to it.")
    print("Fictional/synthetic development data; PRD gaps remain.")
    print("Do not redistribute derived data until source terms are clarified.")


if __name__ == "__main__":
    main()
