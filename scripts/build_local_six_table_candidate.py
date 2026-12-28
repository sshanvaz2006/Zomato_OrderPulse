"""Package six local preliminary tables without modifying source files."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from orderpulse.data.candidate_links import link_candidate_tables
from scripts.demo_fictional_corpus import load_fictional_artifacts

TABLE_FILES = {
    "orders": "orders_candidate.parquet",
    "restaurants": "restaurants_candidate.parquet",
    "prep_logs": "prep_logs_candidate.parquet",
    "rider_pings": "rider_pings_candidate.parquet",
    "support_tickets": "support_tickets_candidate.parquet",
    "policy_clauses": "fictional_policy_clauses.parquet",
}


def write_bundle(
    output_dir: Path,
    tables: dict[str, pd.DataFrame],
    mapping: pd.DataFrame,
) -> None:
    """Write and metadata-check a new local bundle, never overwriting one."""
    if set(tables) != set(TABLE_FILES):
        raise ValueError("Exactly the six candidate tables are required")
    if output_dir.exists():
        raise FileExistsError("Output directory already exists")
    if any(not frame.columns.is_unique for frame in tables.values()):
        raise ValueError("Table columns must be unique")

    output_dir.mkdir(parents=True, exist_ok=False)
    created: list[Path] = []

    def write_parquet(path: Path, frame: pd.DataFrame) -> None:
        """Write one new file and check its row count and columns."""
        with path.open("xb") as handle:
            created.append(path)
            frame.to_parquet(handle, index=False)

        saved = pq.ParquetFile(path)
        if (
            saved.metadata.num_rows != len(frame)
            or saved.schema_arrow.names != list(frame.columns)
        ):
            raise ValueError(f"Parquet metadata check failed for {path.name}")

    try:
        for name, filename in TABLE_FILES.items():
            write_parquet(output_dir / filename, tables[name])

        mapping_path = output_dir / "order_id_mapping_candidate.parquet"
        write_parquet(mapping_path, mapping)

        orders = tables["orders"]
        manifest = {
            "status": "preliminary_local_candidate_not_prd_complete",
            "official_policies": False,
            "model_ready_for_decisions": False,
            "tables": {
                name: {"file": filename, "rows": len(tables[name])}
                for name, filename in TABLE_FILES.items()
            },
            "supporting_mapping": {
                "file": mapping_path.name,
                "rows": len(mapping),
            },
            "source_date_only_ids": int(
                (orders["id_mapping_status"] == "MAPPED_SOURCE_DATE_ONLY").sum()
            ),
            "missing_placement_times": int(orders["order_placed_at"].isna().sum()),
            "limitations": [
                "Policies and customer IDs are fictional.",
                "Order values and supporting records are synthetic.",
                "Source duration definition remains unverified.",
                "Source-date-only IDs do not supply placement times.",
                "The tables do not yet satisfy every PRD schema.",
                "Review source redistribution terms before sharing derived data.",
            ],
        }

        manifest_path = output_dir / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as handle:
            created.append(manifest_path)
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        output_dir.rmdir()
        raise


def main() -> None:
    """Load local candidates, validate links and package them separately."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New local output directory; must not already exist.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError("Output directory already exists")

    orders = pd.read_parquet(
        "data/processed/orders_customer_value_candidate.parquet"
    )
    restaurants = pd.read_parquet(
        "data/processed/restaurants_preliminary.parquet"
    )
    prep = pd.read_parquet("data/processed/prep_logs.parquet")
    pings = pd.read_parquet("data/processed/rider_pings_synthetic.parquet")
    tickets = pd.read_parquet(
        "data/processed/tickets_customer_linked_candidate.parquet"
    )
    mapping = pd.read_parquet(
        "data/processed/order_id_mapping_extended_candidate.parquet"
    )

    if (
        "restaurant_key" not in restaurants.columns
        or restaurants["restaurant_key"].isna().any()
        or restaurants["restaurant_key"].duplicated().any()
        or not orders["restaurant_key"].isin(restaurants["restaurant_key"]).all()
    ):
        raise ValueError("Restaurant links are invalid")

    linked = link_candidate_tables(orders, prep, pings, tickets, mapping)

    # Check the fictional clause source, table, vectors and manifest align.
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

    print("Created local candidate bundle:", output_dir)
    for name, frame in tables.items():
        print(f"  {name}: {len(frame):,} rows")
    print("Supporting mapping and manifest were also saved.")
    print("Synthetic/fictional development data; not a complete PRD package.")
    print("Do not redistribute derived data until source terms are clarified.")


if __name__ == "__main__":
    main()
