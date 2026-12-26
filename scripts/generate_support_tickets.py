"""Generate a local fictional support-ticket table."""

from pathlib import Path

import pandas as pd

from orderpulse.data.support_tickets import generate_support_tickets


def main() -> None:
    """Generate synthetic tickets without overwriting an existing file."""
    source = Path("data/processed/orders_interim.parquet")
    output = Path("data/processed/support_tickets_synthetic.parquet")

    if not source.is_file():
        raise FileNotFoundError("Interim orders file was not found")

    if output.exists():
        raise FileExistsError(
            "Synthetic ticket file already exists; refusing to overwrite it"
        )

    orders = pd.read_parquet(source)
    tickets = generate_support_tickets(
        orders,
        expected_count=6000,
        seed=42,
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents overwriting an existing output.
    handle = output.open("xb")
    success = False

    try:
        with handle:
            tickets.to_parquet(handle, index=False)
        success = True
    finally:
        if not success:
            output.unlink(missing_ok=True)

    print("=== FICTIONAL SUPPORT-TICKET TABLE ===")
    print("Source order rows:", len(orders))
    print("Synthetic tickets generated:", len(tickets))
    print("Unique ticket IDs:", tickets["ticket_id"].nunique())
    print("Unique linked source-order IDs:", tickets["order_id"].nunique())
    print(f"Synthetic CSAT missing: {tickets['csat'].isna().mean():.1%}")
    print("\nSynthetic intent counts:")
    print(tickets["intent"].value_counts().to_string())
    print("\nSaved locally:", output)
    print("Customer IDs, messages, outcomes and CSAT are fictional.")
    print("Ticket times are not verified delivery times.")
    print("All simulated credit amounts are zero; no action was executed.")
    print("The input orders file was not changed.")


if __name__ == "__main__":
    main()
