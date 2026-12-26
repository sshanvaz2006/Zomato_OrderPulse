"""Generate provisional fictional rider pings from interim orders."""

from pathlib import Path

import pandas as pd

from orderpulse.data.rider_pings import generate_rider_pings


def main() -> None:
    """Generate a local synthetic table without overwriting an output."""
    source = Path("data/processed/orders_interim.parquet")
    output = Path("data/processed/rider_pings_synthetic.parquet")

    if not source.is_file():
        raise FileNotFoundError("Interim orders file was not found")

    if output.exists():
        raise FileExistsError(
            "Rider-ping file already exists; refusing to overwrite it"
        )

    orders = pd.read_parquet(source)
    pings, summary = generate_rider_pings(orders, seed=42)

    if pings.empty:
        raise ValueError("No eligible orders produced rider pings")

    output.parent.mkdir(parents=True, exist_ok=True)
    handle = output.open("xb")

    try:
        with handle:
            pings.to_parquet(handle, index=False)
    except Exception:
        output.unlink(missing_ok=True)
        raise

    print("=== PROVISIONAL FICTIONAL RIDER PINGS ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("Saved:", output)
    print("Assumption: source duration starts at order placement; unverified.")
    print("These are synthetic paths, not real GPS or placement-time features.")


if __name__ == "__main__":
    main()
