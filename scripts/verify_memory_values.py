"""Check that memory optimisation preserves interim dataset values."""

from pathlib import Path

import pandas as pd

from orderpulse.data.memory import optimise_memory


def main() -> None:
    """Compare every column before and after memory optimisation."""
    data_path = Path("data/processed/orders_interim.parquet")

    if not data_path.exists():
        print(f"Interim dataset not found: {data_path}")
        return

    original = pd.read_parquet(data_path)
    optimised = optimise_memory(original)

    print("\n=== MEMORY VALUE VERIFICATION ===")
    print(f"Rows checked: {len(original):,}")
    print(f"Columns checked: {len(original.columns)}")

    if not original.index.equals(optimised.index):
        raise AssertionError("Row indexes changed during optimisation.")

    if not original.columns.equals(optimised.columns):
        raise AssertionError("Columns changed during optimisation.")

    for column in original.columns:
        try:
            pd.testing.assert_series_equal(
                original[column],
                optimised[column],
                check_dtype=False,
                check_categorical=False,
                check_exact=True,
            )
        except AssertionError as error:
            raise AssertionError(
                f"Values changed in column: {column}"
            ) from error

    print("Result: all column values were preserved.")
    print("The saved Parquet file was not changed.")


if __name__ == "__main__":
    main()