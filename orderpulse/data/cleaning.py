"""Basic cleaning for the OrderPulse order dataset."""

from pathlib import Path

import pandas as pd


def clean_orders(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy without changing the original DataFrame."""
    cleaned = raw_df.copy()

    # Clean text columns and standardise missing-value markers.
    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns

    for column in text_columns:
        values = cleaned[column].astype("string").str.strip()

        # Empty text and the text "NaN" represent missing data.
        missing_marker = values.eq("") | values.str.casefold().eq("nan")
        cleaned[column] = values.mask(missing_marker, pd.NA)

    # Convert the selected columns from text to numbers.
    numeric_columns = [
        "Delivery_person_Age",
        "Delivery_person_Ratings",
        "multiple_deliveries",
    ]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

    # Convert values such as "(min) 24" into the number 24.
    delivery_text = cleaned["Time_taken(min)"].astype("string")

    delivery_numbers = delivery_text.str.extract(
        r"^\(min\)\s*(\d+)\s*$",
        expand=False,
    )

    cleaned["Time_taken(min)"] = pd.to_numeric(
        delivery_numbers,
        errors="coerce",
    )

    # Convert dates such as "19-03-2022" to a date type.
    cleaned["Order_Date"] = pd.to_datetime(
        cleaned["Order_Date"],
        format="%d-%m-%Y",
        errors="coerce",
    )
    # Clean the source dataset's weather prefix and missing marker.
    if "Weatherconditions" in cleaned.columns:
        weather = cleaned["Weatherconditions"].astype("string")

        weather = weather.str.replace(
            r"^conditions\s+",
            "",
            regex=True,
        ).str.strip()

        missing_weather = weather.eq("") | weather.str.casefold().eq("nan")

        cleaned["Weatherconditions"] = weather.mask(missing_weather)
    return cleaned


def main() -> None:
    """Read the raw CSV and display a basic cleaning summary."""
    data_path = Path("data/raw/orders_base.csv")

    if not data_path.exists():
        print(f"Dataset not found: {data_path}")
        return

    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_orders(raw_df)

    print("\n=== BASIC CLEANING SUMMARY ===")
    print(f"Original rows: {len(raw_df):,}")
    print(f"Rows after basic cleaning: {len(cleaned_df):,}")
    print(
        "Invalid or missing order dates:",
        cleaned_df["Order_Date"].isna().sum(),
    )
    print(
        "Invalid or missing delivery times:",
        cleaned_df["Time_taken(min)"].isna().sum(),
    )
    print(
        "Missing rider ratings:",
        cleaned_df["Delivery_person_Ratings"].isna().sum(),
    )

    print("\nThe original CSV was not changed.")
    print("No rows were deleted in this step.")


if __name__ == "__main__":
    main()
