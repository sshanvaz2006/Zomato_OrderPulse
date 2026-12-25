"""Basic memory optimisation for OrderPulse data."""

import pandas as pd
from pandas.api.types import is_integer_dtype


def optimise_memory(orders: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with selected memory-efficient data types."""
    result = orders.copy()

    for column in result.columns:
        values = result[column]

        # Categories are useful when many rows repeat the same text.
        if isinstance(values.dtype, pd.StringDtype) or values.dtype == object:
            if len(values) > 0:
                unique_count = values.nunique(dropna=True)

                if unique_count <= len(values) / 2:
                    result[column] = values.astype("category")

        # Downcast integers without changing their numerical values.
        elif is_integer_dtype(values.dtype):
            result[column] = pd.to_numeric(
                values,
                downcast="integer",
            )

    return result


def memory_bytes(orders: pd.DataFrame) -> int:
    """Return the DataFrame's approximate memory usage in bytes."""
    return int(orders.memory_usage(deep=True).sum())
