"""Geographical calculations for OrderPulse."""

from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd

# Average radius of the Earth, in kilometres.
EARTH_RADIUS_KM = 6371.0

# Supported coordinate types: one number, a NumPy array, or a Pandas Series.
type Coordinate = float | npt.NDArray[np.float64] | pd.Series[float]


def haversine_distance_km(
    latitude_1: Coordinate,
    longitude_1: Coordinate,
    latitude_2: Coordinate,
    longitude_2: Coordinate,
) -> Coordinate:
    """Calculate great-circle distance in kilometres.

    Inputs may be single numbers, NumPy arrays, or Pandas Series.
    Missing values produce missing results.
    """
    lat_1 = np.radians(latitude_1)
    lon_1 = np.radians(longitude_1)
    lat_2 = np.radians(latitude_2)
    lon_2 = np.radians(longitude_2)

    delta_lat = lat_2 - lat_1
    delta_lon = lon_2 - lon_1

    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat_1) * np.cos(lat_2) * np.sin(delta_lon / 2) ** 2

    # Protect against tiny rounding errors outside the valid range.
    a = np.clip(a, 0.0, 1.0)

    central_angle = 2 * np.arcsin(np.sqrt(a))
    distance = EARTH_RADIUS_KM * central_angle

    # NumPy/Pandas determine the result type from the inputs.
    # cast() tells mypy the expected type; it does not change the value.
    return cast(Coordinate, distance)
