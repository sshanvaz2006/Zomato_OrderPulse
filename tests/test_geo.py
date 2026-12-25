"""Tests for geographical distance calculations."""

import numpy as np

from orderpulse.features.geo import haversine_distance_km


def test_same_location_has_zero_distance() -> None:
    """The distance between a location and itself should be zero."""
    distance = haversine_distance_km(12.9, 77.6, 12.9, 77.6)

    assert distance == 0.0


def test_known_distance_at_equator() -> None:
    """One degree of longitude at the equator is about 111.19 km."""
    distance = haversine_distance_km(0.0, 0.0, 0.0, 1.0)

    assert np.isclose(distance, 111.19, atol=0.1)


def test_distance_is_symmetric() -> None:
    """Distance from A to B should equal distance from B to A."""
    forward = haversine_distance_km(12.9, 77.6, 13.0, 77.7)
    backward = haversine_distance_km(13.0, 77.7, 12.9, 77.6)

    assert np.isclose(forward, backward)


def test_accepts_arrays() -> None:
    """The function should calculate several distances together."""
    distances = haversine_distance_km(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 1.0]),
    )

    np.testing.assert_allclose(distances, [0.0, 111.19], atol=0.1)
