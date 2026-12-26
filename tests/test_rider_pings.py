"""Tests for provisional fictional rider pings."""

import pandas as pd
import pytest

from orderpulse.data.rider_pings import generate_rider_pings


def make_orders() -> pd.DataFrame:
    """Create three fictional orders, only one with a valid timeline."""
    placed = pd.Timestamp("2022-03-01 12:00", tz="Asia/Kolkata")

    return pd.DataFrame(
        {
            "ID": ["order-1", "order-2", "order-3"],
            "Delivery_person_ID": ["rider-1", "rider-2", "rider-3"],
            "order_placed_at": [placed, placed, placed],
            "picked_up_at": [
                placed + pd.Timedelta(minutes=10),
                placed + pd.Timedelta(minutes=50),
                pd.NaT,
            ],
            "Time_taken(min)": [40, 40, 40],
            "Restaurant_latitude": [12.9, 12.9, 12.9],
            "Restaurant_longitude": [77.5, 77.5, 77.5],
            "Delivery_location_latitude": [13.0, 13.0, 13.0],
            "Delivery_location_longitude": [77.6, 77.6, 77.6],
        }
    )


def test_reproducible_and_does_not_modify_orders() -> None:
    orders = make_orders()
    original = orders.copy(deep=True)

    first, first_summary = generate_rider_pings(orders, seed=42)
    second, second_summary = generate_rider_pings(orders, seed=42)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(orders, original)
    assert first_summary == second_summary


def test_excludes_inconsistent_and_missing_timelines() -> None:
    pings, summary = generate_rider_pings(make_orders())

    assert summary["input_orders"] == 3
    assert summary["eligible_orders"] == 1
    assert summary["excluded_orders"] == 2
    assert set(pings["order_id"]) == {"order-1"}
    assert summary["ping_rows"] == len(pings)


def test_ping_times_and_speed_are_bounded() -> None:
    orders = make_orders()
    pings, _ = generate_rider_pings(orders)

    pickup = orders.loc[0, "picked_up_at"]
    estimated_end = orders.loc[0, "order_placed_at"] + pd.Timedelta(minutes=40)

    assert pings["ping_ts"].is_monotonic_increasing
    assert pings["ping_ts"].ge(pickup).all()
    assert pings["ping_ts"].le(estimated_end).all()
    assert pings["speed_kmph"].between(0, 80).all()


def test_rejects_duplicate_order_ids() -> None:
    orders = make_orders()
    orders.loc[1, "ID"] = orders.loc[0, "ID"]

    with pytest.raises(ValueError, match="unique"):
        generate_rider_pings(orders)


def test_limits_memory_by_rejecting_excessive_ping_count() -> None:
    with pytest.raises(ValueError, match="max_pings"):
        generate_rider_pings(make_orders(), max_pings=2)
