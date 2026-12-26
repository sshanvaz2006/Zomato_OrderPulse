"""Generate provisional fictional rider pings."""

import numpy as np
import pandas as pd

_REQUIRED = (
    "ID",
    "Delivery_person_ID",
    "order_placed_at",
    "picked_up_at",
    "Time_taken(min)",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
)

_COORDS = (
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
)


def generate_rider_pings(
    orders: pd.DataFrame,
    seed: int = 42,
    max_pings: int = 2_000_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Simulate pings under an unverified placement-based duration assumption.

    Inconsistent or incomplete order timelines are excluded. The result is
    fictional and must not be used as a placement-time feature.
    """
    missing = set(_REQUIRED) - set(orders.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not orders.columns.is_unique:
        raise ValueError("Order columns must be unique")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    if type(max_pings) is not int or max_pings < 1:
        raise ValueError("max_pings must be a positive integer")

    if orders["ID"].dropna().astype("string").duplicated().any():
        raise ValueError("Order IDs must be unique")

    records = orders.reset_index(drop=True)
    placed = records["order_placed_at"]
    pickup = records["picked_up_at"]

    if not isinstance(placed.dtype, pd.DatetimeTZDtype) or not isinstance(
        pickup.dtype, pd.DatetimeTZDtype
    ):
        raise TypeError("Order and pickup timestamps must be timezone-aware")

    if str(placed.dtype.tz) != str(pickup.dtype.tz):
        raise ValueError("Order and pickup timestamps must use the same timezone")

    duration = pd.to_numeric(
        records["Time_taken(min)"],
        errors="coerce",
    ).astype(float)
    duration = duration.where(np.isfinite(duration))

    coordinates = records[list(_COORDS)].apply(
        pd.to_numeric,
        errors="coerce",
    ).astype(float)
    finite_coordinates = np.isfinite(coordinates.to_numpy()).all(axis=1)

    valid = (
        records["ID"].notna()
        & records["Delivery_person_ID"].notna()
        & placed.notna()
        & pickup.notna()
        & duration.notna()
        & (duration > 0)
        & finite_coordinates
        & coordinates.iloc[:, 0].between(-90, 90)
        & coordinates.iloc[:, 1].between(-180, 180)
        & coordinates.iloc[:, 2].between(-90, 90)
        & coordinates.iloc[:, 3].between(-180, 180)
    )

    # Provisional assumption: duration begins at order placement.
    estimated_end = placed + pd.to_timedelta(duration, unit="min")
    valid &= pickup.ge(placed) & estimated_end.gt(pickup)

    selected = records.loc[valid].reset_index(drop=True)
    coords = coordinates.loc[valid].to_numpy(dtype=np.float64)
    start = pd.DatetimeIndex(pickup.loc[valid])
    finish = pd.DatetimeIndex(estimated_end.loc[valid])
    seconds = (finish.to_numpy(dtype=np.int64) - start.to_numpy(dtype=np.int64)) / 1_000_000_000.0

    # Base cadence is 45 seconds; selected windows are removed for gaps.
    counts = np.floor(seconds / 45.0).astype(np.int64) + 1
    total = int(counts.sum())

    if total > max_pings:
        raise ValueError("Estimated ping count exceeds max_pings")

    rng = np.random.default_rng(seed)

    gap_enabled = (rng.random(len(selected)) < 0.10) & (seconds >= 300.0)
    gap_length = np.minimum(
        rng.uniform(180.0, 480.0, len(selected)),
        np.maximum(seconds - 90.0, 0.0),
    )
    gap_start = 45.0 + rng.random(len(selected)) * np.maximum(
        seconds - gap_length - 90.0,
        0.0,
    )

    parent = np.repeat(np.arange(len(selected)), counts)
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    offsets = within.astype(np.float64) * 45.0

    keep = ~(
        gap_enabled[parent]
        & (offsets >= gap_start[parent])
        & (offsets < gap_start[parent] + gap_length[parent])
    )
    parent = parent[keep]
    offsets = offsets[keep]

    fraction = offsets / seconds[parent]

    # Straight-line synthetic path, not an actual road route.
    lat = coords[parent, 0] + fraction * (coords[parent, 2] - coords[parent, 0])
    lon = coords[parent, 1] + fraction * (coords[parent, 3] - coords[parent, 1])

    lat += rng.normal(0.0, 15.0 / 111_320.0, len(parent))
    lon_scale = np.maximum(np.abs(np.cos(np.radians(lat))), 0.01)
    lon += rng.normal(0.0, 15.0, len(parent)) / (111_320.0 * lon_scale)

    # Inject approximate 2.8 km latitude jumps into about 1% of pings.
    jumps = rng.random(len(parent)) < 0.01
    lat += jumps.astype(np.float64) * 0.025

    times = start.take(parent) + pd.to_timedelta(offsets, unit="s")

    # Derive speed from consecutive synthetic points and cap it at 80 km/h.
    speeds = np.zeros(len(parent), dtype=np.float64)
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    dlat = np.diff(lat_rad)
    dlon = np.diff(lon_rad)

    hav = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat_rad[:-1])
        * np.cos(lat_rad[1:])
        * np.sin(dlon / 2) ** 2
    )
    km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    elapsed = np.maximum(np.diff(times.to_numpy(dtype=np.int64)) / 1_000_000_000.0, 1.0)

    speeds[1:] = np.where(
        parent[1:] == parent[:-1],
        np.minimum(km * 3600.0 / elapsed, 80.0),
        0.0,
    )

    pings = pd.DataFrame(
        {
            "order_id": selected["ID"].astype("string").to_numpy()[parent],
            "rider_id": pd.Categorical(
                selected["Delivery_person_ID"].to_numpy()[parent]
            ),
            "ping_ts": times,
            "lat": lat.astype(np.float32),
            "lon": lon.astype(np.float32),
            "speed_kmph": speeds.astype(np.float32),
        }
    )

    summary = {
        "input_orders": len(records),
        "eligible_orders": len(selected),
        "excluded_orders": len(records) - len(selected),
        "ping_rows": len(pings),
        "injected_jump_rows": int(jumps.sum()),
    }
    return pings, summary
