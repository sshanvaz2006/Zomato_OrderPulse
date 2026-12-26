"""Generate preliminary fictional support tickets from order rows."""

import numpy as np
import numpy.typing as npt
import pandas as pd

_INTENTS = (
    "late_delivery",
    "cold_food",
    "missing_item",
    "spillage",
    "wrong_order",
    "refund_abuse",
)

_DESCRIPTIONS = {
    "late_delivery": "is delayed",
    "cold_food": "arrived cold",
    "missing_item": "has an item missing",
    "spillage": "appears to have spilled",
    "wrong_order": "seems to be the wrong order",
    "refund_abuse": "needs a review of repeated refund requests",
}

_PREFIXES = (
    "Hi team,",
    "Please help,",
    "Hello,",
    "Help please,",
    "Bhai,",
)

_SUFFIXES = (
    "please review.",
    "please check.",
    "can you help?",
    "kya karun?",
    "jaldi help karo.",
)

_DISHES = (
    "biryani",
    "paneer tikka",
    "dosa",
    "pizza",
    "noodles",
    "dal",
    "thali",
    "sandwich",
)

# These 150 combinations are constructed once, not once per order.
_TEMPLATES = tuple(
    (
        f"{prefix} my order of {{dish}} {description}; "
        f"delay: {{minutes}} min. {suffix}"
    )
    for description in _DESCRIPTIONS.values()
    for prefix in _PREFIXES
    for suffix in _SUFFIXES
)

_REQUIRED = (
    "ID",
    "order_placed_at",
    "promised_eta_min",
    "delay_min",
    "Weatherconditions",
)


def _ticket_probabilities(
    delay: npt.NDArray[np.float64],
    storm_multiplier: npt.NDArray[np.float64],
    expected_count: int,
) -> npt.NDArray[np.float64]:
    """Scale a delay curve centred at 12 minutes to the expected count."""
    logits = np.clip(0.1 * (delay - 12.0), -50.0, 50.0)
    base = storm_multiplier / (1.0 + np.exp(-logits))

    left = 0.0
    right = 1.0 / float(base.min())
    probabilities = np.zeros_like(delay)

    for _ in range(70):
        scale = (left + right) / 2.0
        probabilities = np.minimum(scale * base, 1.0)

        if float(probabilities.sum()) < expected_count:
            left = scale
        else:
            right = scale

    return probabilities


def generate_support_tickets(
    orders: pd.DataFrame,
    expected_count: int = 6000,
    seed: int = 42,
) -> pd.DataFrame:
    """Return fictional tickets, not real events or policy evidence.

    Ticket times are generated after the promised ETA, not a verified delivery.
    Synthetic customer IDs are not linked to real customer identities.
    Messages use synthetic dish names and provisional delay values.
    """
    missing = set(_REQUIRED) - set(orders.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not orders.columns.is_unique:
        raise ValueError("Order columns must be unique")

    if type(expected_count) is not int or expected_count < 1:
        raise ValueError("expected_count must be a positive integer")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    if not isinstance(orders["order_placed_at"].dtype, pd.DatetimeTZDtype):
        raise TypeError("order_placed_at must be timezone-aware")

    mask = (
        orders["ID"].notna()
        & orders["order_placed_at"].notna()
        & orders["promised_eta_min"].notna()
        & orders["delay_min"].notna()
    )
    eligible = orders.loc[mask, list(_REQUIRED)].copy().reset_index(drop=True)

    if eligible.empty or expected_count > len(eligible):
        raise ValueError("expected_count must not exceed eligible order rows")

    if eligible["ID"].astype("string").duplicated().any():
        raise ValueError("Eligible source order IDs must be unique")

    delay = pd.to_numeric(eligible["delay_min"], errors="raise").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    eta = pd.to_numeric(eligible["promised_eta_min"], errors="raise").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )

    if not np.isfinite(delay).all() or not np.isfinite(eta).all() or (eta < 0).any():
        raise ValueError("Eligible delays and ETAs must be finite, with non-negative ETA")

    stormy = (
        eligible["Weatherconditions"]
        .astype("string")
        .str.contains("storm", case=False, regex=False, na=False)
        .to_numpy(dtype=bool)
    )
    multipliers = np.where(stormy, 1.6, 1.0)
    probabilities = _ticket_probabilities(delay, multipliers, expected_count)

    rng = np.random.default_rng(seed)
    selected_mask = rng.random(len(eligible)) < probabilities
    selected = eligible.loc[selected_mask].copy().reset_index(drop=True)
    count = len(selected)

    if count == 0:
        raise ValueError("No tickets sampled; choose a larger expected_count")

    offsets = rng.integers(5, 46, size=count)

    intents = rng.choice(
        _INTENTS,
        size=count,
        p=[0.45, 0.20, 0.13, 0.08, 0.10, 0.04],
    )
    prefixes = pd.Series(rng.choice(_PREFIXES, size=count), dtype="string")
    suffixes = pd.Series(rng.choice(_SUFFIXES, size=count), dtype="string")
    dishes = pd.Series(rng.choice(_DISHES, size=count), dtype="string")
    descriptions = pd.Series(intents, dtype="string").map(_DESCRIPTIONS).astype("string")

    displayed_delay = pd.Series(offsets, dtype="string")

    messages = (
        prefixes
        + " my order of "
        + dishes
        + " "
        + descriptions
        + "; delay: "
        + displayed_delay
        + " min. "
        + suffixes
    )

    # Inject a simple typo into approximately 12% of fictional messages.
    typo_mask = rng.random(count) < 0.12
    messages.loc[typo_mask] = messages.loc[typo_mask].str.replace(
        "order",
        "ordr",
        regex=False,
    )

    ticket_numbers = pd.Series(
        np.arange(1, count + 1),
        dtype="string",
    ).str.zfill(8)
    customer_numbers = pd.Series(
        rng.integers(1, 9001, size=count),
        dtype="string",
    ).str.zfill(8)

    gold = rng.random(count) < 0.15

    selected_eta = pd.to_numeric(
        selected["promised_eta_min"],
        errors="raise",
    ).to_numpy(dtype=np.float64, na_value=np.nan)

    created_at = selected["order_placed_at"] + pd.to_timedelta(
        selected_eta + offsets,
        unit="min",
    )

    csat = pd.array(rng.integers(1, 6, size=count), dtype="Int8")
    csat[rng.random(count) < 0.40] = pd.NA

    return pd.DataFrame(
        {
            "ticket_id": "TKT-" + ticket_numbers,
            "order_id": selected["ID"].astype("string"),
            "customer_id": "CUS-" + customer_numbers,
            "is_gold_member": gold,
            "created_at": created_at,
            "message": messages,
            "intent": pd.Categorical(intents, categories=list(_INTENTS)),
            "resolution": pd.Categorical(
                np.where(intents == "refund_abuse", "escalated", "apology"),
                categories=["apology", "escalated"],
            ),
            "credit_inr": np.zeros(count, dtype=np.float32),
            "csat": csat,
        }
    )
