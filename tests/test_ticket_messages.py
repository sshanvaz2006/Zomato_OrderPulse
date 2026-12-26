"""Tests for fictional support-ticket message generation."""

import numpy as np
import pandas as pd

from orderpulse.data.support_tickets import (
    _INTENTS,
    _TEMPLATES,
    generate_support_tickets,
)


def test_template_combinations_are_distinct_and_have_slots() -> None:
    assert len(_TEMPLATES) == 150
    assert len(set(_TEMPLATES)) == 150
    assert all("{dish}" in template for template in _TEMPLATES)
    assert all("{minutes}" in template for template in _TEMPLATES)


def test_generated_messages_have_filled_slots_and_typos() -> None:
    count = 2000
    orders = pd.DataFrame(
        {
            "ID": [f"fictional-{index}" for index in range(count)],
            "order_placed_at": pd.date_range(
                "2022-03-01",
                periods=count,
                freq="min",
                tz="Asia/Kolkata",
            ),
            "promised_eta_min": np.full(count, 30),
            "delay_min": np.linspace(-20, 30, count),
            "Weatherconditions": np.full(count, "Sunny"),
        }
    )

    tickets = generate_support_tickets(orders, expected_count=1000, seed=42)
    messages = tickets["message"]

    assert not messages.str.contains("{dish}", regex=False).any()
    assert not messages.str.contains("{minutes}", regex=False).any()
    assert messages.str.contains(" min.", regex=False).all()
    assert messages.str.contains("ordr", regex=False).any()
    assert set(tickets["intent"].astype(str)).issubset(set(_INTENTS))
