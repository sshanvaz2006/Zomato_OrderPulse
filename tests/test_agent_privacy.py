"""Tests for basic contact masking in the model loop."""

import pytest

from orderpulse.agent.dispatcher import ToolDispatcher
from orderpulse.agent.model_loop import ModelStep, run_model_loop
from orderpulse.agent.privacy import mask_customer_contact

ORDER_ID = "ZMT-DEMO-20220329-000001"


def test_masks_common_contact_formats() -> None:
    message = (
        "Email demo@example.com or call +91 98765 43210. "
        "Order ZMT-DEMO-20220329-000001 is late."
    )

    masked = mask_customer_contact(message)

    assert "demo@example.com" not in masked
    assert "98765 43210" not in masked
    assert "[EMAIL REDACTED]" in masked
    assert "[PHONE REDACTED]" in masked
    assert ORDER_ID in masked


def test_does_not_mask_short_numbers() -> None:
    assert mask_customer_contact("My order is 15 minutes late.") == (
        "My order is 15 minutes late."
    )


@pytest.mark.asyncio
async def test_model_client_receives_masked_customer_message() -> None:
    class CapturingClient:
        def __init__(self) -> None:
            self.received_message = ""

        async def next_step(self, order_id, customer_message, history):
            self.received_message = customer_message
            return ModelStep(kind="final", final_text="Fictional proposal")

    client = CapturingClient()

    result = await run_model_loop(
        ORDER_ID,
        "Please contact demo@example.com or +91 98765 43210.",
        client,
        ToolDispatcher({}),
    )

    assert result.status == "PROPOSAL"
    assert "demo@example.com" not in client.received_message
    assert "98765 43210" not in client.received_message
    assert "[EMAIL REDACTED]" in client.received_message
    assert "[PHONE REDACTED]" in client.received_message


def test_masks_email_followed_by_a_period() -> None:
    masked = mask_customer_contact("Please email demo@example.com.")

    assert "demo@example.com" not in masked
    assert masked == "Please email [EMAIL REDACTED]."
