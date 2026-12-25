"""Synthetic gradient smoke test for OrderPulseNet."""

import torch
from torch import nn

from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def test_both_heads_receive_finite_gradients() -> None:
    torch.manual_seed(42)

    sizes = {name: 4 for name in CATEGORY_ORDER}
    model = OrderPulseNet(sizes)
    model.train()

    batch_size = 4
    dense = torch.randn(batch_size, 32)
    categories = {
        name: torch.ones(batch_size, dtype=torch.long)
        for name in CATEGORY_ORDER
    }

    # Fictional inputs and targets, used only to test the wiring.
    text = torch.zeros(batch_size, 384)
    text_available = torch.zeros(batch_size, dtype=torch.bool)
    delay_target = torch.tensor([1.0, 2.0, 3.0, 4.0])
    breach_target = torch.tensor([0.0, 0.0, 1.0, 1.0])

    delay, breach_logit = model(
        dense,
        categories,
        text,
        text_available,
    )

    regression_loss = nn.HuberLoss()(delay, delay_target)
    classification_loss = nn.BCEWithLogitsLoss()(
        breach_logit,
        breach_target,
    )
    loss = regression_loss + 5.0 * classification_loss

    assert torch.isfinite(loss)
    loss.backward()

    for head in (model.delay_head, model.sla_head):
        gradient = head.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0
