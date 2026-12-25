"""Check that the preliminary model can learn one synthetic batch."""

import torch

from orderpulse.models.risk_model import RiskModel


def test_model_can_overfit_one_small_batch() -> None:
    """Both heads should learn a small, repeated synthetic batch."""
    torch.manual_seed(42)

    model = RiskModel(
        numeric_features=8,
        restaurant_vocab_size=3,
        zone_vocab_size=3,
    )

    numeric = torch.zeros((4, 8))
    numeric[:, 0] = torch.tensor([-2.0, -1.0, 1.0, 2.0])

    restaurant = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    zone = torch.tensor([1, 1, 2, 2], dtype=torch.long)

    delay_target = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    sla_target = torch.tensor([0.0, 0.0, 1.0, 1.0])

    optimiser = torch.optim.Adam(model.parameters(), lr=0.03)
    delay_loss_fn = torch.nn.MSELoss()
    sla_loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()

    for _ in range(250):
        optimiser.zero_grad()

        delay_prediction, sla_logit = model(numeric, restaurant, zone)

        loss = delay_loss_fn(delay_prediction, delay_target) + sla_loss_fn(sla_logit, sla_target)

        loss.backward()
        optimiser.step()

    model.eval()

    with torch.no_grad():
        delay_prediction, sla_logit = model(numeric, restaurant, zone)

        final_delay_loss = delay_loss_fn(delay_prediction, delay_target)
        final_sla_loss = sla_loss_fn(sla_logit, sla_target)

    assert final_delay_loss.item() < 0.1
    assert final_sla_loss.item() < 0.1
