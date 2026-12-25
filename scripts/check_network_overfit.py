"""Check whether OrderPulseNet can learn one fictional batch."""

import torch
from torch import nn

from orderpulse.models.network import CATEGORY_ORDER, OrderPulseNet


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)

    batch_size = 8
    sizes = {name: 4 for name in CATEGORY_ORDER}
    model = OrderPulseNet(sizes)
    model.train()

    dense = torch.randn(batch_size, 32)
    categories = {
        name: torch.ones(batch_size, dtype=torch.long)
        for name in CATEGORY_ORDER
    }
    text = torch.zeros(batch_size, 384)
    text_available = torch.zeros(batch_size, dtype=torch.bool)

    delay_target = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    )
    breach_target = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    regression_loss = nn.HuberLoss()
    classification_loss = nn.BCEWithLogitsLoss()

    first_loss = 0.0
    final_loss = 0.0

    for step in range(1, 301):
        optimizer.zero_grad()

        delay, breach_logit = model(
            dense,
            categories,
            text,
            text_available,
        )

        loss = regression_loss(delay, delay_target) + (
            5.0 * classification_loss(breach_logit, breach_target)
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite")

        loss.backward()
        optimizer.step()

        final_loss = loss.item()

        if step == 1:
            first_loss = final_loss

        if final_loss < 0.03:
            break

    print("Synthetic one-batch overfit check")
    print(f"Steps: {step}")
    print(f"Initial combined loss: {first_loss:.4f}")
    print(f"Final combined loss:   {final_loss:.4f}")

    if final_loss < 0.03:
        print("Result: loss reached the smoke-check threshold.")
    else:
        print("Result: threshold not reached; investigate before continuing.")


if __name__ == "__main__":
    main()
