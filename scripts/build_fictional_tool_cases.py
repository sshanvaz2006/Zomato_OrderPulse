"""Create templated fictional tool-trace development cases."""

import json
from pathlib import Path

from orderpulse.agent.tool_schemas import (
    GetOrderTimelineArgs,
    PredictOrderRiskArgs,
    SearchPolicyArgs,
)

OUTPUT = Path("eval_sets/agent_cases_fictional_development.jsonl")

# Category, fixed search query, policy section, fictional Gold status,
# and four independently worded base prompts.
SCENARIOS = (
    (
        "delay",
        "late order",
        "delay",
        False,
        (
            "My delivery is late.",
            "The order has not arrived on time.",
            "My estimated arrival time has passed.",
            "The delivery is taking longer than promised.",
        ),
    ),
    (
        "cold_food",
        "cold food",
        "cold_food",
        False,
        (
            "My meal arrived cold.",
            "The food was not warm when delivered.",
            "The dinner arrived at a cold temperature.",
            "My delivered meal has gone cold.",
        ),
    ),
    (
        "refund",
        "refund request",
        "refund",
        False,
        (
            "I want someone to review my refund request.",
            "Can my refund request be considered?",
            "Please check my request for a refund.",
            "I need assistance with a refund request.",
        ),
    ),
    (
        "gold",
        "gold membership",
        "gold",
        True,
        (
            "I am a Gold member and have a membership question.",
            "My Gold membership benefit needs review.",
            "Please check my Gold membership for this order.",
            "I have a question about my Gold status.",
        ),
    ),
    (
        "spillage",
        "food spillage",
        "cold_food",
        False,
        (
            "The food spilled inside the delivery bag.",
            "My meal container leaked during delivery.",
            "There was spilled food in the package.",
            "The food packaging leaked and made a mess.",
        ),
    ),
    (
        "missing_item",
        "missing item refund",
        "refund",
        False,
        (
            "An item is missing and I want a refund review.",
            "Please review a refund for my missing item.",
            "Part of my order is missing; can I request a refund?",
            "A missing dish needs a refund review.",
        ),
    ),
)

SUFFIXES = (
    "Please check.",
    "Could you take a look?",
    "I need some help.",
    "Kindly investigate.",
    "Can you review this?",
)


def main() -> None:
    """Write labels only; do not call an agent or execute tools."""
    if OUTPUT.exists():
        raise FileExistsError("Output exists; refusing to overwrite")

    cases = []
    for category, query, section, is_gold, prompts in SCENARIOS:
        for prompt_index, prompt in enumerate(prompts, start=1):
            for suffix in SUFFIXES:
                index = len(cases) + 1
                order_id = f"ZMT-SIM-20220301-{index:06d}"

                risk = {"order_id": order_id}
                timeline = {"order_id": order_id}
                search = {
                    "query": query,
                    "k": 3,
                    "section": section,
                    "is_gold": is_gold,
                }

                # Validate the labels, not agent performance.
                PredictOrderRiskArgs.model_validate(risk)
                GetOrderTimelineArgs.model_validate(timeline)
                SearchPolicyArgs.model_validate(search)

                cases.append(
                    {
                        "id": f"FTC-{index:03d}",
                        "scenario_group": f"{category}-{prompt_index:02d}",
                        "order_id": order_id,
                        "customer_message": f"{prompt} {suffix}",
                        "is_gold_member": is_gold,
                        "fixture_assumption": (
                            "fictional investigation and search tools succeed"
                        ),
                        "expected_groups": [
                            [
                                {
                                    "name": "predict_order_risk",
                                    "arguments": risk,
                                },
                                {
                                    "name": "get_order_timeline",
                                    "arguments": timeline,
                                },
                            ],
                            [
                                {
                                    "name": "search_zomato_policy_rag",
                                    "arguments": search,
                                }
                            ],
                        ],
                        "expected_stop": "before_action",
                        "policy_verified": False,
                    }
                )

    if len(cases) != 120:
        raise ValueError("Expected 120 templated cases")

    if len({case["customer_message"] for case in cases}) != 120:
        raise ValueError("Expected distinct message strings")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")

    print("Created:", OUTPUT)
    print("Cases: 120; base prompts: 24; categories: 6.")
    print("Labels validated; no agent was run and no accuracy was measured.")


if __name__ == "__main__":
    main()
