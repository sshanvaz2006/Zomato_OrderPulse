"""Run clearly separated offline OrderPulse demonstrations."""

import argparse
import subprocess
import sys


def run_step(module: str) -> bool:
    """Run one demonstration and report whether it completed."""
    print(f"\n--- Running {module} ---", flush=True)

    try:
        result = subprocess.run(
            [sys.executable, "-m", module],
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        print(f"Could not complete {module}.", flush=True)
        return False

    return result.returncode == 0


def main(argv: list[str] | None = None) -> int:
    """Run the requested demonstrations without implying integration."""
    parser = argparse.ArgumentParser(
        description="Run separate offline development demonstrations."
    )
    parser.add_argument(
        "--with-retrieval",
        action="store_true",
        help="Also run fictional retrieval; requires cached embedding weights.",
    )
    parser.add_argument(
        "--with-local-model",
        action="store_true",
        help="Also run the preliminary local-model reload demonstration.",
    )
    parser.add_argument(
        "--with-integrated-investigation",
        action="store_true",
        help="Run the fictional model, timeline and policy investigation.",
    )
    args = parser.parse_args(argv)

    print("=== ORDERPULSE OFFLINE EVALUATOR WALKTHROUGH ===", flush=True)
    print(
        "These are separate demonstrations, not an integrated live agent.",
        flush=True,
    )
    print(
        "Policies are fictional; no real credit or support ticket is issued.",
        flush=True,
    )

    steps = ["scripts.demo_end_to_end"]

    if args.with_retrieval:
        steps.append("scripts.demo_fictional_corpus")

    if args.with_local_model:
        steps.append("scripts.demo_calibrated_artifact")

    if args.with_integrated_investigation:
        steps.append("scripts.demo_integrated_fictional_investigation")

    for module in steps:
        if not run_step(module):
            print(f"\nWalkthrough stopped: {module} did not complete.")
            return 1

    print("\nRequested demonstrations completed.")
    print("Preliminary model outputs are not approved for real decisions.")
    print("The API remains a separate unavailable scaffold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
