"""Test the offline fictional end-to-end demonstration."""

import subprocess
import sys


def test_offline_demo_completes_safely() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.demo_end_to_end"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    assert "Investigation status: received" in completed.stdout
    assert "Policy verified: False" in completed.stdout
    assert "Tool calls used: 3" in completed.stdout
    assert "Fallback reason: POLICY_UNAVAILABLE" in completed.stdout
    assert "Fallback credit: 0" in completed.stdout
    assert "Simulated audit survives reopening: True" in completed.stdout
