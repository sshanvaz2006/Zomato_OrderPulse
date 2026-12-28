"""Tests for the offline evaluator walkthrough."""

import pytest

from scripts import demo_evaluator_walkthrough as walkthrough


def test_default_runs_only_the_fictional_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_step(module: str) -> bool:
        calls.append(module)
        return True

    monkeypatch.setattr(walkthrough, "run_step", fake_step)

    assert walkthrough.main([]) == 0
    assert calls == ["scripts.demo_end_to_end"]


def test_optional_demos_are_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_step(module: str) -> bool:
        calls.append(module)
        return True

    monkeypatch.setattr(walkthrough, "run_step", fake_step)

    assert walkthrough.main(["--with-retrieval", "--with-local-model"]) == 0
    assert calls == [
        "scripts.demo_end_to_end",
        "scripts.demo_fictional_corpus",
        "scripts.demo_calibrated_artifact",
    ]


def test_failure_stops_later_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_step(module: str) -> bool:
        calls.append(module)
        return False

    monkeypatch.setattr(walkthrough, "run_step", fake_step)

    assert walkthrough.main(["--with-retrieval"]) == 1
    assert calls == ["scripts.demo_end_to_end"]
