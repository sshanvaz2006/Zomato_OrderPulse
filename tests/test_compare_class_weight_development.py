"""Tests for the class-weight development experiment."""

import pytest

from scripts import compare_class_weight_development


def test_existing_report_is_not_overwritten(tmp_path, monkeypatch) -> None:
    report = tmp_path / "existing.json"
    report.write_text("keep this report", encoding="utf-8")

    monkeypatch.setattr(compare_class_weight_development, "OUTPUT", report)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        compare_class_weight_development.main()

    assert report.read_text(encoding="utf-8") == "keep this report"
