"""Safety tests for the local raw-to-candidate rebuild."""

from pathlib import Path

import pytest

from scripts.rebuild_six_table_candidate import main


def test_missing_source_does_not_create_output(tmp_path: Path) -> None:
    output = tmp_path / "candidate"

    with pytest.raises(FileNotFoundError):
        main(
            [
                "--raw",
                str(tmp_path / "missing.csv"),
                "--output-dir",
                str(output),
            ]
        )

    assert not output.exists()


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    output = tmp_path / "candidate"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        main(
            [
                "--raw",
                str(tmp_path / "missing.csv"),
                "--output-dir",
                str(output),
            ]
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_invalid_ticket_count_does_not_create_output(tmp_path: Path) -> None:
    output = tmp_path / "candidate"

    with pytest.raises(ValueError, match="positive"):
        main(
            [
                "--raw",
                str(tmp_path / "missing.csv"),
                "--output-dir",
                str(output),
                "--expected-tickets",
                "0",
            ]
        )

    assert not output.exists()
