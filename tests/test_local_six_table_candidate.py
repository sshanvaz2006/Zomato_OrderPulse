"""Tests for local six-table candidate packaging."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_local_six_table_candidate import TABLE_FILES, write_bundle


def sample_tables() -> dict[str, pd.DataFrame]:
    """Return tiny fictional frames for file-writing tests."""
    tables = {
        name: pd.DataFrame({"example": [1]})
        for name in TABLE_FILES
    }
    tables["orders"] = pd.DataFrame(
        {
            "order_placed_at": pd.to_datetime([None], utc=True),
            "id_mapping_status": ["MAPPED_SOURCE_DATE_ONLY"],
        }
    )
    return tables


def test_writes_six_tables_mapping_and_manifest(tmp_path: Path) -> None:
    output = tmp_path / "candidate"
    mapping = pd.DataFrame({"source_order_id": ["fictional"]})

    write_bundle(output, sample_tables(), mapping)

    for filename in TABLE_FILES.values():
        assert (output / filename).is_file()

    assert (output / "order_id_mapping_candidate.parquet").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["official_policies"] is False
    assert manifest["source_date_only_ids"] == 1
    assert manifest["missing_placement_times"] == 1


def test_existing_directory_is_not_overwritten(tmp_path: Path) -> None:
    output = tmp_path / "candidate"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_bundle(output, sample_tables(), pd.DataFrame())

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_rejects_wrong_table_set_before_creating_directory(tmp_path: Path) -> None:
    output = tmp_path / "candidate"

    with pytest.raises(ValueError, match="six"):
        write_bundle(output, {}, pd.DataFrame())

    assert not output.exists()
