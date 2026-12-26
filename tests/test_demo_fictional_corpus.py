"""Tests for loading the bundled fictional retrieval artifacts."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.demo_fictional_corpus import load_fictional_artifacts


def test_bundled_fictional_artifacts_load() -> None:
    root = Path(__file__).resolve().parents[1]
    chunks, vectors = load_fictional_artifacts(root)

    assert len(chunks) == 48
    assert vectors.shape == (48, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert all(chunk.max_credit_inr is None for chunk in chunks)


def test_changed_source_is_rejected(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    relative_paths = (
        Path("data/processed/policy_clauses_fictional.jsonl"),
        Path("data/processed/policy_clauses_fictional_embedded.parquet"),
        Path("artifacts/index/fictional_policy_vectors.npy"),
        Path("artifacts/index/fictional_policy_manifest.json"),
    )

    for relative in relative_paths:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)

    source = tmp_path / relative_paths[0]
    with source.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(ValueError, match="does not match"):
        load_fictional_artifacts(tmp_path)
