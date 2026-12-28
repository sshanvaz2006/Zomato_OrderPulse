"""Tests for offline readiness reporting."""

from scripts.check_readiness import ARTIFACT_FILES, collect_readiness


def project_files(root):
    (root / "orderpulse" / "api").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "orderpulse" / "api" / "main.py").write_text("", encoding="utf-8")


def test_optional_artifacts_do_not_block_core_readiness(tmp_path):
    project_files(tmp_path)

    report = collect_readiness(
        tmp_path,
        python_supported=True,
        has_module=lambda name: True,
        embedding_cached=False,
    )

    assert report["core_checks_passed"] is True
    assert report["preliminary_artifact_files_present"] is False
    assert report["embedding_cache_config_present"] is False
    assert report["prd_risk_and_resolution_routes"] == "unavailable"


def test_missing_required_module_blocks_core_readiness(tmp_path):
    project_files(tmp_path)

    report = collect_readiness(
        tmp_path,
        python_supported=True,
        has_module=lambda name: name != "torch",
        embedding_cached=True,
    )

    assert report["core_checks_passed"] is False
    assert report["required_modules_discoverable"]["torch"] is False


def test_incomplete_marker_overrides_artifact_file_presence(tmp_path):
    project_files(tmp_path)
    artifact = tmp_path / "artifacts/models/preliminary_chronological_v1"
    artifact.mkdir(parents=True)

    for name in ARTIFACT_FILES:
        (artifact / name).write_text("placeholder", encoding="utf-8")

    report = collect_readiness(tmp_path, True, lambda name: True, True)
    assert report["preliminary_artifact_files_present"] is True

    (artifact / "INCOMPLETE.txt").write_text("incomplete", encoding="utf-8")
    report = collect_readiness(tmp_path, True, lambda name: True, True)
    assert report["preliminary_artifact_files_present"] is False
