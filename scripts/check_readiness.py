"""Offline, machine-readable readiness checks for a project checkout."""

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_MODULES = (
    "numpy",
    "pandas",
    "pyarrow",
    "sklearn",
    "lightgbm",
    "torch",
    "sentence_transformers",
    "rank_bm25",
    "faiss",
    "pydantic",
    "fastapi",
    "uvicorn",
)

ARTIFACT_FILES = (
    "config.json",
    "calibration.json",
    "preprocessing.json",
    "model.pt",
)


def module_available(name: str) -> bool:
    """Check discoverability without importing the package."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def embedding_cache_present() -> bool:
    """Check for cached model configuration, not loadability."""
    default_home = Path.home() / ".cache" / "huggingface"
    hf_home = Path(os.environ.get("HF_HOME", default_home))
    hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    model_dir = (
        hub
        / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
        / "snapshots"
    )
    return any(model_dir.glob("*/config.json")) if model_dir.is_dir() else False


def collect_readiness(
    root: Path,
    python_supported: bool,
    has_module: Callable[[str], bool],
    embedding_cached: bool,
) -> dict[str, object]:
    """Collect file-presence checks; do not load artifacts or use the network."""
    modules = {name: has_module(name) for name in REQUIRED_MODULES}
    project_files = all(
        (root / name).is_file()
        for name in ("pyproject.toml", "orderpulse/api/main.py")
    )

    artifact = root / "artifacts/models/preliminary_chronological_v1"
    artifact_files = (
        all((artifact / name).is_file() for name in ARTIFACT_FILES)
        and not (artifact / "INCOMPLETE.txt").exists()
    )

    core_ready = python_supported and project_files and all(modules.values())

    return {
        "scope": "offline file and module discovery; no model or API execution",
        "python_version": sys.version.split()[0],
        "python_supported": python_supported,
        "project_files_present": project_files,
        "required_modules_discoverable": modules,
        "core_checks_passed": core_ready,
        "interim_data_present": (
            root / "data/processed/orders_interim.parquet"
        ).is_file(),
        "preliminary_artifact_files_present": artifact_files,
        "embedding_cache_config_present": embedding_cached,
        "prd_risk_and_resolution_routes": "unavailable",
        "limitations": [
            "File presence does not establish validity or reproducibility.",
            "The local model is preliminary and not approved for real decisions.",
            "Fictional policy is unverified; the full LLM agent is unfinished.",
            "A clean installation and data redistribution rights are unverified.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Print JSON for people and automation; optionally enforce core checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if Python, project files or required modules are missing.",
    )
    args = parser.parse_args(argv)

    report = collect_readiness(
        root=PROJECT_ROOT,
        python_supported=sys.version_info[:2] == (3, 13),
        has_module=module_available,
        embedding_cached=embedding_cache_present(),
    )
    print(json.dumps(report, indent=2))

    return 1 if args.strict and not report["core_checks_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
