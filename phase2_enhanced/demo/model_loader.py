"""Dashboard model availability and loading helpers."""

from pathlib import Path
from typing import Any

from phase2_enhanced.config import MODEL_PATHS
from phase2_enhanced.evaluation.common_evaluator import load_agent


def available_models() -> dict[str, Path]:
    return {name: path for name, path in MODEL_PATHS.items() if path.is_file()}


def load_model(algorithm: str) -> Any:
    return load_agent(algorithm)
