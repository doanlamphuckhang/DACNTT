"""Centralized configuration loader for experiment parameters, domain lexicons, and LLM system prompts."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def config_dir() -> Path:
    """Return the active config directory (overridable via `DACNTT_CONFIG_DIR` for ablations or other specialties)."""
    override = os.environ.get("DACNTT_CONFIG_DIR")
    return Path(override) if override else CONFIG_DIR


@lru_cache(maxsize=8)
def load_json_config(filename: str, directory: str | None = None) -> dict[str, Any]:
    """Load a UTF-8 JSON configuration file from `configs/` (cached per directory & filename)."""
    base = Path(directory) if directory else config_dir()
    path = base / filename
    return json.loads(path.read_text(encoding="utf-8"))


def load_experiment_config() -> dict[str, Any]:
    """Load experiment hyperparameters, pinned model revisions, retrieval and agentic RAG settings."""
    return load_json_config("experiment.json", str(config_dir()))


def load_domain_lexicon() -> dict[str, Any]:
    """Load specialty-specific medical lexicon (abbreviations, drugs, units, opposites, compound terms)."""
    return load_json_config("domain_lexicon.json", str(config_dir()))


def load_prompts(section: str | None = None) -> dict[str, Any]:
    """Load externalized LLM system prompts from `configs/prompts.json` (optionally scoped to one section)."""
    data = load_json_config("prompts.json", str(config_dir()))
    return data[section] if section else data
