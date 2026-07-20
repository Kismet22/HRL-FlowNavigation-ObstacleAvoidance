"""Path helpers for running the paper code inside or outside the parent workspace."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent

_PROCESSING_ENV_VARS = (
    "NAV_PROCESSING_JAVA",
    "PROCESSING_JAVA",
)
_SERVER_ROOT_ENV_VARS = (
    "NAV_SERVER_ROOT",
    "PINBALL_SERVER_ROOT",
)
_SERVER_DIR_ENV_MAP = {
    "PinballCFD_server": ("NAV_PINBALL_SERVER_DIR", "PINBALL_CFD_SERVER_DIR"),
    "PinballCFD_server_new": ("NAV_PINBALL_SERVER_NEW_DIR", "PINBALL_CFD_SERVER_NEW_DIR"),
}
_MODELS_ENV_VARS = (
    "NAV_MODELS_DIR",
    "MODELS_DIR",
)


def repo_path(*parts: str) -> str:
    return str(REPO_ROOT.joinpath(*parts))


def _iter_search_roots():
    yield REPO_ROOT
    for parent in REPO_ROOT.parents:
        yield parent


def _resolve_env_path(env_var_names):
    for env_var_name in env_var_names:
        raw_value = os.environ.get(env_var_name)
        if not raw_value:
            continue
        candidate = Path(raw_value).expanduser()
        if candidate.exists():
            return candidate.resolve()
    return None


def _search_relative_path(*relative_parts: str):
    for root in _iter_search_roots():
        candidate = root.joinpath(*relative_parts)
        if candidate.exists():
            return candidate.resolve()
    return None


def _normalize_models_relative_path(path_like):
    path = Path(path_like)
    parts = list(path.parts)
    if parts[:1] == ["."]:
        parts = parts[1:]
    if parts[:1] == ["models"]:
        parts = parts[1:]
    return Path(*parts)


def resolve_existing_path(path_like, required=True) -> str | None:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        if path.exists():
            return str(path.resolve())
        if required:
            raise FileNotFoundError(f"Path does not exist: {path}")
        return str(path)

    for root in _iter_search_roots():
        candidate = root.joinpath(path)
        if candidate.exists():
            return str(candidate.resolve())

    if required:
        raise FileNotFoundError(f"Path does not exist in repo search roots: {path}")
    return str((REPO_ROOT / path).resolve())


def resolve_models_root(required=True) -> str | None:
    env_path = _resolve_env_path(_MODELS_ENV_VARS)
    if env_path is not None:
        return str(env_path)

    discovered = _search_relative_path("models")
    if discovered is not None:
        return str(discovered)

    if required:
        raise FileNotFoundError(
            "Could not locate a models directory. Set NAV_MODELS_DIR to the checkpoint root "
            "or place a models/ directory in this repo or one of its parent directories."
        )
    return None


def resolve_model_path(path_like, required=True) -> str | None:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        if path.exists():
            return str(path.resolve())
        if required:
            raise FileNotFoundError(f"Model path does not exist: {path}")
        return str(path)

    normalized = _normalize_models_relative_path(path)
    models_root = resolve_models_root(required=required)
    if models_root is None:
        return None

    candidate = Path(models_root).joinpath(normalized)
    if candidate.exists():
        return str(candidate.resolve())
    if required:
        raise FileNotFoundError(f"Model path does not exist: {candidate}")
    return str(candidate)


def resolve_processing_java(required=True) -> str | None:
    env_path = _resolve_env_path(_PROCESSING_ENV_VARS)
    if env_path is not None:
        return str(env_path)

    discovered = shutil.which("processing-java")
    if discovered:
        return str(Path(discovered).resolve())

    for candidate in (
        Path.home() / "processing-4.3" / "processing-java",
        Path.home() / "workspace" / "processing-4.3" / "processing-java",
        Path("/usr/local/bin/processing-java"),
        Path("/usr/bin/processing-java"),
    ):
        if candidate.exists():
            return str(candidate.resolve())

    if required:
        raise FileNotFoundError(
            "Could not locate processing-java. Set NAV_PROCESSING_JAVA or add processing-java "
            "to PATH before launching the CFD server."
        )
    return None


def resolve_server_sketch_dir(sketch_dir_name, required=True) -> str | None:
    env_path = _resolve_env_path(_SERVER_DIR_ENV_MAP.get(sketch_dir_name, ()))
    if env_path is not None:
        return str(env_path)

    for env_var_name in _SERVER_ROOT_ENV_VARS:
        raw_root = os.environ.get(env_var_name)
        if not raw_root:
            continue
        candidate = Path(raw_root).expanduser() / sketch_dir_name
        if candidate.exists():
            return str(candidate.resolve())

    discovered = _search_relative_path(sketch_dir_name)
    if discovered is not None:
        return str(discovered)

    if required:
        raise FileNotFoundError(
            f"Could not locate {sketch_dir_name}. Set NAV_SERVER_ROOT or the specific "
            f"server directory environment variable for {sketch_dir_name}."
        )
    return None


def resolve_server_saved_path(sketch_dir_name, *relative_parts: str, required=True) -> str | None:
    sketch_dir = resolve_server_sketch_dir(sketch_dir_name, required=required)
    if sketch_dir is None:
        return None

    candidate = Path(sketch_dir).joinpath("saved", *relative_parts)
    if candidate.exists():
        return str(candidate.resolve())
    if required:
        raise FileNotFoundError(f"Saved server asset does not exist: {candidate}")
    return str(candidate)
