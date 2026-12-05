"""Configuration loading and validation."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any


_ENV_MARKER = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")


def load_env_file(path: str | Path, overwrite: bool = False) -> None:
    """Load simple UTF-8 ``KEY=VALUE`` entries without another dependency."""

    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (overwrite or key not in os.environ):
            os.environ[key] = value


def _load_nearest_env(config_path: Path) -> None:
    candidates = [config_path.parent, *config_path.parents[1:], Path.cwd()]
    visited: set[Path] = set()
    for directory in candidates:
        resolved = directory.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)
        env_path = resolved / ".env"
        local_env_path = resolved / ".env.local"
        if env_path.exists() or local_env_path.exists():
            load_env_file(env_path)
            load_env_file(local_env_path, overwrite=True)
            return


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    missing: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        replacement = os.environ.get(name)
        if replacement is None:
            missing.add(name)
            return match.group(0)
        return replacement

    expanded = _ENV_MARKER.sub(replace, value)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"missing configuration environment variables: {names}")
    return expanded


def load_json(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    _load_nearest_env(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("top-level configuration must be an object")
    return _expand_environment(payload)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge nested configuration objects without mutating either input."""

    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def require_keys(payload: dict[str, Any], keys: tuple[str, ...], scope: str) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"missing required keys in {scope}: {names}")
