"""Configuration-driven plugin loading with no domain-specific branching."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any


@dataclass(frozen=True, slots=True)
class PluginSpec:
    """A dotted Python entry point and constructor parameters."""

    entrypoint: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PluginSpec":
        entrypoint = payload.get("entrypoint")
        if not isinstance(entrypoint, str) or ":" not in entrypoint:
            raise ValueError("plugin entrypoint must use 'module:object' syntax")
        params = payload.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("plugin params must be an object")
        return cls(entrypoint=entrypoint, params=params)


def load_object(entrypoint: str) -> Any:
    """Load an object from ``package.module:ObjectName``."""

    module_name, separator, object_name = entrypoint.partition(":")
    if not separator or not module_name or not object_name:
        raise ValueError("entrypoint must use 'module:object' syntax")
    module = import_module(module_name)
    try:
        return getattr(module, object_name)
    except AttributeError as exc:
        raise ImportError(f"{object_name!r} was not found in {module_name!r}") from exc


def instantiate(spec: PluginSpec | dict[str, Any], **overrides: Any) -> Any:
    """Instantiate any configured class without special-casing plugin types."""

    normalized = spec if isinstance(spec, PluginSpec) else PluginSpec.from_dict(spec)
    constructor = load_object(normalized.entrypoint)
    params = {**normalized.params, **overrides}
    return constructor(**params)
