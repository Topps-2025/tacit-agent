"""A lightweight, serializable research-provenance graph."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ResearchGraph:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges: list[dict[str, Any]] = field(default_factory=list)

    def add_node(self, node_id: str, node_type: str, **attributes: Any) -> None:
        existing = self.nodes.get(node_id)
        payload = {"id": node_id, "type": node_type, **attributes}
        if existing is not None and existing != payload:
            raise ValueError(f"node {node_id!r} already exists with different content")
        self.nodes[node_id] = payload

    def add_edge(
        self, source: str, target: str, relation: str, **attributes: Any
    ) -> None:
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("both edge endpoints must exist")
        payload = {
            "source": source,
            "target": target,
            "relation": relation,
            **attributes,
        }
        if payload not in self.edges:
            self.edges.append(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [self.nodes[key] for key in sorted(self.nodes)],
            "edges": sorted(
                self.edges,
                key=lambda item: (item["source"], item["target"], item["relation"]),
            ),
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
