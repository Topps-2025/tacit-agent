"""Provider-neutral, constrained LLM integration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def load_env_file(path: str | Path, overwrite: bool = False) -> None:
    """Load simple KEY=VALUE entries without adding a runtime dependency."""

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


@dataclass(slots=True)
class OpenAICompatibleChatClient:
    """Minimal chat-completions client configured entirely at runtime."""

    base_url: str
    model: str
    api_key_env: str
    env_file: str | None = None
    timeout_seconds: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 800

    def _api_key(self) -> str:
        if self.env_file:
            load_env_file(self.env_file)
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"missing API key environment variable: {self.api_key_env}"
            )
        return api_key

    def complete(
        self,
        messages: list[dict[str, str]],
        require_json: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if require_json:
            payload["response_format"] = {"type": "json_object"}
        request = Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {error_body[:500]}") from exc
        except URLError as exc:
            raise RuntimeError(f"LLM connection failed: {exc.reason}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM response does not contain assistant content") from exc
        return {
            "model": body.get("model", self.model),
            "content": content,
            "usage": body.get("usage", {}),
            "request_id": body.get("id"),
        }


@dataclass(slots=True)
class StructuredActionProposer:
    """Use an LLM only to rank valid action IDs under a strict schema."""

    client: OpenAICompatibleChatClient

    def propose(
        self,
        context: dict[str, Any],
        actions: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        limit: int = 3,
    ) -> dict[str, Any]:
        valid_ids = {str(action["id"]) for action in actions}
        prompt = {
            "task": "Rank valid research actions for the supplied context.",
            "constraints": [
                "Use only action IDs from the catalog.",
                "Do not claim access to test outcomes.",
                "Return JSON with keys ranked_action_ids and hypothesis.",
            ],
            "context": context,
            "action_catalog": actions,
            "training_validation_evidence": evidence,
            "limit": limit,
        }
        response = self.client.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a constrained research-action proposer. "
                        "You cannot execute code or modify evaluation rules."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            require_json=True,
        )
        try:
            parsed = json.loads(response["content"])
        except json.JSONDecodeError as exc:
            raise ValueError("LLM did not return valid JSON") from exc
        ranked = parsed.get("ranked_action_ids")
        if not isinstance(ranked, list) or not ranked:
            raise ValueError("LLM response must contain ranked_action_ids")
        normalized = [str(action_id) for action_id in ranked[:limit]]
        invalid = sorted(set(normalized).difference(valid_ids))
        if invalid:
            raise ValueError(f"LLM proposed unknown action IDs: {invalid}")
        return {
            "ranked_action_ids": normalized,
            "hypothesis": str(parsed.get("hypothesis", "")),
            "model": response["model"],
            "usage": response["usage"],
            "request_id": response["request_id"],
        }
