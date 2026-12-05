import json

import pytest

from tacit_agent.llm import StructuredActionProposer


class FakeClient:
    def __init__(self, ranked_action_ids: list[str]) -> None:
        self.ranked_action_ids = ranked_action_ids

    def complete(self, messages: list[dict[str, str]], require_json: bool) -> dict:
        assert require_json is True
        return {
            "model": "fake-model",
            "content": json.dumps(
                {
                    "ranked_action_ids": self.ranked_action_ids,
                    "hypothesis": "test hypothesis",
                }
            ),
            "usage": {},
            "request_id": "fake-request",
        }


def test_structured_proposer_accepts_only_catalog_actions() -> None:
    proposer = StructuredActionProposer(FakeClient(["action-b", "action-a"]))
    result = proposer.propose(
        context={"id": "context"},
        actions=[{"id": "action-a"}, {"id": "action-b"}],
        evidence=[],
        limit=1,
    )
    assert result["ranked_action_ids"] == ["action-b"]


def test_structured_proposer_rejects_unknown_action() -> None:
    proposer = StructuredActionProposer(FakeClient(["invented-action"]))
    with pytest.raises(ValueError, match="unknown action"):
        proposer.propose(
            context={"id": "context"},
            actions=[{"id": "action-a"}],
            evidence=[],
        )
