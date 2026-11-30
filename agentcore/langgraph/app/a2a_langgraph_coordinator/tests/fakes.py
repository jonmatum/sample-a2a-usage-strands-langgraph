"""Shared test doubles: a fake AgentCore data-plane client and canned specialist responses."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest import mock

import main
from remote_a2a import RemoteLinkStore

# Failure tests trigger the coordinator's expected error logging; keep test output readable.
logging.getLogger(main.logger.name).setLevel(logging.CRITICAL)


def task_body(
    state: str,
    artifacts: list[tuple[str, str]] | None = None,
    status_text: str = "",
    task_id: str = "remote-task-1",
    context_id: str = "remote-ctx-1",
) -> str:
    status: dict = {"state": state}
    if status_text:
        status["message"] = {"role": "agent", "parts": [{"kind": "text", "text": status_text}]}
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "kind": "task",
                "id": task_id,
                "contextId": context_id,
                "status": status,
                "artifacts": [
                    {"artifactId": f"id-{n}", "name": n, "parts": [{"kind": "text", "text": t}]}
                    for n, t in (artifacts or [])
                ],
            },
        }
    )


def error_body(code: int, message: str) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": code, "message": message}})


class FakeAgentCore:
    """Stands in for the boto3 `bedrock-agentcore` client; no AWS access."""

    def __init__(self, responses: list[str], card: object = None) -> None:
        self.responses = list(responses)
        self.card = {"agentCard": {"name": "Specialist"}} if card is None else card
        self.invocations: list[dict] = []
        self.card_calls: list[dict] = []
        self.card_error: Exception | None = None

    def get_agent_card(self, **kwargs):
        self.card_calls.append(kwargs)
        if self.card_error:
            raise self.card_error
        return self.card

    def invoke_agent_runtime(self, **kwargs):
        self.invocations.append(kwargs)
        return {"response": [self.responses.pop(0).encode("utf-8")]}

    def payload(self, index: int) -> dict:
        return json.loads(self.invocations[index]["payload"])["params"]["message"]


def patched_environment(fake: FakeAgentCore):
    """Patch everything `main` reaches outside the process. Returns a list of started patchers."""
    model = mock.AsyncMock()
    model.ainvoke.return_value = SimpleNamespace(content="the brief")
    return [
        mock.patch.object(main, "REMOTE_SPECIALIST_RUNTIME_ARN", "arn:placeholder:runtime/specialist"),
        mock.patch.object(main.boto3, "client", return_value=fake),
        mock.patch.object(main, "model", model),
        mock.patch.object(main, "links", RemoteLinkStore()),
    ]
