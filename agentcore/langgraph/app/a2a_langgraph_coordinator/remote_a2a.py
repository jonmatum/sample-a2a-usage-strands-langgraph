"""Helpers for calling a remote A2A specialist through AgentCore Runtime.

This module has no LangGraph, Bedrock model, or a2a-sdk dependency. It builds
the JSON-RPC request, parses the specialist's response, and classifies the
result, so it can be unit tested without AWS access.

Wire format note: the specialist template runs a2a-sdk 0.3.x, so requests use the
0.3 JSON-RPC method `message/send` and `kind`-tagged parts. The coordinator
itself runs a2a-sdk 1.x, where `bedrock_agentcore.runtime.serve_a2a` enables the
SDK's 0.3 compatibility layer on the same endpoint. See agentcore/README.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

# The one artifact the coordinator creates itself. Every other artifact is
# re-emitted from the remote specialist under the name the specialist chose.
COORDINATOR_BRIEF_ARTIFACT = "coordinator-brief"

# Remote task states, normalised to the lowercase-hyphen spelling used on the
# 0.3 wire. See `normalize_state`.
STATE_COMPLETED = "completed"
STATE_INPUT_REQUIRED = "input-required"
FAILURE_STATES = frozenset({"failed", "canceled", "rejected"})


class RemoteSpecialistError(RuntimeError):
    """The remote specialist returned a JSON-RPC error or a failed task."""


@dataclass(frozen=True)
class RemoteLink:
    """Where a coordinator task lives on the specialist side.

    Resuming a remote task needs all three values: the remote task and context
    IDs identify the A2A task, and the runtime session ID routes the request to
    the AgentCore session (microVM) whose memory holds that task.
    """

    coordinator_context_id: str
    remote_task_id: str
    remote_context_id: str
    runtime_session_id: str


class RemoteLinkStore:
    """In-process map from coordinator task ID to `RemoteLink`.

    This is deliberately plain memory. It lives exactly as long as the
    coordinator's AgentCore runtime session (microVM): it is lost when the
    session is idle longer than `idleRuntimeSessionTimeout` (default 15 minutes),
    reaches `maxLifetime` (default 8 hours), is stopped, or is replaced on an
    unhealthy host. The coordinator's own A2A task store is in-memory too, so
    the task and its link disappear together. A lookup that misses must be
    reported to the caller, never papered over with a new remote task.
    """

    def __init__(self) -> None:
        self._links: dict[str, RemoteLink] = {}

    def put(self, coordinator_task_id: str, link: RemoteLink) -> None:
        self._links[coordinator_task_id] = link

    def get(self, coordinator_task_id: str) -> RemoteLink | None:
        return self._links.get(coordinator_task_id)

    def discard(self, coordinator_task_id: str) -> None:
        self._links.pop(coordinator_task_id, None)

    def __len__(self) -> int:
        return len(self._links)


def new_runtime_session_id() -> str:
    """Return a runtime session ID. AgentCore requires 33 to 256 characters; a UUID4 has 36."""
    return str(uuid4())


@dataclass
class RemoteArtifact:
    name: str
    text: str


@dataclass
class RemoteResult:
    """The parts of a remote A2A task the coordinator cares about."""

    state: str
    task_id: str = ""
    context_id: str = ""
    artifacts: list[RemoteArtifact] = field(default_factory=list)
    status_text: str = ""


def normalize_state(raw_state: str) -> str:
    """Return a task state as lowercase-hyphen text.

    The 0.3 wire uses `input-required`; 1.x enum names look like
    `TASK_STATE_INPUT_REQUIRED`. Accepting both keeps the coordinator working if
    the specialist is upgraded.
    """
    state = raw_state.removeprefix("TASK_STATE_").lower()
    return state.replace("_", "-")


def build_message_send_request(
    text: str,
    task_id: str | None = None,
    context_id: str | None = None,
) -> bytes:
    """Create the JSON-RPC `message/send` payload AgentCore proxies to the specialist.

    Passing `task_id` and `context_id` turns the request into a continuation of
    an existing remote task instead of a new task.
    """
    message: dict[str, Any] = {
        "role": "user",
        "parts": [{"kind": "text", "text": text}],
        "messageId": str(uuid4()),
    }
    if task_id:
        message["taskId"] = task_id
    if context_id:
        message["contextId"] = context_id
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid4()),
        "method": "message/send",
        "params": {"message": message},
    }
    return json.dumps(payload).encode("utf-8")


def validate_agent_card(response: Any) -> str:
    """Return the specialist's name from a `GetAgentCard` response, or raise.

    The API returns the card as an untyped document, so nothing about its shape
    is assumed: the response must be a mapping, `agentCard` must be a mapping (or
    a JSON object in a string), and it must carry a non-empty string `name`.
    """
    card = response.get("agentCard") if isinstance(response, dict) else None
    if isinstance(card, str):
        try:
            card = json.loads(card)
        except json.JSONDecodeError:
            card = None
    name = card.get("name") if isinstance(card, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise RemoteSpecialistError("GetAgentCard returned an unusable AgentCard: no non-empty 'name'.")
    return name


def _parts_text(parts: list[dict[str, Any]]) -> str:
    return "".join(part.get("text", "") for part in parts)


def parse_remote_response(response_text: str) -> RemoteResult:
    """Parse a specialist's JSON-RPC response into a `RemoteResult`.

    Raises `RemoteSpecialistError` for a JSON-RPC `error`, for a body that is not
    a task, and for a task that ended in a failure state. Any other state,
    including `input-required`, is returned for the caller to decide.
    """
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise RemoteSpecialistError(f"Specialist returned a non-JSON response: {exc}") from exc
    if not isinstance(payload, dict):
        raise RemoteSpecialistError("Specialist returned JSON that is not a JSON-RPC object.")

    if "error" in payload:
        error = payload["error"] or {}
        raise RemoteSpecialistError(f"Specialist JSON-RPC error {error.get('code')}: {error.get('message')}")

    result = payload.get("result")
    if not isinstance(result, dict) or "status" not in result:
        raise RemoteSpecialistError("Specialist response did not contain a task result.")

    status = result["status"]
    status_message = status.get("message") or {}
    parsed = RemoteResult(
        state=normalize_state(str(status.get("state", ""))),
        task_id=str(result.get("id", "")),
        context_id=str(result.get("contextId", "")),
        artifacts=[
            RemoteArtifact(
                name=artifact.get("name") or artifact.get("artifactId", "unnamed-artifact"),
                text=_parts_text(artifact.get("parts", [])),
            )
            for artifact in result.get("artifacts", [])
        ],
        status_text=_parts_text(status_message.get("parts", [])),
    )

    if parsed.state in FAILURE_STATES:
        detail = f": {parsed.status_text}" if parsed.status_text else ""
        raise RemoteSpecialistError(f"Specialist task ended in state {parsed.state!r}{detail}")
    return parsed
