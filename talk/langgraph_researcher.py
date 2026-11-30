"""Local LangGraph A2A coordinator.

Run this in terminal two after `strands_analyst.py` starts in terminal one.
The workflow proves four A2A ideas in a readable order:

1. discover the remote AgentCard;
2. submit a task;
3. route on the remote task state: `input-required` resumes the same
   task/context, `completed` finishes, and failure states stop with an error;
4. receive named artifacts.

The routing is a LangGraph conditional edge, so the same coordinator works with
the deterministic specialist (which asks for a document profile) and with the
Bedrock-backed specialist (which completes without asking).

This local coordinator intentionally does not use an LLM. That keeps the A2A
state machine visible and deterministic. The managed AgentCore coordinator is
the separate Sonnet-backed proof.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any, TypedDict
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.types import AgentCard, Message, Role, TaskState, TextPart
from langgraph.graph import END, START, StateGraph

# The specialist's contract: a message containing this sentinel counts as the
# requested document profile. The coordinator and specialist deliberately do not
# share code, so each side spells the sentinel itself. A test keeps them equal.
DOCUMENT_PROFILE_SENTINEL = "Document profile:"

DEFAULT_PROMPT = "Design a document retrieval architecture for a curated knowledge catalog."
DEFAULT_DOCUMENT_PROFILE = (
    f"{DOCUMENT_PROFILE_SENTINEL} Markdown documents and JSON metadata; 120 curated records; "
    "updated periodically; complete title, summary, category, and author metadata."
)

# Backward-compatible names used by the focused talk-path tests.
QUESTION = DEFAULT_PROMPT
PROFILE = DEFAULT_DOCUMENT_PROFILE


# Remote task states that end the workflow without usable artifacts.
FAILURE_STATES = frozenset(
    {
        TaskState.failed.value,
        TaskState.canceled.value,
        TaskState.rejected.value,
    }
)


class ResearchState(TypedDict, total=False):
    """Only protocol-relevant state crosses LangGraph nodes in the local demo."""

    endpoint: str
    prompt: str
    profile: str
    card: AgentCard
    task_id: str
    context_id: str
    remote_state: str
    first_events: list[dict[str, Any]]
    final_events: list[dict[str, Any]]
    error: str


def build_message(
    text: str,
    task_id: str | None = None,
    context_id: str | None = None,
) -> Message:
    """Create one A2A user message.

    Passing task/context IDs is what turns the second request into a continuation
    rather than a new independent task.
    """
    return Message(
        messageId=str(uuid4()),
        role=Role.user,
        parts=[TextPart(text=text)],
        taskId=task_id,
        contextId=context_id,
    )


def latest_task_state(events: list[dict[str, Any]]) -> str:
    """Return the most recent task state seen in a list of serialized events.

    Both task snapshots and status updates carry `status.state`; the last one wins.
    Returns an empty string when the stream carried no state at all.
    """
    state = ""
    for event in events:
        if event.get("kind") in ("task", "status-update"):
            state = event.get("status", {}).get("state", state)
    return state


async def stream_request(
    card: AgentCard,
    message: Message,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Call the remote A2A server and retain its real task/event stream.

    `http_client` is an injection point: tests pass a client that talks to an
    in-process ASGI app. The caller owns an injected client; otherwise a
    short-lived one is created and closed here.
    """
    owns_client = http_client is None
    client_http = http_client or httpx.AsyncClient(timeout=15.0)
    try:
        client = ClientFactory(ClientConfig(streaming=True, httpx_client=client_http)).create(card)
        events: list[dict[str, Any]] = []
        task_id = ""
        context_id = ""

        async for result in client.send_message(message):
            # A streaming A2A result pairs the task with one incremental update.
            if isinstance(result, tuple):
                task, event = result
                task_id = task_id or task.id
                context_id = context_id or task.context_id
                if not events:
                    events.append(task.model_dump(mode="json"))
                if event is not None:
                    events.append(event.model_dump(mode="json"))
            else:
                events.append(result.model_dump(mode="json"))

        return events, task_id, context_id
    finally:
        if owns_client:
            await client_http.aclose()


def route_after_submit(state: ResearchState) -> str:
    """Choose the next LangGraph node from the remote task state."""
    remote = state.get("remote_state", "")
    if remote == TaskState.input_required.value:
        return "resume_task"
    if remote == TaskState.completed.value:
        return END
    return "report_failure"


def route_after_resume(state: ResearchState) -> str:
    """Only a completed task ends cleanly after a resume."""
    return END if state.get("remote_state") == TaskState.completed.value else "report_failure"


class LangGraphA2AResearcher:
    """A small, explicit LangGraph workflow around a remote A2A specialist."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._http_client = http_client
        builder = StateGraph(ResearchState)

        builder.add_node("discover", self.discover)
        builder.add_node("submit_task", self.submit_task)
        builder.add_node("resume_task", self.resume_task)
        builder.add_node("report_failure", self.report_failure)
        builder.add_edge(START, "discover")
        builder.add_edge("discover", "submit_task")
        # The remote task state decides what happens next. This is the part of
        # A2A that a linear pipeline cannot express.
        builder.add_conditional_edges(
            "submit_task",
            route_after_submit,
            {"resume_task": "resume_task", "report_failure": "report_failure", END: END},
        )
        builder.add_conditional_edges(
            "resume_task",
            route_after_resume,
            {"report_failure": "report_failure", END: END},
        )
        builder.add_edge("report_failure", END)
        self.graph = builder.compile()

    async def discover(self, state: ResearchState) -> ResearchState:
        """Fetch the remote public AgentCard before sending a task."""
        print(f"[discovery] fetching AgentCard from {state['endpoint']}")
        if self._http_client is not None:
            card = await A2ACardResolver(self._http_client, state["endpoint"]).get_agent_card()
        else:
            async with httpx.AsyncClient(timeout=15.0) as http_client:
                card = await A2ACardResolver(http_client, state["endpoint"]).get_agent_card()

        if not card.capabilities.streaming:
            raise RuntimeError("The remote AgentCard does not advertise streaming.")
        print(f"[discovery] found {card.name}; streaming={card.capabilities.streaming}")
        return {"card": card}

    async def submit_task(self, state: ResearchState) -> ResearchState:
        """Send the caller prompt and record the remote task state for routing."""
        print("[task] submitting A2A task")
        events, task_id, context_id = await stream_request(
            state["card"],
            build_message(state["prompt"]),
            self._http_client,
        )
        remote_state = latest_task_state(events)
        print(f"[state] {remote_state or 'unknown'}; task={task_id}; context={context_id}")
        return {
            "first_events": events,
            "task_id": task_id,
            "context_id": context_id,
            "remote_state": remote_state,
        }

    async def resume_task(self, state: ResearchState) -> ResearchState:
        """Continue the exact remote task with the requested document profile."""
        print("[resume] sending document profile on the same task and context")
        events, _, _ = await stream_request(
            state["card"],
            build_message(state["profile"], state["task_id"], state["context_id"]),
            self._http_client,
        )
        remote_state = latest_task_state(events)
        if remote_state == TaskState.completed.value:
            print("[state] remote task completed with final artifacts")
        return {"final_events": events, "remote_state": remote_state}

    async def report_failure(self, state: ResearchState) -> ResearchState:
        """Terminal node for any remote state that cannot produce a result."""
        remote = state.get("remote_state") or "unknown"
        message = f"Remote task ended in state {remote!r} instead of 'completed'."
        print(f"[error] {message}")
        return {"error": message}

    async def run(
        self,
        endpoint: str,
        prompt: str = DEFAULT_PROMPT,
        profile: str = DEFAULT_DOCUMENT_PROFILE,
    ) -> ResearchState:
        return await self.graph.ainvoke({"endpoint": endpoint, "prompt": prompt, "profile": profile})


def artifact_text(artifact: dict[str, Any]) -> str:
    """Join the text parts of an artifact; name non-text parts instead of failing."""
    pieces = [
        part["text"] if "text" in part else f"<{part.get('kind', 'non-text')} part>"
        for part in artifact.get("parts", [])
    ]
    return " ".join(pieces)


def print_events(events: list[dict[str, Any]]) -> None:
    """Render the protocol state changes; this avoids silent pauses in the demo."""
    for event in events:
        if event.get("kind") == "task":
            print(f"[task] {event['id']} — {event['status']['state']}")
        elif event.get("kind") == "status-update":
            print(f"[state] {event['status']['state']}")
        elif event.get("kind") == "artifact-update":
            artifact = event["artifact"]
            print(f"[artifact] {artifact.get('name')}: {artifact_text(artifact)}")


async def main_async(endpoint: str, prompt: str, profile: str) -> None:
    result = await LangGraphA2AResearcher().run(endpoint, prompt, profile)
    card = result["card"]
    print(f"\nAgentCard: {card.name} ({card.url})")
    print("\nFirst A2A exchange")
    print_events(result["first_events"])
    if "final_events" in result:
        print("\nResumed A2A exchange")
        print_events(result["final_events"])
    if result.get("error"):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local LangGraph A2A coordinator")
    parser.add_argument("--endpoint", default="http://127.0.0.1:9000")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Question delegated to the Strands specialist.")
    parser.add_argument(
        "--document-profile",
        default=DEFAULT_DOCUMENT_PROFILE,
        help="Follow-up sent after the specialist returns input-required.",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.endpoint, args.prompt, args.document_profile))


if __name__ == "__main__":
    main()
