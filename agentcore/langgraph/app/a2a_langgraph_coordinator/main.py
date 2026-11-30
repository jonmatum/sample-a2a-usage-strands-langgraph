"""Account-free LangGraph A2A coordinator template for AgentCore Runtime.

What this template demonstrates:

* IAM-secured delegation: the coordinator signs a call to a remote A2A
  specialist runtime with its execution-role credentials (SigV4).
* Required AgentCard discovery through the AgentCore `GetAgentCard` API. If the
  call fails or the card is unusable, the task fails before any delegation.
* Named artifacts: the specialist's JSON-RPC response is parsed, and each remote
  artifact is re-emitted under its own name next to `coordinator-brief`.
* `input-required` and resume: if the specialist asks for input, the coordinator
  task enters `input-required` and quotes the request. A follow-up message on the
  same coordinator task and context resumes the same remote task, using the
  remote task ID, remote context ID, and AgentCore `runtimeSessionId` recorded
  in `RemoteLinkStore`.
* Failure handling: a JSON-RPC error, a failed remote task, a missing link, or
  any exception inside the graph moves the coordinator task to `failed`.

Limit: the link store is in-process memory, so resume only works while the
coordinator's own AgentCore runtime session (microVM) is alive. See
`agentcore/README.md` for the session lifetime limits.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TypedDict

import boto3
from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part
from bedrock_agentcore.runtime import serve_a2a
from langchain_aws import ChatBedrock
from langgraph.graph import END, START, StateGraph
from remote_a2a import (
    COORDINATOR_BRIEF_ARTIFACT,
    STATE_COMPLETED,
    STATE_INPUT_REQUIRED,
    RemoteLink,
    RemoteLinkStore,
    RemoteResult,
    RemoteSpecialistError,
    build_message_send_request,
    new_runtime_session_id,
    parse_remote_response,
    validate_agent_card,
)

logger = logging.getLogger(__name__)

MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5")
REMOTE_SPECIALIST_RUNTIME_ARN = os.environ.get("REMOTE_SPECIALIST_RUNTIME_ARN", "")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
# URL advertised in this coordinator's AgentCard. `serve_a2a` reads the same
# AGENTCORE_RUNTIME_URL variable and overwrites the card URL with it, so the
# localhost default only applies to local runs. AgentCore serves A2A on port 9000.
RUNTIME_URL = os.environ.get("AGENTCORE_RUNTIME_URL", "http://localhost:9000/")
model = ChatBedrock(model_id=MODEL_ID, max_tokens=512)


# Coordinator task ID -> where the matching remote task lives. See RemoteLinkStore
# for why this is plain process memory and what that limits.
links = RemoteLinkStore()


class CoordinatorState(TypedDict, total=False):
    question: str
    session_id: str  # AgentCore runtimeSessionId used for every call to the specialist
    link: RemoteLink | None  # set when this turn resumes an existing remote task
    brief: str
    remote_card_name: str
    remote: RemoteResult


def require_remote_arn() -> str:
    if not REMOTE_SPECIALIST_RUNTIME_ARN:
        raise RuntimeError("Set REMOTE_SPECIALIST_RUNTIME_ARN locally before deploying this coordinator.")
    return REMOTE_SPECIALIST_RUNTIME_ARN


def discover_remote_card(session_id: str) -> str:
    """Fetch the specialist's AgentCard through AgentCore and return its name.

    Discovery is required: an API error or an unusable card raises
    `RemoteSpecialistError`, which fails the coordinator task before any
    delegation happens.
    """
    arn = require_remote_arn()
    try:
        client = boto3.client("bedrock-agentcore", region_name=AWS_REGION)
        response = client.get_agent_card(
            agentRuntimeArn=arn,
            qualifier="DEFAULT",
            runtimeSessionId=session_id,
        )
    except Exception as exc:
        raise RemoteSpecialistError(f"AgentCard discovery failed: {exc}") from exc
    return validate_agent_card(response)


def invoke_remote_specialist(
    text: str,
    session_id: str,
    task_id: str | None = None,
    context_id: str | None = None,
) -> RemoteResult:
    """Delegate through AgentCore Runtime using execution-role SigV4 credentials.

    `session_id` is sent as `runtimeSessionId`. Reusing it is what routes a resume
    to the specialist session that holds the remote task.
    """
    client = boto3.client("bedrock-agentcore", region_name=AWS_REGION)
    response = client.invoke_agent_runtime(
        agentRuntimeArn=require_remote_arn(),
        runtimeSessionId=session_id,
        payload=build_message_send_request(text, task_id, context_id),
        qualifier="DEFAULT",
    )
    raw = b"".join(response.get("response", [])).decode("utf-8")
    return parse_remote_response(raw)


async def write_brief(state: CoordinatorState) -> dict:
    """Use LangGraph's model node to produce a concise specialist handoff."""
    response = await model.ainvoke(
        [
            ("system", "Write a concise architecture question for a remote specialist."),
            ("user", state["question"]),
        ]
    )
    return {"brief": str(response.content)}


async def discover(state: CoordinatorState) -> dict:
    """Look up the remote AgentCard without blocking the async graph loop."""
    return {"remote_card_name": await asyncio.to_thread(discover_remote_card, state["session_id"])}


async def delegate(state: CoordinatorState) -> dict:
    """Start a new remote task without blocking the async graph loop."""
    remote = await asyncio.to_thread(invoke_remote_specialist, state["brief"], state["session_id"])
    return {"remote": remote}


async def resume(state: CoordinatorState) -> dict:
    """Send the caller's follow-up to the same remote task, context, and session."""
    link = state["link"]
    remote = await asyncio.to_thread(
        invoke_remote_specialist,
        state["question"],
        link.runtime_session_id,
        link.remote_task_id,
        link.remote_context_id,
    )
    return {"remote": remote}


def route_start(state: CoordinatorState) -> str:
    """A follow-up on a known coordinator task resumes; anything else starts fresh."""
    return "resume" if state.get("link") else "write_brief"


builder = StateGraph(CoordinatorState)
builder.add_node("write_brief", write_brief)
builder.add_node("discover", discover)
builder.add_node("delegate", delegate)
builder.add_node("resume", resume)
builder.add_conditional_edges(START, route_start, {"resume": "resume", "write_brief": "write_brief"})
builder.add_edge("write_brief", "discover")
builder.add_edge("discover", "delegate")
builder.add_edge("delegate", END)
builder.add_edge("resume", END)
graph = builder.compile()


class LangGraphA2AExecutor(AgentExecutor):
    """Expose the LangGraph coordinator as an authenticated A2A server."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)

        # Any failure below must end the task in `failed`; an exception that
        # escapes would leave the caller's task non-terminal.
        try:
            question = context.get_user_input()
            if not isinstance(question, str) or not question.strip():
                raise ValueError("A2A coordinator input must contain a non-empty text prompt.")

            link = None
            if context.current_task is not None:
                # A follow-up on an existing coordinator task. Never start a new
                # remote task here: a missing link means the remote task cannot be
                # continued, and the caller must be told.
                link = links.get(task.id)
                if link is None or link.coordinator_context_id != task.context_id:
                    raise RemoteSpecialistError(
                        "No remote specialist task is recorded for this coordinator task. The link is "
                        "kept in memory only for the life of this runtime session, which ends after "
                        "the idle timeout or maximum lifetime. Start a new task."
                    )

            await updater.start_work()
            result = await graph.ainvoke(
                {
                    "question": question,
                    "link": link,
                    "session_id": link.runtime_session_id if link else new_runtime_session_id(),
                }
            )
            await self._publish(updater, task, result)
        except Exception as exc:
            logger.exception("Coordinator task failed")
            links.discard(task.id)
            await updater.failed(updater.new_agent_message([Part(text=f"{type(exc).__name__}: {exc}")]))

    async def _publish(self, updater: TaskUpdater, task, result: CoordinatorState) -> None:
        """Turn the remote task state into coordinator artifacts and a coordinator state."""
        remote = result["remote"]
        if result.get("brief"):  # only on the first turn; a resume has no new brief
            await updater.add_artifact([Part(text=result["brief"])], name=COORDINATOR_BRIEF_ARTIFACT)

        if remote.state == STATE_INPUT_REQUIRED:
            if not remote.task_id or not remote.context_id:
                raise RemoteSpecialistError(
                    "Specialist requested input but returned no task or context ID, so it cannot be resumed."
                )
            # Record where the remote task lives, then surface the pause on our own task.
            links.put(
                task.id,
                RemoteLink(
                    coordinator_context_id=task.context_id,
                    remote_task_id=remote.task_id,
                    remote_context_id=remote.context_id,
                    runtime_session_id=result["session_id"],
                ),
            )
            await updater.requires_input(
                updater.new_agent_message(
                    [Part(text=f"Specialist requests input: {remote.status_text or '(no message)'}")]
                )
            )
            return

        if remote.state != STATE_COMPLETED:
            raise RemoteSpecialistError(f"Specialist task is in unexpected state {remote.state!r}.")

        # Remote artifacts are published once, when the remote task completes, so a
        # resumed task never re-emits artifacts it already published.
        for artifact in remote.artifacts:
            await updater.add_artifact([Part(text=artifact.text)], name=artifact.name)
        links.discard(task.id)
        card = f"; card={result['remote_card_name']}" if result.get("remote_card_name") else ""
        await updater.complete(
            updater.new_agent_message(
                [
                    Part(
                        text=(
                            f"Remote task {remote.task_id} {remote.state}{card}; "
                            f"{len(remote.artifacts)} artifact(s) re-emitted."
                        )
                    )
                ]
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.current_task is not None:
            await TaskUpdater(event_queue, context.current_task.id, context.current_task.context_id).cancel()


card = AgentCard(
    name="A2A LangGraph Coordinator",
    description="A LangGraph coordinator that delegates to a remote A2A specialist.",
    version="0.1.0",
    capabilities=AgentCapabilities(streaming=True),
    skills=[
        AgentSkill(
            id="coordinate-architecture-question",
            name="Coordinate architecture question",
            description="Writes a specialist brief and delegates through AgentCore Runtime.",
            tags=["a2a", "langgraph", "agentcore"],
        )
    ],
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", protocol_version="1.0", url=RUNTIME_URL)],
)

if __name__ == "__main__":
    # AgentCore provides the AWS_IAM boundary; this is not a public unauthenticated server.
    serve_a2a(LangGraphA2AExecutor(), card)
