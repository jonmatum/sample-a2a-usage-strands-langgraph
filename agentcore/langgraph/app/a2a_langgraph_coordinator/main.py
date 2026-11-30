"""Account-free LangGraph A2A coordinator template for AgentCore Runtime.

What this template demonstrates:

* IAM-secured delegation: the coordinator signs a call to a remote A2A
  specialist runtime with its execution-role credentials (SigV4).
* AgentCard discovery through the AgentCore `GetAgentCard` API.
* Named artifacts: the specialist's JSON-RPC response is parsed, and each remote
  artifact is re-emitted under its own name next to `coordinator-brief`.
* Failure handling: a JSON-RPC error, a failed remote task, or any exception
  inside the graph moves the coordinator task to `failed` with a message.

What it does not demonstrate: the `input-required` pause and same-task resume.
That lifecycle is shown by the local demo in `talk/`. This template is stateless
and uses one non-streaming `message/send`, so a remote `input-required` is
reported to the caller as a failure that quotes the specialist's request.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TypedDict
from uuid import uuid4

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
    RemoteResult,
    RemoteSpecialistError,
    build_message_send_request,
    parse_remote_response,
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


class CoordinatorState(TypedDict, total=False):
    question: str
    brief: str
    remote_card_name: str
    remote: RemoteResult


def require_remote_arn() -> str:
    if not REMOTE_SPECIALIST_RUNTIME_ARN:
        raise RuntimeError("Set REMOTE_SPECIALIST_RUNTIME_ARN locally before deploying this coordinator.")
    return REMOTE_SPECIALIST_RUNTIME_ARN


def discover_remote_card() -> str:
    """Fetch the specialist's AgentCard through AgentCore and return its name.

    Discovery is best effort in this template: if the call fails (for example the
    role lacks `bedrock-agentcore:GetAgentCard`), the coordinator logs a warning
    and still delegates. Make it fatal if your design requires a verified card.
    """
    try:
        client = boto3.client("bedrock-agentcore", region_name=AWS_REGION)
        response = client.get_agent_card(
            agentRuntimeArn=require_remote_arn(),
            qualifier="DEFAULT",
            runtimeSessionId=str(uuid4()),
        )
        return str(response.get("agentCard", {}).get("name", "unnamed-agent"))
    except Exception:  # noqa: BLE001 - discovery must not block delegation
        logger.warning("AgentCard discovery failed; continuing without it.", exc_info=True)
        return ""


def invoke_remote_specialist(question: str) -> RemoteResult:
    """Delegate through AgentCore Runtime using execution-role SigV4 credentials."""
    client = boto3.client("bedrock-agentcore", region_name=AWS_REGION)
    response = client.invoke_agent_runtime(
        agentRuntimeArn=require_remote_arn(),
        runtimeSessionId=str(uuid4()),
        payload=build_message_send_request(question),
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
    return {"remote_card_name": await asyncio.to_thread(discover_remote_card)}


async def delegate(state: CoordinatorState) -> dict:
    """Run the remote A2A invocation without blocking the async graph loop."""
    return {"remote": await asyncio.to_thread(invoke_remote_specialist, state["brief"])}


builder = StateGraph(CoordinatorState)
builder.add_node("write_brief", write_brief)
builder.add_node("discover", discover)
builder.add_node("delegate", delegate)
builder.add_edge(START, "write_brief")
builder.add_edge("write_brief", "discover")
builder.add_edge("discover", "delegate")
builder.add_edge("delegate", END)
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

            await updater.start_work()
            result = await graph.ainvoke({"question": question})
            await self._publish(updater, result)
        except Exception as exc:  # noqa: BLE001 - convert every failure to a task state
            logger.exception("Coordinator task failed")
            await updater.failed(updater.new_agent_message([Part(text=f"{type(exc).__name__}: {exc}")]))

    async def _publish(self, updater: TaskUpdater, result: CoordinatorState) -> None:
        """Turn the remote task into coordinator artifacts and a final state."""
        remote = result["remote"]
        if remote.state == STATE_INPUT_REQUIRED:
            # Round-tripping input-required needs persisted remote task IDs, which
            # this stateless template does not keep. Report it instead of hiding it.
            raise RemoteSpecialistError(
                "Specialist requested more input, which this template cannot resume: "
                f"{remote.status_text or '(no message)'}"
            )
        if remote.state != STATE_COMPLETED:
            raise RemoteSpecialistError(f"Specialist task is in unexpected state {remote.state!r}.")

        await updater.add_artifact([Part(text=result["brief"])], name=COORDINATOR_BRIEF_ARTIFACT)
        for artifact in remote.artifacts:
            await updater.add_artifact([Part(text=artifact.text)], name=artifact.name)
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
