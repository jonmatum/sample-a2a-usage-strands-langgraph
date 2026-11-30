"""In-process end-to-end tests: LangGraph coordinator against the real A2A app.

`httpx.ASGITransport` routes the coordinator's HTTP calls straight into the
Starlette app, so no port or second terminal is needed.
"""

from __future__ import annotations

import contextlib
import io
import unittest
from collections.abc import AsyncIterator

import httpx
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState, TextPart
from a2a.utils import new_agent_text_message, new_task

from talk.langgraph_researcher import (
    LangGraphA2AResearcher,
    artifact_text,
    latest_task_state,
    print_events,
)
from talk.strands_analyst import build_app

ENDPOINT = "http://testserver"


@contextlib.asynccontextmanager
async def client_for(app) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=15.0) as client:
        yield client


def artifact_names(events: list[dict]) -> list[str]:
    return [e["artifact"]["name"] for e in events if e.get("kind") == "artifact-update"]


class _Stub(AgentExecutor):
    """Base stub: subclasses decide which final state the remote task reaches."""

    final_state = TaskState.completed

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        if self.final_state == TaskState.completed:
            await updater.add_artifact(
                name="only-artifact",
                parts=[TextPart(text="done")],
            )
        await updater.update_status(
            self.final_state,
            message=new_agent_text_message("stub"),
            final=True,
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        return None


class CompletesWithoutInputExecutor(_Stub):
    """Mimics Bedrock mode: StrandsA2AExecutor never asks for input."""


class FailingExecutor(_Stub):
    final_state = TaskState.failed


class CanceledExecutor(_Stub):
    final_state = TaskState.canceled


class RehearsalLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_lifecycle_against_rehearsal_specialist(self) -> None:
        app = build_app(model_mode="rehearsal", allowed_hosts=["testserver", "127.0.0.1"])
        async with client_for(app) as client:
            with contextlib.redirect_stdout(io.StringIO()):
                result = await LangGraphA2AResearcher(client).run(ENDPOINT)

        self.assertEqual(result["card"].name, "Strands A2A Specialist")
        # First exchange stopped at input-required.
        self.assertEqual(latest_task_state(result["first_events"]), "input-required")
        self.assertEqual(artifact_names(result["first_events"]), [])
        # The resume used the same task and context.
        resumed_task_ids = {
            e["id"] if e["kind"] == "task" else e["taskId"]
            for e in result["final_events"]
            if e["kind"] in ("task", "status-update", "artifact-update")
        }
        self.assertEqual(resumed_task_ids, {result["task_id"]})
        resumed_contexts = {
            e["contextId"] for e in result["final_events"] if e["kind"] in ("task", "status-update", "artifact-update")
        }
        self.assertEqual(resumed_contexts, {result["context_id"]})
        # Three named artifacts and a completed final state.
        self.assertEqual(
            artifact_names(result["final_events"]),
            ["architecture-rationale", "cdk-guidance", "decision-summary"],
        )
        self.assertEqual(result["remote_state"], "completed")
        self.assertNotIn("error", result)


class ConditionalRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def run_with(self, executor: AgentExecutor):
        app = build_app(allowed_hosts=["testserver", "127.0.0.1"], executor_override=executor)
        async with client_for(app) as client:
            with contextlib.redirect_stdout(io.StringIO()):
                return await LangGraphA2AResearcher(client).run(ENDPOINT)

    async def test_completed_without_input_required_goes_straight_to_end(self) -> None:
        result = await self.run_with(CompletesWithoutInputExecutor())

        self.assertEqual(result["remote_state"], "completed")
        self.assertEqual(artifact_names(result["first_events"]), ["only-artifact"])
        self.assertNotIn("final_events", result)  # resume_task never ran
        self.assertNotIn("error", result)

    async def test_failed_remote_task_routes_to_error_node(self) -> None:
        result = await self.run_with(FailingExecutor())

        self.assertEqual(result["remote_state"], "failed")
        self.assertIn("failed", result["error"])
        self.assertNotIn("final_events", result)

    async def test_canceled_remote_task_routes_to_error_node(self) -> None:
        result = await self.run_with(CanceledExecutor())

        self.assertEqual(result["remote_state"], "canceled")
        self.assertIn("canceled", result["error"])


class _ResumeFails(_Stub):
    """Asks for input, then fails after the resume."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        state = TaskState.input_required if context.current_task is None else TaskState.failed
        await updater.update_status(state, message=new_agent_text_message("x"), final=True)


class ResumeVerificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_that_does_not_complete_is_reported_as_error(self) -> None:
        app = build_app(allowed_hosts=["testserver", "127.0.0.1"], executor_override=_ResumeFails())
        async with client_for(app) as client:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                result = await LangGraphA2AResearcher(client).run(ENDPOINT)

        self.assertEqual(result["remote_state"], "failed")
        self.assertIn("error", result)
        self.assertNotIn("final artifacts", out.getvalue())


class RenderingTests(unittest.TestCase):
    def test_artifact_text_handles_empty_multi_and_non_text_parts(self) -> None:
        self.assertEqual(artifact_text({"parts": []}), "")
        self.assertEqual(
            artifact_text({"parts": [{"kind": "text", "text": "a"}, {"kind": "text", "text": "b"}]}), "a b"
        )
        self.assertEqual(artifact_text({"parts": [{"kind": "data", "data": {}}]}), "<data part>")

    def test_print_events_survives_an_artifact_without_parts(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_events([{"kind": "artifact-update", "artifact": {"name": "empty", "parts": []}}])

        self.assertIn("[artifact] empty:", out.getvalue())


if __name__ == "__main__":
    unittest.main()
