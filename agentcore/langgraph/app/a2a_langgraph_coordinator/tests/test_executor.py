"""Executor tests: the real graph and executor run; AWS and Bedrock calls are fakes."""

from __future__ import annotations

import os
import unittest
from contextlib import ExitStack
from unittest import mock

# Importing main builds a ChatBedrock client object; it needs a Region but no credentials.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_REGION", "us-east-1")

import main  # noqa: E402
from a2a.helpers import new_text_message  # noqa: E402
from a2a.types import Role, Task, TaskState  # noqa: E402
from fakes import FakeAgentCore, error_body, patched_environment, task_body  # noqa: E402

ART = [("architecture-rationale", "R"), ("cdk-guidance", "C")]


class FakeQueue:
    def __init__(self) -> None:
        self.events: list = []

    async def enqueue_event(self, event) -> None:
        self.events.append(event)

    @property
    def task(self) -> Task:
        return next(e for e in self.events if isinstance(e, Task))

    def final_status(self):
        return [e for e in self.events if hasattr(e, "status") and hasattr(e, "task_id")][-1].status

    def final_text(self) -> str:
        return self.final_status().message.parts[0].text

    def artifact_names(self) -> list[str]:
        return [e.artifact.name for e in self.events if hasattr(e, "artifact")]


def first_turn_context(text: str | None = "design something"):
    context = mock.Mock()
    context.current_task = None
    context.message = new_text_message("hi", role=Role.ROLE_USER)
    context.get_user_input.return_value = text
    return context


def follow_up_context(task: Task, text: str = "Document profile: 120 records"):
    context = mock.Mock()
    context.current_task = task
    context.message = new_text_message(text, role=Role.ROLE_USER, task_id=task.id, context_id=task.context_id)
    context.get_user_input.return_value = text
    return context


class ExecutorTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def environment(self, responses: list[str], card: object = None) -> FakeAgentCore:
        fake = FakeAgentCore(responses, card)
        for patcher in patched_environment(fake):
            self.stack.enter_context(patcher)
        return fake

    async def run_turn(self, context) -> FakeQueue:
        queue = FakeQueue()
        await main.LangGraphA2AExecutor().execute(context, queue)
        return queue


class FirstTurnTests(ExecutorTestCase):
    async def test_completed_remote_task_re_emits_each_artifact_by_name(self) -> None:
        fake = self.environment([task_body("completed", ART)])

        queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.artifact_names(), ["coordinator-brief", "architecture-rationale", "cdk-guidance"])
        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_COMPLETED)
        self.assertIn("card=Specialist", queue.final_text())
        self.assertNotIn("taskId", fake.payload(0))
        self.assertEqual(len(main.links), 0)

    async def test_remote_input_required_propagates_and_quotes_the_request(self) -> None:
        self.environment([task_body("input-required", status_text="Need a document profile")])

        queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_INPUT_REQUIRED)
        self.assertIn("Need a document profile", queue.final_text())
        self.assertEqual(queue.artifact_names(), ["coordinator-brief"])

    async def test_input_required_records_remote_ids_and_session(self) -> None:
        fake = self.environment([task_body("input-required", status_text="x")])

        queue = await self.run_turn(first_turn_context())

        link = main.links.get(queue.task.id)
        self.assertEqual(link.remote_task_id, "remote-task-1")
        self.assertEqual(link.remote_context_id, "remote-ctx-1")
        self.assertEqual(link.coordinator_context_id, queue.task.context_id)
        self.assertEqual(link.runtime_session_id, fake.invocations[0]["runtimeSessionId"])
        self.assertGreaterEqual(len(link.runtime_session_id), 33)

    async def test_input_required_without_remote_ids_fails(self) -> None:
        self.environment([task_body("input-required", task_id="", context_id="")])

        queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("cannot be resumed", queue.final_text())

    async def test_graph_exception_moves_task_to_failed_with_message(self) -> None:
        self.environment([])
        with mock.patch.object(main, "REMOTE_SPECIALIST_RUNTIME_ARN", ""):
            queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("REMOTE_SPECIALIST_RUNTIME_ARN", queue.final_text())

    async def test_model_throttling_fails_the_task(self) -> None:
        self.environment([])
        main.model.ainvoke.side_effect = RuntimeError("ThrottlingException")

        queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("ThrottlingException", queue.final_text())

    async def test_empty_prompt_fails_instead_of_raising(self) -> None:
        self.environment([])

        queue = await self.run_turn(first_turn_context("  "))

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)

    async def test_remote_failure_and_jsonrpc_error_fail_the_task(self) -> None:
        for body, expected in (
            (task_body("failed", status_text="model throttled"), "model throttled"),
            (error_body(-32603, "boom"), "boom"),
        ):
            with self.subTest(expected=expected):
                self.environment([body])
                queue = await self.run_turn(first_turn_context())
                self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
                self.assertIn(expected, queue.final_text())
                self.assertEqual(queue.artifact_names(), [])


class DiscoveryTests(ExecutorTestCase):
    async def test_discovery_api_error_fails_before_delegating(self) -> None:
        fake = self.environment([task_body("completed", ART)])
        fake.card_error = RuntimeError("AccessDeniedException")

        queue = await self.run_turn(first_turn_context())

        self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("AgentCard discovery failed", queue.final_text())
        self.assertIn("AccessDeniedException", queue.final_text())
        self.assertEqual(fake.invocations, [])

    async def test_malformed_card_fails_before_delegating(self) -> None:
        for card in (
            {"agentCard": {"description": "no name"}},
            {"agentCard": []},
            {},
            "nope",
            {"agentCard": {"name": " "}},
        ):
            with self.subTest(card=card):
                fake = self.environment([task_body("completed", ART)], card=card)
                queue = await self.run_turn(first_turn_context())
                self.assertEqual(queue.final_status().state, TaskState.TASK_STATE_FAILED)
                self.assertIn("unusable AgentCard", queue.final_text())
                self.assertEqual(fake.invocations, [])

    async def test_discovery_uses_the_same_session_as_delegation(self) -> None:
        fake = self.environment([task_body("completed", ART)])

        await self.run_turn(first_turn_context())

        self.assertEqual(fake.card_calls[0]["runtimeSessionId"], fake.invocations[0]["runtimeSessionId"])
        self.assertEqual(fake.card_calls[0]["agentRuntimeArn"], "arn:placeholder:runtime/specialist")


class ResumeTests(ExecutorTestCase):
    async def first_turn_input_required(self, fake_responses: list[str]) -> tuple[FakeAgentCore, FakeQueue]:
        fake = self.environment([task_body("input-required", status_text="Need a profile"), *fake_responses])
        return fake, await self.run_turn(first_turn_context())

    async def test_resume_reuses_remote_ids_and_session_id(self) -> None:
        fake, first = await self.first_turn_input_required([task_body("completed", ART)])

        second = await self.run_turn(follow_up_context(first.task))

        resume_message = fake.payload(1)
        self.assertEqual(resume_message["taskId"], "remote-task-1")
        self.assertEqual(resume_message["contextId"], "remote-ctx-1")
        self.assertEqual(resume_message["parts"][0]["text"], "Document profile: 120 records")
        self.assertEqual(fake.invocations[1]["runtimeSessionId"], fake.invocations[0]["runtimeSessionId"])
        self.assertEqual(len(fake.card_calls), 1)  # no new discovery for a resume
        self.assertEqual(main.model.ainvoke.await_count, 1)  # no new brief either
        self.assertEqual(second.artifact_names(), ["architecture-rationale", "cdk-guidance"])
        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_COMPLETED)
        self.assertEqual(len(main.links), 0)

    async def test_remote_asking_again_keeps_the_link(self) -> None:
        fake, first = await self.first_turn_input_required([task_body("input-required", status_text="More")])

        second = await self.run_turn(follow_up_context(first.task))

        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_INPUT_REQUIRED)
        self.assertIsNotNone(main.links.get(first.task.id))

    async def test_unknown_mapping_fails_cleanly_without_a_new_remote_task(self) -> None:
        fake, first = await self.first_turn_input_required([task_body("completed", ART)])
        main.links.discard(first.task.id)  # simulates a restarted or expired runtime session

        second = await self.run_turn(follow_up_context(first.task))

        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("No remote specialist task is recorded", second.final_text())
        self.assertIn("Start a new task", second.final_text())
        self.assertEqual(len(fake.invocations), 1)  # nothing was sent to the specialist

    async def test_mapping_for_a_different_context_fails_cleanly(self) -> None:
        fake, first = await self.first_turn_input_required([task_body("completed", ART)])
        other = first.task.model_copy() if hasattr(first.task, "model_copy") else first.task
        other.context_id = "some-other-context"

        second = await self.run_turn(follow_up_context(other))

        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertEqual(len(fake.invocations), 1)

    async def test_remote_failure_on_resume_fails_the_task_and_drops_the_link(self) -> None:
        fake, first = await self.first_turn_input_required([task_body("failed", status_text="specialist crashed")])

        second = await self.run_turn(follow_up_context(first.task))

        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("specialist crashed", second.final_text())
        self.assertEqual(len(main.links), 0)

    async def test_remote_task_not_found_on_resume_fails_the_task(self) -> None:
        # The specialist session expired and a fresh microVM does not know the task.
        fake, first = await self.first_turn_input_required([error_body(-32001, "Task not found")])

        second = await self.run_turn(follow_up_context(first.task))

        self.assertEqual(second.final_status().state, TaskState.TASK_STATE_FAILED)
        self.assertIn("Task not found", second.final_text())
        self.assertEqual(len(fake.invocations), 2)  # no silent third call that starts a new task


class CardTests(unittest.TestCase):
    def test_card_uses_mime_modes_and_the_configured_url(self) -> None:
        self.assertEqual(list(main.card.default_input_modes), ["text/plain"])
        self.assertEqual(list(main.card.default_output_modes), ["text/plain"])
        self.assertEqual(main.card.supported_interfaces[0].url, main.RUNTIME_URL)


if __name__ == "__main__":
    unittest.main()
