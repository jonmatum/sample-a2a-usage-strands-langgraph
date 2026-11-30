"""Executor and wire-compatibility tests. AWS and Bedrock calls are mocked."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

# Importing main builds a ChatBedrock client object; it needs a Region but no credentials.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_REGION", "us-east-1")

import main  # noqa: E402
from a2a.helpers import new_task_from_user_message, new_text_message  # noqa: E402
from a2a.types import Role, TaskState  # noqa: E402
from remote_a2a import RemoteArtifact, RemoteResult  # noqa: E402


class FakeQueue:
    def __init__(self) -> None:
        self.events: list = []

    async def enqueue_event(self, event) -> None:
        self.events.append(event)

    def statuses(self) -> list[int]:
        return [e.status.state for e in self.events if hasattr(e, "status") and hasattr(e, "task_id")]

    def artifact_names(self) -> list[str]:
        return [e.artifact.name for e in self.events if hasattr(e, "artifact")]


def make_context(text: str | None = "design something"):
    task = new_task_from_user_message(new_text_message("hi", role=Role.ROLE_USER))
    context = mock.Mock()
    context.current_task = task
    context.message = None
    context.get_user_input.return_value = text
    return context


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def run_executor(self, graph_mock, text: str | None = "design something") -> FakeQueue:
        queue = FakeQueue()
        with mock.patch.object(main, "graph", graph_mock):
            await main.LangGraphA2AExecutor().execute(make_context(text), queue)
        return queue

    async def test_completed_remote_task_re_emits_each_artifact_by_name(self) -> None:
        remote = RemoteResult(
            state="completed",
            task_id="t",
            artifacts=[RemoteArtifact("architecture-rationale", "R"), RemoteArtifact("cdk-guidance", "C")],
        )
        graph = mock.AsyncMock()
        graph.ainvoke.return_value = {"brief": "B", "remote": remote, "remote_card_name": "Specialist"}

        queue = await self.run_executor(graph)

        self.assertEqual(queue.artifact_names(), ["coordinator-brief", "architecture-rationale", "cdk-guidance"])
        self.assertEqual(queue.statuses()[-1], TaskState.TASK_STATE_COMPLETED)

    async def test_graph_exception_moves_task_to_failed_with_message(self) -> None:
        graph = mock.AsyncMock()
        graph.ainvoke.side_effect = RuntimeError("Set REMOTE_SPECIALIST_RUNTIME_ARN locally")

        queue = await self.run_executor(graph)

        self.assertEqual(queue.statuses()[-1], TaskState.TASK_STATE_FAILED)
        final = [e for e in queue.events if hasattr(e, "status")][-1]
        self.assertIn("REMOTE_SPECIALIST_RUNTIME_ARN", final.status.message.parts[0].text)
        self.assertEqual(queue.artifact_names(), [])

    async def test_remote_input_required_fails_with_the_specialist_request(self) -> None:
        remote = RemoteResult(state="input-required", status_text="Need a document profile")
        graph = mock.AsyncMock()
        graph.ainvoke.return_value = {"brief": "B", "remote": remote}

        queue = await self.run_executor(graph)

        self.assertEqual(queue.statuses()[-1], TaskState.TASK_STATE_FAILED)
        final = [e for e in queue.events if hasattr(e, "status")][-1]
        self.assertIn("Need a document profile", final.status.message.parts[0].text)

    async def test_empty_prompt_fails_instead_of_raising(self) -> None:
        queue = await self.run_executor(mock.AsyncMock(), text="  ")

        self.assertEqual(queue.statuses()[-1], TaskState.TASK_STATE_FAILED)


class InvokeTests(unittest.TestCase):
    def test_invoke_parses_the_remote_json_rpc_response(self) -> None:
        body = json.dumps(
            {
                "result": {
                    "id": "t",
                    "status": {"state": "completed"},
                    "artifacts": [{"name": "a", "parts": [{"text": "x"}]}],
                }
            }
        ).encode()
        client = mock.Mock()
        client.invoke_agent_runtime.return_value = {"response": [body]}

        with (
            mock.patch.object(main, "REMOTE_SPECIALIST_RUNTIME_ARN", "arn:placeholder"),
            mock.patch.object(main.boto3, "client", return_value=client),
        ):
            result = main.invoke_remote_specialist("q")

        self.assertEqual([(a.name, a.text) for a in result.artifacts], [("a", "x")])
        self.assertEqual(client.invoke_agent_runtime.call_args.kwargs["agentRuntimeArn"], "arn:placeholder")

    def test_missing_runtime_arn_raises_a_clear_error(self) -> None:
        with mock.patch.object(main, "REMOTE_SPECIALIST_RUNTIME_ARN", ""):
            with self.assertRaisesRegex(RuntimeError, "REMOTE_SPECIALIST_RUNTIME_ARN"):
                main.invoke_remote_specialist("q")

    def test_discovery_failure_is_not_fatal(self) -> None:
        client = mock.Mock()
        client.get_agent_card.side_effect = RuntimeError("AccessDenied")
        with (
            mock.patch.object(main, "REMOTE_SPECIALIST_RUNTIME_ARN", "arn:placeholder"),
            mock.patch.object(main.boto3, "client", return_value=client),
        ):
            self.assertEqual(main.discover_remote_card(), "")


class CardTests(unittest.TestCase):
    def test_card_uses_mime_modes_and_the_configured_url(self) -> None:
        self.assertEqual(list(main.card.default_input_modes), ["text/plain"])
        self.assertEqual(list(main.card.default_output_modes), ["text/plain"])
        self.assertEqual(main.card.supported_interfaces[0].url, main.RUNTIME_URL)


if __name__ == "__main__":
    unittest.main()
