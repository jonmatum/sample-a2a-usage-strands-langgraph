"""Check that a 0.3-style request is accepted by a 1.x A2A server.

The coordinator template runs a2a-sdk 1.x while the specialist template runs
0.3.x. `bedrock_agentcore.runtime.serve_a2a` builds the 1.x server with the SDK's
0.3 compatibility layer enabled. These tests run the real 1.x server stack
in-process, so an SDK upgrade that drops the compatibility layer fails here.
"""

from __future__ import annotations

import json
import os
import unittest
from contextlib import ExitStack

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_REGION", "us-east-1")

import main  # noqa: E402
from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part
from bedrock_agentcore.runtime.a2a import build_a2a_app
from fakes import FakeAgentCore, patched_environment, task_body  # noqa: E402
from remote_a2a import build_message_send_request, parse_remote_response
from starlette.testclient import TestClient


class EchoExecutor(AgentExecutor):
    async def execute(self, context, event_queue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        await updater.add_artifact([Part(text="echo")], name="named-artifact")
        await updater.complete()

    async def cancel(self, context, event_queue) -> None:
        return None


class WireCompatTests(unittest.TestCase):
    def test_v1_server_answers_v03_message_send_in_a_parseable_shape(self) -> None:
        card = AgentCard(
            name="compat",
            description="d",
            version="1",
            capabilities=AgentCapabilities(streaming=True),
            skills=[AgentSkill(id="s", name="s", description="d", tags=["t"])],
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain"],
            supported_interfaces=[
                AgentInterface(protocol_binding="JSONRPC", protocol_version="1.0", url="http://localhost:9000/")
            ],
        )

        with TestClient(build_a2a_app(EchoExecutor(), card)) as client:
            response = client.post("/", content=build_message_send_request("hi"))

        self.assertEqual(response.status_code, 200)
        result = parse_remote_response(response.text)
        self.assertEqual(result.state, "completed")
        self.assertEqual([(a.name, a.text) for a in result.artifacts], [("named-artifact", "echo")])
        self.assertEqual(json.loads(response.text)["result"]["status"]["state"], "completed")


class ResumeThroughTheRealServerTests(unittest.TestCase):
    """Two `message/send` calls through the 1.x server stack and the real executor."""

    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def post(self, client: TestClient, text: str, task_id: str | None = None, context_id: str | None = None) -> dict:
        response = client.post("/", content=build_message_send_request(text, task_id, context_id))
        self.assertEqual(response.status_code, 200)
        return response.json()

    def serve(self, specialist_responses: list[str]) -> tuple[TestClient, FakeAgentCore]:
        fake = FakeAgentCore(specialist_responses)
        for patcher in patched_environment(fake):
            self.stack.enter_context(patcher)
        app = build_a2a_app(main.LangGraphA2AExecutor(), main.card)
        return self.stack.enter_context(TestClient(app)), fake

    def test_follow_up_on_the_same_task_resumes_the_same_remote_task(self) -> None:
        client, fake = self.serve(
            [task_body("input-required", status_text="Need a profile"), task_body("completed", [("a", "A")])]
        )

        first = self.post(client, "design it")["result"]
        self.assertEqual(first["status"]["state"], "input-required")
        self.assertIn("Need a profile", json.dumps(first["status"]["message"]))

        second = self.post(client, "Document profile: x", first["id"], first["contextId"])["result"]

        self.assertEqual(second["id"], first["id"])
        self.assertEqual(second["status"]["state"], "completed")
        self.assertEqual([a["name"] for a in second["artifacts"]], ["coordinator-brief", "a"])
        self.assertEqual(fake.payload(1)["taskId"], "remote-task-1")
        self.assertEqual(fake.invocations[1]["runtimeSessionId"], fake.invocations[0]["runtimeSessionId"])

    def test_follow_up_after_the_link_is_lost_returns_a_failed_task(self) -> None:
        client, fake = self.serve([task_body("input-required", status_text="Need a profile")])
        first = self.post(client, "design it")["result"]
        main.links.discard(first["id"])  # runtime session replaced: in-memory link is gone

        second = self.post(client, "Document profile: x", first["id"], first["contextId"])

        self.assertEqual(second["result"]["status"]["state"], "failed")
        self.assertIn("No remote specialist task is recorded", json.dumps(second["result"]["status"]))
        self.assertEqual(len(fake.invocations), 1)

    def test_follow_up_for_a_task_the_coordinator_never_saw_is_rejected_by_the_server(self) -> None:
        client, fake = self.serve([])

        body = self.post(client, "Document profile: x", "unknown-task", "unknown-context")

        self.assertIn("error", body)
        self.assertEqual(fake.invocations, [])


if __name__ == "__main__":
    unittest.main()
