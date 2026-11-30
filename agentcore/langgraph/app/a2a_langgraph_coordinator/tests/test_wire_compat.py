"""Check that a 0.3-style request is accepted by a 1.x A2A server.

The coordinator template runs a2a-sdk 1.x while the specialist template runs
0.3.x. `bedrock_agentcore.runtime.serve_a2a` builds the 1.x server with the SDK's
0.3 compatibility layer enabled. These tests run the real 1.x server stack
in-process, so an SDK upgrade that drops the compatibility layer fails here.
"""

from __future__ import annotations

import json
import unittest

from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Part
from bedrock_agentcore.runtime.a2a import build_a2a_app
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


if __name__ == "__main__":
    unittest.main()
