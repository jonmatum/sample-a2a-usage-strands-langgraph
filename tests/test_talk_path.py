from __future__ import annotations

import unittest

from starlette.testclient import TestClient

from talk import langgraph_researcher, strands_analyst
from talk.langgraph_researcher import PROFILE, build_message
from talk.strands_analyst import build_app


class TalkPathTests(unittest.TestCase):
    def test_rehearsal_server_publishes_a_real_a2a_agent_card(self) -> None:
        with TestClient(build_app(model_mode="rehearsal", allowed_hosts=["testserver"])) as client:
            response = client.get("/.well-known/agent-card.json")

        self.assertEqual(response.status_code, 200)
        card = response.json()
        self.assertEqual(card["name"], "Strands A2A Specialist")
        self.assertTrue(card["capabilities"]["streaming"])
        self.assertEqual(card["skills"][0]["id"], "design-knowledge-catalog-architecture")

    def test_rehearsal_server_rejects_untrusted_host_header(self) -> None:
        with TestClient(build_app(model_mode="rehearsal", allowed_hosts=["testserver"])) as client:
            response = client.get(
                "/.well-known/agent-card.json",
                headers={"host": "untrusted.example"},
            )

        self.assertEqual(response.status_code, 400)

    def test_testserver_is_not_trusted_by_default(self) -> None:
        with TestClient(build_app(model_mode="rehearsal")) as client:
            response = client.get("/.well-known/agent-card.json")

        self.assertEqual(response.status_code, 400)
        self.assertNotIn("testserver", strands_analyst.DEFAULT_ALLOWED_HOSTS)

    def test_resumed_request_preserves_task_and_context_identity(self) -> None:
        message = build_message(PROFILE, task_id="task-1", context_id="context-1")

        self.assertEqual(message.task_id, "task-1")
        self.assertEqual(message.context_id, "context-1")
        self.assertEqual(message.parts[0].model_dump()["text"], PROFILE)

    def test_coordinator_and_specialist_agree_on_the_profile_sentinel(self) -> None:
        self.assertEqual(
            langgraph_researcher.DOCUMENT_PROFILE_SENTINEL,
            strands_analyst.DOCUMENT_PROFILE_SENTINEL,
        )
        self.assertIn(strands_analyst.DOCUMENT_PROFILE_SENTINEL, PROFILE)


if __name__ == "__main__":
    unittest.main()
