"""Unit tests for the pure JSON-RPC helpers. No AWS access required."""

from __future__ import annotations

import json
import unittest

from remote_a2a import (
    RemoteLink,
    RemoteLinkStore,
    RemoteSpecialistError,
    build_message_send_request,
    new_runtime_session_id,
    normalize_state,
    parse_remote_response,
    validate_agent_card,
)


def task_response(state: str, artifacts: list[dict] | None = None, status_text: str = "") -> str:
    status: dict = {"state": state}
    if status_text:
        status["message"] = {"role": "agent", "parts": [{"kind": "text", "text": status_text}]}
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "kind": "task",
                "id": "task-1",
                "contextId": "ctx-1",
                "status": status,
                "artifacts": artifacts or [],
            },
        }
    )


def artifact(name: str, text: str) -> dict:
    return {"artifactId": f"id-{name}", "name": name, "parts": [{"kind": "text", "text": text}]}


class ParseTests(unittest.TestCase):
    def test_completed_task_keeps_each_artifact_by_name(self) -> None:
        raw = task_response("completed", [artifact("architecture-rationale", "R"), artifact("decision-summary", "D")])

        result = parse_remote_response(raw)

        self.assertEqual(result.state, "completed")
        self.assertEqual(result.task_id, "task-1")
        self.assertEqual(result.context_id, "ctx-1")
        self.assertEqual(
            [(a.name, a.text) for a in result.artifacts], [("architecture-rationale", "R"), ("decision-summary", "D")]
        )

    def test_unnamed_artifact_falls_back_to_its_id(self) -> None:
        raw = task_response("completed", [{"artifactId": "abc", "parts": [{"text": "x"}]}])

        self.assertEqual(parse_remote_response(raw).artifacts[0].name, "abc")

    def test_input_required_is_returned_not_raised(self) -> None:
        result = parse_remote_response(task_response("input-required", status_text="Need a profile"))

        self.assertEqual(result.state, "input-required")
        self.assertEqual(result.status_text, "Need a profile")

    def test_jsonrpc_error_is_a_failure(self) -> None:
        raw = json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": -32603, "message": "boom"}})

        with self.assertRaisesRegex(RemoteSpecialistError, "-32603.*boom"):
            parse_remote_response(raw)

    def test_failed_task_is_a_failure_with_status_text(self) -> None:
        with self.assertRaisesRegex(RemoteSpecialistError, "failed.*model throttled"):
            parse_remote_response(task_response("failed", status_text="model throttled"))

    def test_canceled_and_rejected_are_failures(self) -> None:
        for state in ("canceled", "rejected"):
            with self.subTest(state=state), self.assertRaises(RemoteSpecialistError):
                parse_remote_response(task_response(state))

    def test_malformed_bodies_are_failures(self) -> None:
        for body in ("not json", "[]", json.dumps({"result": {"kind": "message"}}), json.dumps({})):
            with self.subTest(body=body), self.assertRaises(RemoteSpecialistError):
                parse_remote_response(body)


class NormalizeTests(unittest.TestCase):
    def test_both_wire_spellings_normalize_the_same_way(self) -> None:
        self.assertEqual(normalize_state("input-required"), "input-required")
        self.assertEqual(normalize_state("TASK_STATE_INPUT_REQUIRED"), "input-required")
        self.assertEqual(normalize_state("TASK_STATE_COMPLETED"), "completed")


class RequestTests(unittest.TestCase):
    def test_request_is_a_message_send_with_a_text_part(self) -> None:
        payload = json.loads(build_message_send_request("hello"))

        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["method"], "message/send")
        self.assertEqual(payload["params"]["message"]["parts"], [{"kind": "text", "text": "hello"}])


class ContinuationRequestTests(unittest.TestCase):
    def test_task_and_context_ids_are_sent_on_the_message(self) -> None:
        message = json.loads(build_message_send_request("more", "t-1", "c-1"))["params"]["message"]

        self.assertEqual((message["taskId"], message["contextId"]), ("t-1", "c-1"))

    def test_ids_are_omitted_for_a_new_task(self) -> None:
        message = json.loads(build_message_send_request("hello"))["params"]["message"]

        self.assertNotIn("taskId", message)
        self.assertNotIn("contextId", message)


class AgentCardTests(unittest.TestCase):
    def test_usable_card_returns_its_name(self) -> None:
        self.assertEqual(validate_agent_card({"agentCard": {"name": "Specialist"}}), "Specialist")

    def test_card_delivered_as_a_json_string_is_accepted(self) -> None:
        self.assertEqual(validate_agent_card({"agentCard": json.dumps({"name": "S"})}), "S")

    def test_unusable_responses_raise(self) -> None:
        for response in (
            None,
            "text",
            {},
            {"agentCard": None},
            {"agentCard": []},
            {"agentCard": "not json"},
            {"agentCard": {"description": "no name"}},
            {"agentCard": {"name": ""}},
            {"agentCard": {"name": 7}},
        ):
            with self.subTest(response=response), self.assertRaisesRegex(RemoteSpecialistError, "unusable AgentCard"):
                validate_agent_card(response)


class LinkStoreTests(unittest.TestCase):
    def test_put_get_discard(self) -> None:
        store = RemoteLinkStore()
        link = RemoteLink("ctx", "rt", "rc", "session")

        store.put("task", link)
        self.assertIs(store.get("task"), link)
        self.assertEqual(len(store), 1)
        store.discard("task")
        store.discard("task")  # discarding twice is harmless
        self.assertIsNone(store.get("task"))

    def test_session_ids_meet_the_agentcore_length_minimum(self) -> None:
        self.assertGreaterEqual(len(new_runtime_session_id()), 33)
        self.assertNotEqual(new_runtime_session_id(), new_runtime_session_id())


if __name__ == "__main__":
    unittest.main()
