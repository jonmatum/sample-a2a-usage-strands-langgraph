"""Unit tests for the pure JSON-RPC helpers. No AWS access required."""

from __future__ import annotations

import json
import unittest

from remote_a2a import (
    RemoteSpecialistError,
    build_message_send_request,
    normalize_state,
    parse_remote_response,
)


def task_response(state: str, artifacts: list[dict] | None = None, status_text: str = "") -> str:
    status: dict = {"state": state}
    if status_text:
        status["message"] = {"role": "agent", "parts": [{"kind": "text", "text": status_text}]}
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"kind": "task", "id": "task-1", "status": status, "artifacts": artifacts or []},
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


if __name__ == "__main__":
    unittest.main()
