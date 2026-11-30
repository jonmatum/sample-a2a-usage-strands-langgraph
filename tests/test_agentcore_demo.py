from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

from talk import run_agentcore_demo as demo


def rpc_task(artifacts: list[tuple[str, str]], state: str = "completed") -> str:
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "kind": "task",
                "status": {"state": state},
                "artifacts": [
                    {"artifactId": name, "name": name, "parts": [{"kind": "text", "text": text}]}
                    for name, text in artifacts
                ],
            },
        }
    )


class DecodeTests(unittest.TestCase):
    def test_decode_artifacts_returns_names_and_joined_text(self) -> None:
        payload = json.dumps(
            {"result": {"artifacts": [{"name": "a", "parts": [{"text": "x"}, {"text": "y"}]}, {"parts": []}]}}
        )

        self.assertEqual(demo.decode_artifacts(payload), [("a", "xy"), ("unnamed-artifact", "")])

    def test_decode_artifacts_raises_on_jsonrpc_error(self) -> None:
        payload = json.dumps({"error": {"code": -32601, "message": "Method not found"}})

        with self.assertRaisesRegex(RuntimeError, "-32601.*Method not found"):
            demo.decode_artifacts(payload)

    def test_decode_task_state(self) -> None:
        self.assertEqual(demo.decode_task_state(rpc_task([], "failed")), "failed")
        self.assertEqual(demo.decode_task_state("{}"), "unknown")


class RenderTests(unittest.TestCase):
    def test_legacy_nested_artifact_is_unwrapped(self) -> None:
        nested = rpc_task([("architecture-rationale", "R"), ("decision-summary", "D")])

        rendered = demo.render_artifact(demo.LEGACY_NESTED_ARTIFACT, nested)

        self.assertEqual(rendered, "[architecture-rationale]\nR\n\n[decision-summary]\nD")
        self.assertNotIn("jsonrpc", rendered)

    def test_current_artifacts_are_not_unwrapped(self) -> None:
        self.assertEqual(demo.render_artifact("coordinator-brief", "plain"), "plain")

    def test_long_text_is_truncated(self) -> None:
        rendered = demo.render_artifact("x", "a" * 50, limit=10)

        self.assertTrue(rendered.startswith("a" * 10))
        self.assertIn("truncated", rendered)


class ResolveRuntimeTests(unittest.TestCase):
    def runtime(self, name: str, status: str = "READY") -> dict:
        return {"agentRuntimeName": name, "status": status, "agentRuntimeArn": f"arn:placeholder:{name}"}

    def resolve(self, pages: list[dict], prefix: str = "demo") -> str:
        client = mock.Mock()
        client.get_paginator.return_value.paginate.return_value = pages
        with mock.patch.object(demo.boto3, "client", return_value=client):
            arn = demo.resolve_runtime_arn(prefix)
        client.get_paginator.assert_called_once_with("list_agent_runtimes")
        return arn

    def test_match_on_a_later_page_is_found(self) -> None:
        pages = [
            {"agentRuntimes": [self.runtime("other-1"), self.runtime("other-2")]},
            {"agentRuntimes": [self.runtime("demo_coordinator")]},
        ]

        self.assertEqual(self.resolve(pages), "arn:placeholder:demo_coordinator")

    def test_matches_across_pages_are_ambiguous(self) -> None:
        pages = [{"agentRuntimes": [self.runtime("demo_a")]}, {"agentRuntimes": [self.runtime("demo_b")]}]

        with self.assertRaisesRegex(RuntimeError, "found 2"):
            self.resolve(pages)

    def test_runtimes_that_are_not_ready_are_ignored(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "found 0"):
            self.resolve([{"agentRuntimes": [self.runtime("demo_a", "CREATING")]}])


def coordinator_response(state: str, text: str = "", artifacts: list[tuple[str, str]] | None = None) -> bytes:
    result = {
        "kind": "task",
        "id": "coord-task",
        "contextId": "coord-ctx",
        "status": {"state": state},
        "artifacts": [{"name": n, "parts": [{"kind": "text", "text": t}]} for n, t in (artifacts or [])],
    }
    if text:
        result["status"]["message"] = {"parts": [{"kind": "text", "text": text}]}
    return json.dumps({"jsonrpc": "2.0", "id": "1", "result": result}).encode()


class TwoStepFlowTests(unittest.TestCase):
    def run_main(self, responses: list[bytes], *extra_args: str) -> tuple[mock.Mock, str, int | str | None]:
        runtime = mock.Mock()
        runtime.invoke_agent_runtime.side_effect = [{"response": [body]} for body in responses]
        argv = ["run_agentcore_demo.py", "--runtime-prefix", "demo", *extra_args]
        out = io.StringIO()
        exit_code = None
        with (
            mock.patch("sys.argv", argv),
            mock.patch.object(demo, "resolve_runtime_arn", return_value="arn:placeholder:runtime/coordinator"),
            mock.patch.object(demo.boto3, "client", return_value=runtime),
            contextlib.redirect_stdout(out),
        ):
            try:
                demo.main()
            except SystemExit as exc:
                exit_code = exc.code
        return runtime, out.getvalue(), exit_code

    def test_input_required_is_followed_up_on_the_same_task_context_and_session(self) -> None:
        runtime, out, code = self.run_main(
            [
                coordinator_response("input-required", "Specialist requests input: Need a profile"),
                coordinator_response("completed", artifacts=[("architecture-rationale", "R")]),
            ],
            "--document-profile",
            "Document profile: 120 records",
        )

        first, second = (call.kwargs for call in runtime.invoke_agent_runtime.call_args_list)
        self.assertEqual(first["runtimeSessionId"], second["runtimeSessionId"])
        self.assertGreaterEqual(len(first["runtimeSessionId"]), 33)
        first_message = json.loads(first["payload"])["params"]["message"]
        second_message = json.loads(second["payload"])["params"]["message"]
        self.assertNotIn("taskId", first_message)
        self.assertEqual((second_message["taskId"], second_message["contextId"]), ("coord-task", "coord-ctx"))
        self.assertEqual(second_message["parts"][0]["text"], "Document profile: 120 records")
        self.assertIn("Specialist requests input: Need a profile", out)
        self.assertIn("=== architecture-rationale ===", out)
        self.assertIsNone(code)

    def test_input_required_without_a_profile_stops_with_guidance(self) -> None:
        runtime, out, code = self.run_main([coordinator_response("input-required", "Need a profile")])

        self.assertEqual(runtime.invoke_agent_runtime.call_count, 1)
        self.assertIn("--document-profile", code)

    def test_a_completed_first_response_needs_no_follow_up(self) -> None:
        runtime, out, code = self.run_main(
            [coordinator_response("completed", artifacts=[("a", "A")])],
            "--document-profile",
            "unused",
        )

        self.assertEqual(runtime.invoke_agent_runtime.call_count, 1)
        self.assertIsNone(code)

    def test_a_failed_follow_up_exits_with_the_failure_message(self) -> None:
        runtime, out, code = self.run_main(
            [
                coordinator_response("input-required", "Need a profile"),
                coordinator_response("failed", "No remote specialist task is recorded"),
            ],
            "--document-profile",
            "Document profile: x",
        )

        self.assertIn("did not complete: failed", code)
        self.assertIn("No remote specialist task is recorded", code)


if __name__ == "__main__":
    unittest.main()
