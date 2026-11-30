from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
