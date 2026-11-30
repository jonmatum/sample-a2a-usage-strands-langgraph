"""Structural checks on the IAM policy templates. These do not replace IAM Access Analyzer."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

POLICIES = Path(__file__).resolve().parent.parent / "agentcore" / "policies"


def load(name: str) -> dict:
    return json.loads((POLICIES / name).read_text())


def statements(name: str) -> dict[str, dict]:
    return {s["Sid"]: s for s in load(name)["Statement"]}


def as_list(value: str | list[str]) -> list[str]:
    return [value] if isinstance(value, str) else value


class PolicyTemplateTests(unittest.TestCase):
    def test_every_template_is_valid_json_with_unique_descriptive_sids(self) -> None:
        for path in sorted(POLICIES.glob("*.json")):
            with self.subTest(path=path.name):
                sids = [s["Sid"] for s in json.loads(path.read_text())["Statement"]]
                self.assertEqual(len(sids), len(set(sids)))

    def test_templates_contain_placeholders_only(self) -> None:
        for path in sorted(POLICIES.glob("*.json")):
            with self.subTest(path=path.name):
                self.assertNotRegex(path.read_text(), r"\b\d{12}\b")

    def test_coordinator_may_discover_and_invoke_only_the_specialist_runtime_and_endpoint(self) -> None:
        statement = statements("coordinator-runtime-invoke-policy.json")["InvokeAndDiscoverOnlyConfiguredSpecialist"]

        self.assertIn("bedrock-agentcore:GetAgentCard", as_list(statement["Action"]))
        self.assertIn("bedrock-agentcore:InvokeAgentRuntime", as_list(statement["Action"]))
        resources = as_list(statement["Resource"])
        self.assertEqual(len(resources), 2)
        self.assertTrue(any(r.endswith(":runtime/${SPECIALIST_RUNTIME_ID}") for r in resources))
        self.assertTrue(
            any(r.endswith(":runtime/${SPECIALIST_RUNTIME_ID}/runtime-endpoint/DEFAULT") for r in resources)
        )
        self.assertFalse(any("*" in r for r in resources))

    def test_specialist_policy_cannot_invoke_agent_runtimes(self) -> None:
        text = (POLICIES / "specialist-model-invoke-policy.json").read_text()

        self.assertNotIn("InvokeAgentRuntime", text)
        self.assertNotIn("GetAgentCard", text)

    def test_baseline_grants_workload_tokens_for_this_runtime_and_denies_user_id_tokens(self) -> None:
        baseline = statements("runtime-execution-baseline-policy.json")

        allow = baseline["WorkloadIdentityTokensForThisRuntimeOnly"]
        self.assertEqual(
            sorted(as_list(allow["Action"])),
            ["bedrock-agentcore:GetWorkloadAccessToken", "bedrock-agentcore:GetWorkloadAccessTokenForJWT"],
        )
        resources = as_list(allow["Resource"])
        self.assertTrue(all("workload-identity-directory/default" in r for r in resources))
        self.assertTrue(any(r.endswith("/workload-identity/${RUNTIME_NAME}-*") for r in resources))
        self.assertNotIn("*", resources)

        deny = baseline["DenyWorkloadIdentityTokenForCallerSuppliedUserId"]
        self.assertEqual(deny["Effect"], "Deny")
        self.assertEqual(as_list(deny["Action"]), ["bedrock-agentcore:GetWorkloadAccessTokenForUserId"])
        allowed_actions = {
            a
            for s in load("runtime-execution-baseline-policy.json")["Statement"]
            if s["Effect"] == "Allow"
            for a in as_list(s["Action"])
        }
        self.assertNotIn("bedrock-agentcore:GetWorkloadAccessTokenForUserId", allowed_actions)

    def test_placeholders_are_the_documented_ones(self) -> None:
        documented = {
            "AWS_REGION",
            "AWS_ACCOUNT_ID",
            "RUNTIME_NAME",
            "SPECIALIST_RUNTIME_ID",
            "BEDROCK_INFERENCE_PROFILE_ID",
            "BEDROCK_FOUNDATION_MODEL_ID",
        }
        for path in sorted(POLICIES.glob("*.json")):
            with self.subTest(path=path.name):
                found = set(re.findall(r"\$\{([A-Z_]+)\}", path.read_text()))
                self.assertLessEqual(found, documented)


if __name__ == "__main__":
    unittest.main()
