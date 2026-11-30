"""Invoke a deployed LangGraph A2A runtime using AWS SigV4.

Run from the repository root with AWS credentials configured for the target account:

    uv run python talk/run_agentcore_demo.py --runtime-prefix YOUR_RUNTIME_PREFIX

The script discovers a caller-specified READY runtime by name prefix, sends an
A2A JSON-RPC task through AgentCore Runtime, and prints the returned artifacts.
It contains no credentials, account IDs, or hard-coded runtime ARN.

If the coordinator task comes back `input-required` and `--document-profile` was
given, the script sends the follow-up on the same coordinator task and context ID
and the same `runtimeSessionId`. Reusing the session ID is what reaches the
coordinator microVM that holds the task; a new session ID would start from
nothing. Both calls must happen within the runtime's idle timeout (default 15
minutes).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any
from uuid import uuid4

import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
# The caller supplies the runtime prefix at invocation time; no account-specific
# runtime name is baked into the public script.
DEFAULT_PROMPT = (
    "Design a document retrieval architecture for a curated knowledge catalog. Explain the architecture and trade-offs."
)


# Artifact name used by earlier versions of the AgentCore coordinator, which
# wrapped the specialist's whole JSON-RPC response in one artifact. The current
# coordinator re-emits each remote artifact under its own name, so this unwrap
# only matters when talking to a coordinator deployed from an older template.
LEGACY_NESTED_ARTIFACT = "remote-specialist-result"


def resolve_runtime_arn(runtime_name_prefix: str) -> str:
    """Find one READY runtime by caller-supplied name prefix in the configured Region.

    A paginator follows `nextToken`, so accounts with more than one page of
    runtimes are searched completely.
    """
    control = boto3.client("bedrock-agentcore-control", region_name=REGION)
    matches = []
    for page in control.get_paginator("list_agent_runtimes").paginate():
        matches.extend(
            runtime
            for runtime in page.get("agentRuntimes", [])
            if runtime["agentRuntimeName"].startswith(runtime_name_prefix) and runtime.get("status") == "READY"
        )
    if len(matches) != 1:
        raise RuntimeError(f"Expected one READY runtime beginning {runtime_name_prefix!r}; found {len(matches)}.")
    return matches[0]["agentRuntimeArn"]


def a2a_request(text: str, task_id: str | None = None, context_id: str | None = None) -> bytes:
    """Create the JSON-RPC payload AgentCore transparently proxies to A2A.

    `task_id` and `context_id` continue an existing task instead of starting one.
    """
    message: dict[str, Any] = {
        "role": "user",
        "parts": [{"kind": "text", "text": text}],
        "messageId": str(uuid4()),
    }
    if task_id:
        message["taskId"] = task_id
    if context_id:
        message["contextId"] = context_id
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid4()),
        "method": "message/send",
        "params": {"message": message},
    }
    return json.dumps(payload).encode("utf-8")


def decode_artifacts(response_text: str) -> list[tuple[str, str]]:
    """Return named A2A artifacts without exposing SDK-specific object types.

    A JSON-RPC `error` response raises instead of returning an empty list, so a
    failure is never mistaken for a task with no artifacts.
    """
    payload: dict[str, Any] = json.loads(response_text)
    if "error" in payload:
        error = payload["error"]
        raise RuntimeError(f"A2A error {error.get('code')}: {error.get('message')}")
    result = payload.get("result", {})
    artifacts = result.get("artifacts", [])
    decoded: list[tuple[str, str]] = []
    for artifact in artifacts:
        text = "".join(part.get("text", "") for part in artifact.get("parts", []))
        decoded.append((artifact.get("name", "unnamed-artifact"), text))
    return decoded


def decode_task_state(response_text: str) -> str:
    """Return the coordinator task state from a JSON-RPC response."""
    return json.loads(response_text).get("result", {}).get("status", {}).get("state", "unknown")


def decode_task_reference(response_text: str) -> tuple[str, str, str]:
    """Return (task ID, context ID, status message text) from a JSON-RPC response.

    The first two identify the coordinator task for a follow-up. The text is what
    the task says about its state, for example the specialist's request.
    """
    result = json.loads(response_text).get("result", {})
    status_message = result.get("status", {}).get("message") or {}
    text = "".join(part.get("text", "") for part in status_message.get("parts", []))
    return result.get("id", ""), result.get("contextId", ""), text


def render_artifact(name: str, text: str, limit: int = 1800) -> str:
    """Truncate long text for readable sample output.

    Output from a legacy coordinator that nests a whole remote response in one
    artifact is unwrapped first.
    """
    if name == LEGACY_NESTED_ARTIFACT:
        nested = decode_artifacts(text)
        text = "\n\n".join(f"[{nested_name}]\n{nested_text}" for nested_name, nested_text in nested)
    if len(text) > limit:
        notice = "… output truncated for this sample; full artifact is available in the raw response."
        return f"{text[:limit].rstrip()}\n\n{notice}"
    return text


def invoke(runtime: Any, runtime_arn: str, session_id: str, payload: bytes) -> str:
    """Send one signed A2A request and return the raw JSON-RPC response text."""
    response = runtime.invoke_agent_runtime(
        agentRuntimeArn=runtime_arn,
        runtimeSessionId=session_id,
        payload=payload,
        qualifier="DEFAULT",
    )
    return b"".join(response.get("response", [])).decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Invoke a deployed AgentCore A2A runtime")
    parser.add_argument(
        "--runtime-prefix",
        required=True,
        help="Unique prefix for one READY AgentCore runtime in the configured AWS Region.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt sent as an A2A task to the deployed coordinator runtime.",
    )
    parser.add_argument(
        "--document-profile",
        default=None,
        help="Follow-up sent on the same task, context, and runtime session if the task returns input-required.",
    )
    args = parser.parse_args()
    runtime_arn = resolve_runtime_arn(args.runtime_prefix)
    runtime = boto3.client("bedrock-agentcore", region_name=REGION)
    # One session ID for the whole conversation: it routes every call to the same
    # coordinator microVM, which holds the in-memory task and remote-task link.
    session_id = str(uuid4())

    print(f"Invoked: {runtime_arn}")
    raw = invoke(runtime, runtime_arn, session_id, a2a_request(args.prompt))
    state = decode_task_state(raw)

    if state == "input-required":
        task_id, context_id, request = decode_task_reference(raw)
        print(f"Task state: {state}")
        print(f"Specialist request: {request}")
        if not args.document_profile:
            raise SystemExit("The task needs more input. Re-run with --document-profile to answer it.")
        print("Sending the follow-up on the same task, context, and runtime session")
        raw = invoke(runtime, runtime_arn, session_id, a2a_request(args.document_profile, task_id, context_id))
        state = decode_task_state(raw)

    print(f"Task state: {state}")
    for name, text in decode_artifacts(raw):
        print(f"\n=== {name} ===")
        print(render_artifact(name, text))
    if state != "completed":
        _, _, detail = decode_task_reference(raw)
        raise SystemExit(f"Coordinator task did not complete: {state}. {detail}".rstrip())


if __name__ == "__main__":
    main()
