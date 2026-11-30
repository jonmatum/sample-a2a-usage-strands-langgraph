# Local A2A example

> **This is sample code, for non-production usage. You should work with your security and legal teams to meet your organizational security, regulatory and compliance requirements before deployment.**

This directory contains the smallest runnable example in the repository. You can use any editor and two terminals.

## Run the deterministic protocol example

Terminal 1 starts the Strands specialist:

```zsh
uv run python talk/strands_analyst.py --model rehearsal
```

Terminal 2 runs the LangGraph coordinator:

```zsh
uv run python talk/langgraph_researcher.py \
  --prompt "Design a document retrieval architecture for a curated knowledge catalog."
```

The coordinator discovers the AgentCard, submits an A2A task, and then routes on the remote task state with LangGraph conditional edges:

- `input-required`: resume the same task and context with the document profile, then require `completed`.
- `completed`: finish without a resume.
- `failed`, `canceled`, `rejected`, or anything else: print an `[error]` line and exit with status 1.

It prints the returned artifacts by name. The full expected output is in the [root README](../README.md#quick-start).

To use a different port, pass `--port 9100` to the specialist and `--endpoint http://127.0.0.1:9100` to the coordinator.

## Optional local Bedrock mode

```zsh
uv run python talk/strands_analyst.py --model bedrock
```

This uses a real Strands agent backed by Claude Sonnet 5 through Amazon Bedrock. It remains loopback-only, requires local AWS credentials and model access, and may incur inference charges.

The Strands executor emits `input-required` only when an agent raises an interrupt, which this sample's agent does not, so the task completes directly. Run the same coordinator command: it sees `completed` after the first request and ends without a resume. Only the deterministic mode demonstrates the `input-required` lifecycle.

## Optional extensions

- `session_recommender_tool.py` demonstrates a Strands tool over static JSON.
- `sample-catalog.json` is synthetic catalog example data, not a prerequisite for A2A.
- `run_agentcore_demo.py` is a generic, signed invocation helper for a separately deployed AgentCore runtime. It prints the coordinator task state and each named artifact, and exits with status 1 if the task did not complete. If the coordinator task returns `input-required` and you pass `--document-profile "Document profile: ..."`, it sends that follow-up on the same task and context ID and the same `runtimeSessionId`. Without the option it prints the specialist's request and exits. Resume works only while the coordinator's runtime session is alive (default idle timeout 15 minutes); see [`agentcore/README.md`](../agentcore/README.md#resume-and-session-limits). It searches all pages of runtimes for one READY runtime with the given prefix. Pass the target at runtime:

```zsh
uv run python talk/run_agentcore_demo.py \
  --runtime-prefix "YOUR_RUNTIME_PREFIX" \
  --prompt "Design a secure cross-framework agent architecture."
```
