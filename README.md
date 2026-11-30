# Cross-framework agent collaboration with A2A

> **This is sample code, for non-production usage. You should work with your security and legal teams to meet your organizational security, regulatory and compliance requirements before deployment.**

A sample pattern for connecting a **LangGraph coordinator** to a **Strands specialist** through the [Agent2Agent (A2A) protocol](https://a2a-protocol.org/).

The sample focuses on the collaboration boundary rather than framework internals. The two agents do not share prompts, tools, state, or source code. They collaborate through an AgentCard, task lifecycle events, a structured request for missing input, and named artifacts.

## Architecture

```text
Caller
  → LangGraph coordinator
      → AgentCard discovery
      → A2A task submission
          → Strands specialist
              → input-required   (deterministic rehearsal only)
              → streamed artifacts
              → completed
      → routes on the remote task state:
          input-required → resume the same task
          completed      → finish
          failed, canceled, rejected → report an error
```

## What this sample demonstrates

- Agent discovery through a remote AgentCard.
- A2A task lifecycle: submitted, working, `input-required`, and completed.
- Same-task continuation using the original task and context IDs.
- Named artifacts instead of a single opaque response.
- Framework independence: LangGraph coordinates; Strands specializes.
- Deterministic local rehearsal and optional Bedrock-backed Strands practice.
- LangGraph conditional edges that route on the remote task state.
- Account-free AgentCore templates that demonstrate IAM-secured delegation and named artifacts with `AWS_IAM` authentication. The `input-required` and resume lifecycle works in the AgentCore coordinator only within one runtime session, because the link to the remote task is held in memory. See [`agentcore/README.md`](agentcore/README.md#resume-and-session-limits).

## Prerequisites

- Python **3.13**
- [uv](https://docs.astral.sh/uv/)
- For optional Bedrock mode: a dedicated non-production AWS account, configured credentials, and Claude Sonnet 5 model access
- For optional AgentCore templates: Node.js 20 or later, `@aws/agentcore` 0.31.1, and a Region supported by both [AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html) and the chosen Bedrock inference profile

## Quick start

Install dependencies:

```zsh
uv sync
```

Start the Strands specialist in one terminal:

```zsh
uv run python talk/strands_analyst.py --model rehearsal
```

Run the LangGraph coordinator in another terminal:

```zsh
uv run python talk/langgraph_researcher.py \
  --prompt "Design a document retrieval architecture for a curated knowledge catalog."
```

The terminal shows the protocol flow directly. Task and context IDs are random per run:

```text
[discovery] fetching AgentCard from http://127.0.0.1:9000
[discovery] found Strands A2A Specialist; streaming=True
[task] submitting A2A task
[state] input-required; task=<task-id>; context=<context-id>
[resume] sending document profile on the same task and context
[state] remote task completed with final artifacts

AgentCard: Strands A2A Specialist (http://127.0.0.1:9000)

First A2A exchange
[task] <task-id> — submitted
[state] working
[state] input-required

Resumed A2A exchange
[task] <task-id> — working
[state] working
[artifact] architecture-rationale: A compact knowledge catalog needs metadata filters and an A2A boundary between the coordinator and specialist.
[artifact] cdk-guidance: Create only the private catalog storage and least-privilege access needed for the demo.
[artifact] decision-summary: LangGraph and Strands collaborated through AgentCard discovery, task state, and artifacts—not shared framework internals.
[state] completed
```

If the remote task ends in `failed`, `canceled`, or `rejected`, or the resume does not complete, the coordinator prints an `[error]` line and exits with status 1.

## Optional local Bedrock mode

The local specialist can use Amazon Bedrock instead of deterministic rehearsal output:

```zsh
uv run python talk/strands_analyst.py --model bedrock
```

This mode uses `global.anthropic.claude-sonnet-5`, requires local AWS credentials and model access, and may incur inference charges. The Strands executor in this mode emits `input-required` only when an agent raises an interrupt, and this sample's agent does not, so the task completes directly (checked in the installed Strands 1.64 source and with a stub executor; not run against real Bedrock). The same coordinator command works: the LangGraph conditional edge sees `completed` after the first request and finishes without a resume step, so the output has no `[resume]` line and no "Resumed A2A exchange" section. The global inference profile can route inference outside the request Region; use a regional or geographic profile where data residency requires it.

## AgentCore deployment templates

See [`agentcore/README.md`](agentcore/README.md) for non-production deployment prerequisites, an IAM policy template, cost guidance, and cleanup instructions.

## Cost and cleanup

The local deterministic rehearsal has no AWS charges. Optional Bedrock and AgentCore use can incur service, logging, and deployment-resource charges. Review the linked pricing guidance before deployment and use the cleanup steps in [`agentcore/README.md`](agentcore/README.md) when you are finished.

## Tests and checks

```zsh
uv run python -m unittest discover -s tests -v
uv run ruff check .
uv run ruff format --check .
```

The root tests include an in-process end-to-end lifecycle test that runs the LangGraph coordinator against the specialist app through `httpx.ASGITransport`. The AgentCore coordinator is a separate project with its own tests; see [`agentcore/README.md`](agentcore/README.md#run-the-coordinator-tests). CI runs both on every pull request.

## Optional sample catalog

The sample catalog is synthetic example data for demonstrating a static tool call. It is not a live service, a recommendation engine, or an event schedule.

## Security

If you discover a potential security issue, follow the process in [CONTRIBUTING.md](CONTRIBUTING.md#security-issue-notifications). Do not create a public issue for a potential vulnerability.

## License

This project is licensed under the [MIT-0 License](LICENSE).
