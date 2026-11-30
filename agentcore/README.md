# AgentCore deployment templates

> **This is sample code, for non-production usage. You should work with your security and legal teams to meet your organizational security, regulatory and compliance requirements before deployment.**

These templates show how to deploy a Strands A2A specialist and a LangGraph A2A coordinator behind Amazon Bedrock AgentCore Runtime `AWS_IAM` boundaries. They are not a production deployment blueprint.

## What this path demonstrates

The AgentCore templates and the local demo in [`talk/`](../talk/README.md) show different parts of A2A. They are not equivalent.

| Capability | Local demo (`talk/`) | AgentCore templates |
| --- | --- | --- |
| AgentCard discovery | Public card fetched over HTTP | Coordinator calls the AgentCore `GetAgentCard` API and fails the task before delegating if the card is missing or unusable |
| Task lifecycle with `input-required` and same-task resume | Yes, with the deterministic specialist | Yes, within the coordinator runtime session lifetime (in-memory link, see [Resume and session limits](#resume-and-session-limits)) |
| Named artifacts | Yes, streamed | Yes. The coordinator parses the specialist response and re-emits each remote artifact under its own name, next to `coordinator-brief` |
| IAM-secured delegation (SigV4 through AgentCore) | No, loopback only | Yes |
| Failure handling | Conditional routing to an error node | Any exception, JSON-RPC error, failed remote task, failed discovery, or missing resume link moves the coordinator task to `failed` with a message |

The coordinator makes non-streaming `message/send` calls. If the specialist answers `input-required`, the coordinator task enters `input-required` and quotes the specialist's request. A follow-up message on the same coordinator task and context resumes the same remote task. The deployed lifecycle needs a specialist that actually asks for input; the default Strands specialist template wraps a Bedrock-backed agent with `StrandsA2AExecutor`, which emits `input-required` only when an agent raises an interrupt, and the template agent does not. With that specialist the task normally goes straight to `completed`. The resume path is exercised by tests with a mocked specialist, not by a deployed pair.

Discovery is required. Before the first delegation the coordinator calls `GetAgentCard` for the specialist runtime. An API error (for example a missing `bedrock-agentcore:GetAgentCard` permission) or a response without a usable card (not a mapping, or no non-empty `name`) fails the coordinator task with an `AgentCard discovery failed` or `unusable AgentCard` message, and nothing is sent to the specialist. A resume does not repeat discovery.

## Resume and session limits

On `input-required`, the coordinator records, in process memory, a link from its own task to the remote task:

| Recorded value | Why |
| --- | --- |
| Coordinator task ID and context ID (the key) | Match a follow-up to its link |
| Remote task ID and remote context ID | Continue the same remote A2A task |
| `runtimeSessionId` used for the specialist | Reach the specialist microVM that holds the remote task |

The caller must also reuse **its** `runtimeSessionId` for the coordinator. `talk/run_agentcore_demo.py` does this and sends the follow-up with `--document-profile`.

How AgentCore sessions behave, from the [session](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html) and [lifecycle settings](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html) documentation:

- Each `runtimeSessionId` gets its own microVM. Requests with the same ID are routed to it (session affinity). Session IDs must be 33 to 256 characters; the code uses UUID4 values (36 characters).
- A session stops after `idleRuntimeSessionTimeout` (default 900 seconds, range 60 to 28800 for microVM runtimes), after `maxLifetime` (default 28800 seconds), on `StopRuntimeSession`, or if the host is unhealthy. The idle timer resets on every invocation of the session. The maximum lifetime timer does not reset.
- When a stopped session is invoked again, AgentCore provisions a new microVM for the same session ID. In-memory state from the old microVM is gone. Only data on configured session storage or in services such as AgentCore Memory survives.
- A second operation on a session that AgentCore is provisioning or tearing down can return a retryable HTTP 409. The coordinator and helper do not retry.

What this means for resume:

- Resume works only while the coordinator session is alive. The coordinator's A2A task store is also in memory, so the task and the link are lost together.
- The same applies to the specialist session. It is kept alive by each resume call, but if it expired, the specialist no longer has the remote task. The remote JSON-RPC error (for example task not found) fails the coordinator task. The coordinator never starts a replacement remote task silently.
- A follow-up whose link is missing or whose context does not match fails the coordinator task with `No remote specialist task is recorded for this coordinator task` and does not call the specialist. A follow-up to a task ID the coordinator's task store has never seen is rejected by the A2A server itself with a JSON-RPC error.
- Defaults give a 15-minute window between the `input-required` response and the follow-up. Raise `idleRuntimeSessionTimeout` on **both** runtimes if a human needs longer, up to the 8 hour limits above.
- The link store has no size limit or expiry of its own. It is bounded in practice by the single session's lifetime and by links being removed when a task completes or fails.
- On platform version V2, AgentCore can pin a session to the user identity that created it (the SigV4 `X-Amzn-Bedrock-AgentCore-Runtime-User-Id` header, or a JWT). These templates do not send that header, so sessions are not pinned. Your client backend must keep each user's session IDs separate.

Durable storage (AgentCore Memory, DynamoDB, or runtime session storage) would be required for resume to survive session expiry, a runtime update that replaces sessions, or running more than one session per conversation. It would also have to cover the specialist's task store, which is in memory in the Strands template, so storing the coordinator link alone would not make resume survive a specialist restart. These templates do not add any of it, so they create no new AWS resources and need no extra IAM. Treat resume as a within-session convenience, not a durable workflow.

## Prerequisites

- A dedicated non-production AWS account with credentials that can deploy AgentCore Runtime resources.
- Python **3.13** and [uv](https://docs.astral.sh/uv/). The templates configure the matching `PYTHON_3_13` AgentCore Runtime.
- Node.js 20 or later and the AgentCore CLI. The templates were validated with `@aws/agentcore` version `0.31.1`.
- Model access for the selected Bedrock model or inference profile. The templates default to `global.anthropic.claude-sonnet-5`.
- A Region supported by both [AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html) and the selected Bedrock inference profile. The global inference profile can route inference outside the Region where the request originated; use a regional or geographic profile when residency requirements apply.
- IAM permissions to deploy the runtime and create or attach a reviewed execution role.

## Create the two projects

```zsh
# Strands specialist
agentcore create \
  --project-name A2AStrandsSpecialist \
  --name a2a_strands_specialist \
  --language Python \
  --framework Strands \
  --model-provider Bedrock \
  --memory none \
  --protocol A2A

# LangGraph coordinator
agentcore create \
  --project-name A2ALangGraphCoordinator \
  --name a2a_langgraph_coordinator \
  --language Python \
  --framework LangChain_LangGraph \
  --model-provider Bedrock \
  --memory none \
  --protocol A2A
```

Copy the matching `app/` template into each CLI-created project.

## Configure a local deployment target

Copy `aws-targets.example.json` to `agentcore/aws-targets.json` in each generated project. Replace the placeholder values with your own dedicated non-production account and supported Region. Do not commit the real target file.

## IAM least privilege

Do not rely on the role created by the AgentCore CLI. By default, that role can permit model invocation for all foundation models and inference profiles in the account. IAM permissions accumulate, so attaching the scoped coordinator policy below does **not** remove any existing broad grant.

Create or supply a reviewed least-privilege execution role for **each** runtime. When registering a runtime, use the AgentCore CLI `--role-arn` option with the appropriate reviewed role. Alternatively, run `agentcore build`, inspect `agentcore/cdk/cdk.out/`, and remove or narrow the CLI-generated model-invocation permissions before deployment. Review both roles separately:

- The **coordinator** role needs the baseline runtime permissions, invoke and discovery access to the configured specialist runtime and endpoint, and its configured Bedrock inference profile and foundation-model resources.
- The **specialist** role needs the baseline runtime permissions and its configured Bedrock inference profile and foundation-model resources. It does not need permission to invoke the coordinator.

### Policy templates

All templates in [`policies/`](policies/) use placeholders only. Replace them locally and review the result before attaching it.

| Template | Attach to | Purpose |
| --- | --- | --- |
| [`runtime-trust-policy.json`](policies/runtime-trust-policy.json) | Both roles (trust policy) | Lets `bedrock-agentcore.amazonaws.com` assume the role, limited by `aws:SourceAccount` and `aws:SourceArn` to prevent confused-deputy use |
| [`runtime-execution-baseline-policy.json`](policies/runtime-execution-baseline-policy.json) | Both roles | CloudWatch Logs, X-Ray and OpenTelemetry, AgentCore metrics, and workload identity tokens for this runtime (with an explicit deny for user ID tokens) |
| [`coordinator-runtime-invoke-policy.json`](policies/coordinator-runtime-invoke-policy.json) | Coordinator | `InvokeAgentRuntime` and `GetAgentCard` on the one specialist runtime and endpoint, plus scoped Bedrock invocation |
| [`specialist-model-invoke-policy.json`](policies/specialist-model-invoke-policy.json) | Specialist | Scoped Bedrock invocation only. It cannot invoke the coordinator |

Placeholders: `${AWS_REGION}`, `${AWS_ACCOUNT_ID}`, `${RUNTIME_NAME}` (baseline policy: log-group and workload-identity name patterns), `${SPECIALIST_RUNTIME_ID}`, `${BEDROCK_INFERENCE_PROFILE_ID}`, and `${BEDROCK_FOUNDATION_MODEL_ID}`.

The baseline policy follows the direct-deploy execution role in [IAM Permissions for AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-permissions.html) (the templates use `CodeZip`), with these differences:

- Bedrock access is split into the scoped model policies instead of the documented `foundation-model/*` wildcard.
- `xray:*` actions use `Resource: "*"`, as in the documentation. `cloudwatch:PutMetricData` is limited to the `bedrock-agentcore` namespace.
- ECR permissions are omitted because they apply to container deployments, not `CodeZip`.
- Workload identity token permissions are included, scoped as the documentation shows: the `workload-identity-directory/default` resource and the `workload-identity/${RUNTIME_NAME}-*` identities of this runtime only. The execution-role documentation lists these actions in the container-image role sample and not in the direct-deploy sample, so this is a deliberate addition beyond what the documentation shows for `CodeZip`. The reason is risk, not a verified need: the documentation describes AgentCore Runtime obtaining workload access tokens itself for JWT-authenticated invocations, these templates use `AWS_IAM` and call no AgentCore Identity features, and nothing in the documentation says a direct-deploy A2A runtime needs the permission. They are included so that adding a credential provider later does not fail on a missing grant. The cost is a small unused permission, limited to this runtime's own identities. If you prefer least privilege for the sample as shipped, delete the `WorkloadIdentityTokensForThisRuntimeOnly` statement.
- `bedrock-agentcore:GetWorkloadAccessTokenForUserId` is not allowed, although the documentation's sample role lists it. The documentation states that the platform cannot verify the user ID string and recommends, for production, granting only `GetWorkloadAccessTokenForJWT` and explicitly denying the user ID action. The `DenyWorkloadIdentityTokenForCallerSuppliedUserId` statement does the deny, so a broader policy attached later cannot re-enable it. Remove the deny only if you deliberately need user ID tokens in a development account.
- `bedrock-agentcore:GetWorkloadAccessTokenForUserId` is not allowed, although the documentation's sample role lists it. The documentation states that the platform cannot verify the user ID string and recommends, for production, granting only `GetWorkloadAccessTokenForJWT` and explicitly denying the user ID action. The `DenyWorkloadIdentityTokenForCallerSuppliedUserId` statement does the deny, so a broader policy attached later cannot re-enable it. Remove the deny only if you deliberately need user ID tokens in a development account.
- `aws-opentelemetry-distro` is installed, so spans need X-Ray and CloudWatch Logs permissions, and `logs:PutResourcePolicy` on the runtime's log group for per-agent span delivery. CloudWatch Transaction Search must be enabled in the account by the deploying identity (see the same documentation page); the execution role does not enable it.

`bedrock-agentcore:GetAgentCard` is a documented IAM action on `runtime` and `runtime-endpoint` resources in the [service authorization reference](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonbedrockagentcore.html). Discovery is required, so the coordinator policy grants it, next to `InvokeAgentRuntime`, on exactly the specialist runtime ARN and its `DEFAULT` runtime-endpoint ARN. Without it every coordinator task fails at discovery.

Not verified against a deployment: none of these templates was exercised in AWS. In particular, whether a direct-deploy A2A runtime needs the workload identity statement at all (see above), and, check in a non-production account that the log-group name pattern used for `logs:PutResourcePolicy` matches the runtime name you register, and that the trust policy conditions admit the runtime.

Before deployment, render this account-free template locally with your real identifiers, then run IAM Access Analyzer against the rendered policy:

```zsh
aws accessanalyzer validate-policy \
  --policy-type IDENTITY_POLICY \
  --policy-document file://coordinator-runtime-invoke-policy.json
```

Repeat for each rendered identity policy. Validate the trust policy with `--policy-type TRUST_POLICY`.

Keep the resulting validation evidence in the deployment or Guardian review record, not in this public repository. A regional or geographic profile requires a separately reviewed least-privilege policy; do not copy the global-profile clauses unchanged. Structural validation does not prove that a deployed role is authorized to invoke the selected model or profile.

Resolve any `ERROR` or `SECURITY_WARNING` findings before deployment. Also review generated AgentCore CLI roles and synthesized CDK templates; do not assume generated roles are least privilege for your workload.

## Coordinator configuration

| Environment variable | Purpose |
| --- | --- |
| `REMOTE_SPECIALIST_RUNTIME_ARN` | Runtime ARN of the deployed specialist. If unset, the task fails with a message that names this variable |
| `BEDROCK_MODEL_ID` | Model or inference profile ID. Defaults to `global.anthropic.claude-sonnet-5` |
| `AGENTCORE_RUNTIME_URL` | URL advertised in the coordinator AgentCard. `bedrock_agentcore.runtime.serve_a2a` reads the same variable and overwrites the card URL with it. Without it, the card advertises `http://localhost:9000/`, which is the in-container address AgentCore proxies to on port 9000 |

The card uses MIME types (`text/plain`) for input and output modes, matching the local specialist.

## SDK versions and wire compatibility

The templates intentionally use two A2A SDK major versions:

- Coordinator: `a2a-sdk[http-server]==1.3.0`, through `bedrock-agentcore[a2a-v1]`.
- Specialist: `a2a-sdk==0.3.26`, through `bedrock-agentcore[a2a]`. The local demo in `talk/` uses the same 0.3 line.

The coordinator calls the specialist with 0.3 JSON-RPC (`message/send`, `kind`-tagged parts). This works for two reasons that were checked by reading the installed packages and running them in-process:

1. The specialist is a 0.3 server, so it speaks 0.3 natively.
2. `serve_a2a` builds the 1.x server with `enable_v0_3_compat=True`, so the coordinator itself also accepts 0.3 requests such as the ones sent by `talk/run_agentcore_demo.py`. A 1.x server answers a 0.3 `message/send` with a 0.3-shaped task (lowercase states such as `completed`, `kind` fields).

The test `tests/test_wire_compat.py` in the coordinator project runs this against the real 1.x server stack, so an SDK upgrade that drops the compatibility layer fails the test. The coordinator also accepts the 1.x enum spelling of states (`TASK_STATE_COMPLETED`) when parsing the specialist response.

Not verified: behavior of a deployed AgentCore runtime end to end, including session affinity and expiry, the `GetAgentCard` response shape, and resume across two real runtimes. Everything above was checked in-process or with mocks, not through AgentCore.

## Run the coordinator tests

The coordinator is a separate project with its own lock file. Tests mock `invoke_agent_runtime` and run without AWS credentials:

```zsh
cd agentcore/langgraph/app/a2a_langgraph_coordinator
uv sync
uv run python -m unittest discover -s tests -v
```

## Deploy order

1. Deploy the Strands specialist.
2. Record its runtime ARN in local deployment configuration.
3. Set `REMOTE_SPECIALIST_RUNTIME_ARN` for the LangGraph coordinator from that local configuration.
4. Attach the reviewed, scoped coordinator policy.
5. Deploy the LangGraph coordinator.
6. Invoke the coordinator with SigV4 and confirm the remote A2A task completes.

## Cost

You can incur charges for AgentCore Runtime usage, Amazon Bedrock inference, CloudWatch logs, and any resources created by the AgentCore CLI or CDK. Review current [AgentCore pricing](https://aws.amazon.com/bedrock/agentcore/pricing/) and [Amazon Bedrock pricing](https://aws.amazon.com/bedrock/pricing/) before deployment. The global inference profile may route inference to another Region.

## Cleanup

Run cleanup separately from **each** dedicated non-production project folder:

```zsh
# In the A2AStrandsSpecialist project folder
agentcore remove all
agentcore deploy --target default

# In the A2ALangGraphCoordinator project folder
agentcore remove all
agentcore deploy --target default
```

For each project, review the deployment change set before applying it and confirm its managed runtimes are gone after deployment. Then check the target account for retained CloudWatch log groups, deployment build artifacts, manually created IAM roles, and any external artifacts referenced by the project. Delete only retained resources belonging to this dedicated non-production sample through your organization’s approved process. Keep shared CDK bootstrap resources because they can be used by other projects.

Cleanup removes resources tracked by each AgentCore project on its next deployment, including its runtimes and CLI-managed execution roles or logging resources. It does not remove shared CDK bootstrap resources, manually created IAM roles, separately created log groups, or external artifacts.

## Security notes

- The templates set `authorizerType` to `AWS_IAM` for managed A2A endpoints.
- Use SigV4 for service-to-service invocation and scope permissions to specific runtime and endpoint ARNs.
- Do not expose local development servers beyond loopback.
- Do not store credentials, real account IDs, runtime ARNs, or deployment target files in source control.
- Validate caller input before passing it to an agent framework, including any structured message history.
- Do not send sensitive, personal, or customer data in prompts. Before managed deployment, configure access control and retention for runtime logs and traces.
- Before sharing a managed endpoint with other callers, configure an AWS Budgets alert and appropriate runtime invocation, concurrency, and request-size limits.
- Update `aws-opentelemetry-distro` when a release that includes `opentelemetry-api` 1.45.2 or later is available.
