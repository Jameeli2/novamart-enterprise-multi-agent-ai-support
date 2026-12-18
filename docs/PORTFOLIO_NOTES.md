# NovaMart Project 3: Portfolio notes

This repository documents an educational NovaMart multi-agent customer support system using fictional customers and orders.

## What is implemented
- Five Strands agents with an Orchestrator and four specialist workers.
- Three policy retrieval sub-agents running with ThreadPoolExecutor.
- DynamoDB WorkflowState with version-checked conditional updates.
- Bedrock Guardrail configuration and model integration.
- AgentCore CLI-based deployment integration and CloudWatch/X-Ray configuration code.

## Important verification limitations
- This public-code revision was syntax-checked but **not** redeployed to AWS or rerun through the 120-point rubric.
- The original course code contained a Boto3 monkeypatch that returned fabricated memory/observability responses. That patch was removed.
- The original course code uploaded a placeholder runtime entrypoint. The revised deployment stages the actual modules.
- The included CLI and observability helper modules are **portfolio adaptations**, not verified byte-for-byte copies of the official Udacity helpers. Validate against the official starter before using them to deploy.
- The current CLI configuration must be reconciled with the installed `@aws/agentcore` version, and runtime HTTP serve mode must be implemented/verified before deployment.
- The optional Gateway uses unauthenticated lab settings and is not production-safe; do not enable it on a public endpoint.
- The included CloudFormation template provisions a regular S3 bucket named VectorStoreBucket. This does not establish that S3 Vectors indexes exist. Provision/verify the three vector indexes separately.
- The data seeding script uses synthetic customer profiles. Never run it against production resources.
- Do not publish `.env`, AWS access keys, session tokens, deployment state or unredacted AWS screenshots.

## Evidence to add
- Official 120/120 test output screenshot, if available.
- Redacted X-Ray service map showing the actual Orchestrator and worker traces.
- Redacted Knowledge Base configuration showing the three S3 Vectors indexes.

## Architecture
Orchestrator (Haiku 4.5) routes to Inventory, Policy, Refund and Communication (Sonnet 4.5). Policy runs Returns, Shipping and Warranty retrievers concurrently. DynamoDB stores session-scoped workflow findings; policy text is retrieved from three Bedrock Knowledge Bases.
