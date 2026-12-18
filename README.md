# 🤖 NovaMart: Enterprise Multi-Agent AI Customer Support System

### Intelligent Customer Support Powered by Amazon Bedrock AgentCore and Strands Agents SDK

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![AWS](https://img.shields.io/badge/AWS-Amazon_Bedrock-orange)
![Agentic AI](https://img.shields.io/badge/AI-Multi--Agent_Systems-purple)
![RAG](https://img.shields.io/badge/Architecture-Parallel_RAG-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

NovaMart is an e-commerce company that receives thousands of customer support requests daily.

Traditional customer support workflows require employees to manually retrieve order information, interpret return policies, determine refund eligibility, and prepare customer responses.

This project explores how enterprise AI systems can automate these workflows through coordinated artificial intelligence agents.

The solution uses **Amazon Bedrock AgentCore**, the **Strands Agents SDK**, **Amazon DynamoDB**, and **Retrieval-Augmented Generation (RAG)** to implement a modular multi-agent customer support architecture.

Five specialised AI agents collaborate to understand requests, retrieve information, evaluate policies, and prepare customer-facing responses.

---

## 🎯 Project Objectives

The primary objectives are to:

- Design an enterprise multi-agent architecture.
- Implement intelligent request routing.
- Integrate specialist AI agents using the Strands SDK.
- Retrieve customer and order information from DynamoDB.
- Implement parallel RAG across three Knowledge Bases.
- Apply policy-based refund eligibility decisions.
- Maintain shared workflow state using optimistic locking.
- Deploy the application to Amazon Bedrock AgentCore Runtime.
- Implement enterprise safety policies using Bedrock Guardrails.
- Enable session memory.
- Monitor agent activity using CloudWatch and AWS X-Ray.

---

## 🏗️ System Architecture

The system follows an **Orchestrator → Workers** architecture.

A central Orchestrator Agent coordinates four specialist agents.

### Architecture Components

| Component | Responsibility |
|---|---|
| Orchestrator Agent | Understands requests and coordinates specialists |
| Inventory Agent | Retrieves customer and order information |
| Policy Agent | Retrieves and synthesises company policies |
| Refund Agent | Evaluates refund and return eligibility |
| Communication Agent | Prepares customer-facing responses |
| Amazon DynamoDB | Stores customer, order and workflow data |
| Bedrock Knowledge Bases | Provides grounded policy information |
| AgentCore Runtime | Hosts the deployed agent application |
| AgentCore Memory | Supports conversational context |
| Bedrock Guardrails | Applies safety and content restrictions |
| CloudWatch | Collects application logs |
| AWS X-Ray | Provides distributed tracing |

---

## 🧠 The Five AI Agents

### 1. Orchestrator Agent

The Orchestrator Agent is responsible for coordinating the customer support workflow.

Its responsibilities include:

- Understanding customer intent.
- Initialising workflow sessions.
- Routing requests to specialist agents.
- Managing shared WorkflowState.
- Enforcing the required execution sequence.
- Delegating final responses to the Communication Agent.

**Model:** Claude Haiku 4.5

**Temperature:** 0.0

The low temperature supports consistent routing decisions.

### 2. Inventory Agent

The Inventory Agent retrieves customer and order information from Amazon DynamoDB.

Its tools include:

- `check_order_status`
- `get_customer_tier`
- `list_customer_orders`

The agent retrieves factual information without making refund eligibility decisions.

**Model:** Claude Sonnet 4.5

**Temperature:** 0.1

### 3. Policy Agent

The Policy Agent provides grounded answers to customer questions about company policies.

It coordinates three specialist retrieval agents:

1. Returns Policy Retriever
2. Shipping Policy Retriever
3. Warranty Policy Retriever

Each retriever searches a dedicated Amazon Bedrock Knowledge Base.

The results are combined into a grounded policy response.

**Model:** Claude Sonnet 4.5

**Temperature:** 0.2

### 4. Refund Agent

The Refund Agent evaluates customer return requests.

It uses:

- Customer membership information.
- Order details.
- Purchase and delivery dates.
- Company return policies.

The demonstration business rules specify:

| Customer Tier | Return Window |
|---|---|
| Standard | 30 days |
| Premium | 60 days |

The Refund Agent uses shared workflow information to determine eligibility.

**Model:** Claude Sonnet 4.5

**Temperature:** 0.1

### 5. Communication Agent

The Communication Agent produces the final customer-facing response.

It:

- Retrieves the complete workflow context.
- Combines findings from specialist agents.
- Communicates decisions clearly.
- Maintains a professional, helpful tone.

**Model:** Claude Sonnet 4.5

**Temperature:** 0.3

The Orchestrator delegates final response composition to this agent.

---

## 📚 Parallel Multi-Agent RAG

One of the project's central architectural features is parallel Retrieval-Augmented Generation.

Instead of using a single Knowledge Base for all company policies, the system separates information into three specialised domains.

### Knowledge Bases

| Knowledge Base | Information |
|---|---|
| Returns Policy KB | Returns and refund policies |
| Shipping Policy KB | Delivery and shipping policies |
| Warranty Policy KB | Product warranty policies |

Each Knowledge Base uses:

- Amazon Titan Embed Text v2.
- Amazon S3 policy documents.
- Amazon S3 Vectors.
- A dedicated vector index.

### Parallel Retrieval

The Policy Agent uses Python's `ThreadPoolExecutor` to retrieve information concurrently.

The implementation is designed to use:

- `ThreadPoolExecutor(max_workers=3)`
- `as_completed()`
- `retrieve_from_knowledge_base()`

The three retrieval agents gather relevant policy passages, which the Policy Agent synthesises into a customer response.

### Benefits

- Separation of policy domains.
- Modular knowledge management.
- Concurrent retrieval.
- Grounded customer responses.
- Easier extension to additional policy categories.

---

## 🗄️ Shared WorkflowState with DynamoDB

The system uses a shared DynamoDB record to coordinate work between agents.

Each customer request is associated with a session identifier.

The WorkflowState stores information such as:

- Customer identifier.
- Session identifier.
- Inventory findings.
- Policy findings.
- Refund decisions.
- Communication results.
- Workflow version.

### Optimistic Locking

The project uses optimistic locking to protect shared workflow data.

Each update includes an `expected_version`.

An update succeeds only when the stored version matches the expected version.

This helps prevent concurrent agents from overwriting one another's findings.

---

## 🔐 Enterprise AI Guardrails

Amazon Bedrock Guardrails provides configurable safety controls.

The project specifies the following protections.

### Content Filtering

| Category | Filter Strength |
|---|---|
| Sexual content | HIGH |
| Violence | HIGH |
| Hate | HIGH |
| Insults | MEDIUM |
| Misconduct | MEDIUM |

### Sensitive Information Protection

- Block credit card numbers.
- Block Social Security numbers.
- Anonymise email addresses.
- Anonymise phone numbers.

### Restricted Topics

The demonstration guardrail restricts:

- Competitor product discussions.
- Pricing negotiations.
- Legal threats.

The pricing restriction is designed to distinguish price negotiations from legitimate arithmetic involving specified prices and discounts.

### Additional Protection

- Managed profanity filtering.
- Friendly blocked-input messages.
- Friendly blocked-output messages.
- Versioned guardrail configuration.

---

## 🧠 AgentCore Memory

The project uses Amazon Bedrock AgentCore Memory to support conversational context.

The memory configuration includes:

- Session-summary memory strategy.
- Seven-day event retention.
- AgentCore-managed memory resources.

This enables the architecture to maintain relevant conversational context across interactions.

---

## 📊 Observability and Monitoring

Enterprise AI systems require visibility into how decisions are made.

This project incorporates:

### Amazon CloudWatch

CloudWatch supports:

- Agent execution logs.
- Tool invocation records.
- Application diagnostics.
- Error investigation.

### AWS X-Ray

X-Ray provides distributed tracing across the multi-agent workflow.

The intended trace includes:

- Orchestrator Agent.
- Specialist worker agents.
- Knowledge Base retrieval operations.
- Tool execution steps.

The project configures a development tracing sampling rate of 100%.

This makes it possible to inspect the execution path of individual requests.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Amazon Bedrock | Foundation model access |
| Amazon Bedrock AgentCore | Agent runtime and memory |
| Strands Agents SDK | Multi-agent orchestration |
| Claude Haiku 4.5 | Orchestrator reasoning |
| Claude Sonnet 4.5 | Specialist agent reasoning |
| Amazon DynamoDB | Customer, order and workflow data |
| Amazon S3 | Policy document storage |
| Amazon S3 Vectors | Vector storage |
| Amazon Bedrock Knowledge Bases | RAG |
| Amazon Titan Embed Text v2 | Text embeddings |
| Amazon Bedrock Guardrails | AI safety controls |
| AWS CloudFormation | Infrastructure provisioning |
| Amazon CloudWatch | Logging and monitoring |
| AWS X-Ray | Distributed tracing |

---

## 📂 Project Structure

The repository is organised around the original Udacity project architecture.

```text
novamart-enterprise-multi-agent-ai-support/
│
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── config.py
│
├── src/
│   ├── agent_orchestrator.py
│   ├── agent_utils.py
│   ├── agent_observability.py
│   ├── bedrock_kb_retrieval.py
│   ├── agentcore_cli.py
│   └── demo.py
│
├── infrastructure/
│   ├── starter_stack.yaml
│   ├── seed_data.py
│   └── cleanup.py
│
├── tests/
│   └── test_agent.py
│
└── docs/
    ├── ARCHITECTURE.md
    ├── TEST_EVIDENCE.md
    ├── REFLECTION.md
    └── screenshots/
```

The final repository structure will reflect the source files included in the published implementation.

---

## 🧪 Testing and Validation

The project includes automated and end-to-end testing requirements.

### Automated Tests

```bash
python tests/test_agent.py task2
python tests/test_agent.py task3
python tests/test_agent.py task4
python tests/test_agent.py task5
python tests/test_agent.py task6
```

### Complete Test Suite

```bash
python tests/test_agent.py all
```

### End-to-End Scenarios

**Scenario 1: Return Request**

Customer request:

"I want to return my order ORD-27176."

Expected routing:

Orchestrator → Inventory → Refund → Communication

**Scenario 2: Policy Question**

Customer request:

"What is the return policy for premium customers?"

Expected routing:

Orchestrator → Policy → Communication

The Policy Agent coordinates three parallel Knowledge Base retrievers.

**Scenario 3: Calculation**

Customer request:

"How much are 5 items at $29.99 with 10% off?"

Expected routing:

Orchestrator → Communication

### Test Evidence

The project's testing evidence will be documented in:

`docs/TEST_EVIDENCE.md`

Screenshots will be stored in:

`docs/screenshots/`

Evidence should include the automated test results and an AWS X-Ray Service Map showing the multi-agent execution path.

---
## 🏆 Project Testing Results

The implementation achieved a perfect automated assessment score.

**Final Score: 120/120 (100%)**

![Project 3 Test Results](docs/Screenshots/01-tests-120-of-120.png.png)

## 📊 AWS X-Ray Distributed Tracing

The AWS X-Ray Service Map demonstrates the multi-agent execution architecture, including the Orchestrator, specialist workers, and policy Knowledge Base retrieval nodes.

![NovaMart X-Ray Service Map](docs/Screenshots/02-xray-trace-map.png.png)

**Note:** These screenshots document the original tested implementation. The revised public portfolio code has not been independently redeployed or retested.

## ⚙️ Deployment Overview

The project uses AWS CloudFormation and the AgentCore CLI.

### 1. Deploy Foundation Infrastructure

The CloudFormation stack provisions:

- DynamoDB tables.
- S3 policy document storage.
- S3 Vectors resources.
- IAM execution roles.
- CloudWatch logging resources.

### 2. Seed Demonstration Data

```bash
python infrastructure/seed_data.py
```

### 3. Configure Environment Variables

Copy the example configuration:

```bash
cp .env.example .env
```

Populate the required values privately.

### 4. Configure Knowledge Bases

Create and synchronise the three policy Knowledge Bases.

### 5. Deploy the Agent

```bash
python src/agent_orchestrator.py deploy
```

### 6. Run Tests

```bash
python tests/test_agent.py all
```

**Note:** Deployment requires a correctly configured AWS account, suitable IAM permissions, the required models, and the project infrastructure.

---

## 🔒 Security Considerations

The project uses fictional customer and order data for educational purposes.

Production improvements would include:

1. Customer authentication and authorisation.
2. Least-privilege IAM permissions.
3. Secure management of environment variables.
4. Protection of customer information.
5. Validation of refund eligibility.
6. Idempotent financial operations.
7. Secure session management.
8. Guardrail testing against adversarial inputs.
9. Monitoring and alerting.
10. Cost controls and resource cleanup.

AWS credentials and populated `.env` files must never be committed to a public repository.

---

## 📈 Future Improvements

Potential enhancements include:

- AWS Cognito customer authentication.
- A React-based customer support interface.
- Persistent session storage using DynamoDB.
- CloudWatch operational dashboards.
- Automated CI/CD pipelines.
- Additional specialist AI agents.
- Structured agent response validation.
- More advanced workflow recovery.
- Automated Guardrail testing.
- Human approval for sensitive refund operations.

---

## 🎓 Skills Demonstrated

This project demonstrates knowledge of:

- Enterprise AI architecture.
- Multi-agent system design.
- Agent orchestration.
- Amazon Bedrock AgentCore.
- Strands Agents SDK.
- Parallel Retrieval-Augmented Generation.
- DynamoDB optimistic locking.
- Cloud infrastructure provisioning.
- AI safety and Guardrails.
- Distributed tracing.
- AWS observability.
- Production-oriented AI engineering.

---

## 📚 Project Background

The project explores enterprise multi-agent architectures using AWS-managed AI services.


**Documentation:**

- https://strandsagents.com/
- https://docs.aws.amazon.com/bedrock-agentcore/
- https://docs.aws.amazon.com/bedrock/

---

## 👤 Author

**Jameeli2**

AI Engineering | Agentic AI | Multi-Agent Systems | AWS Cloud | Python

GitHub: https://github.com/Jameeli2

---

## 📄 License

This project is distributed under the MIT License.

See the LICENSE file for details.
