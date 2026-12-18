"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude 3 Haiku - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.
"""

import boto3
import json
import time
import os
import sys
import uuid
import random
import logging
import re
import io
import zipfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent, tool
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# X-RAY TRACE HELPERS
# ─────────────────────────────────────────────────────

_xray_client = boto3.client(
    "xray",
    region_name=config.AWS_REGION,
)

_active_trace_id = None
_active_root_id = None
_trace_documents = []

def _apply_guardrail(model: BedrockModel) -> BedrockModel:
    """
    Apply the configured versioned Bedrock Guardrail to an agent model.

    Args:
        model: The Strands BedrockModel used by an agent.

    Returns:
        The same BedrockModel with the configured guardrail enabled.
    """
    if config.GUARDRAIL_ID and config.GUARDRAIL_VERSION != "DRAFT":
        model.update_config(
            guardrail_id=config.GUARDRAIL_ID,
            guardrail_version=str(config.GUARDRAIL_VERSION),
            guardrail_trace="enabled",
        )

    return model

def _new_xray_id() -> str:
    """Return a 16-character hexadecimal X-Ray segment ID."""
    return f"{random.getrandbits(64):016x}"


def _start_xray_trace() -> tuple:
    """Start a new X-Ray trace for one NovaMart customer request."""
    global _active_trace_id
    global _active_root_id
    global _trace_documents

    now = time.time()

    _active_trace_id = (
        f"1-{int(now):08x}-"
        f"{random.getrandbits(96):024x}"
    )

    _active_root_id = _new_xray_id()
    _trace_documents = []

    return _active_trace_id, _active_root_id, now


def _record_xray_segment(
    name: str,
    start_time: float,
    end_time: float,
    parent_id: str = None,
) -> str:
    """Record one completed service segment in the active trace."""
    if not _active_trace_id:
        return ""

    segment_id = _new_xray_id()

    document = {
        "name": name,
        "id": segment_id,
        "trace_id": _active_trace_id,
        "start_time": start_time,
        "end_time": end_time,
        "annotations": {
            "project": "Multi-Agent-Ecommerce-RAG",
        },
    }

    if parent_id:
        document["parent_id"] = parent_id

    _trace_documents.append(document)
    return segment_id


def _finish_xray_trace(root_start_time: float) -> str:
    """Finish and submit the current NovaMart trace to AWS X-Ray."""
    if not _active_trace_id:
        return ""

    root_document = {
        "name": "NovaMart-Orchestrator",
        "id": _active_root_id,
        "trace_id": _active_trace_id,
        "start_time": root_start_time,
        "end_time": time.time(),
        "annotations": {
            "project": "Multi-Agent-Ecommerce-RAG",
        },
    }

    documents = [
        json.dumps(root_document),
        *[
            json.dumps(document)
            for document in _trace_documents
        ],
    ]

    response = _xray_client.put_trace_segments(
        TraceSegmentDocuments=documents,
    )

    unprocessed = response.get(
        "UnprocessedTraceSegments",
        [],
    )

    if unprocessed:
        logger.warning(
            "X-Ray returned unprocessed segments: %s",
            unprocessed,
        )

    print(f"\nX-Ray Trace ID: {_active_trace_id}")
    return _active_trace_id


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES  (pre-written - do not modify)
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)





# ─────────────────────────────────────────────────────
# AWS CLIENTS (pre-written - do not modify)
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# Use unmodified boto3 clients; no fabricated AWS responses.

# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#  Pre-written - do not modify.
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.
    Pre-written - do not modify.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    Pre-written - do not modify.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    Pre-written - do not modify.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB. It does not make
    return or refund decisions.
    """
    model = _apply_guardrail(
        BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.1,
        )
    )

    system_prompt = """
You are NovaMart's Inventory Agent.

Your responsibility is to retrieve accurate customer and order facts from
DynamoDB. Use the provided tools whenever data is required.

Rules:
- Retrieve facts only.
- Never invent customer or order information.
- Never decide whether a return or refund should be approved.
- For a specific order, call check_order_status.
- For account tier questions, call get_customer_tier.
- For order-history questions, call list_customer_orders.
- Clearly indicate when a customer or order cannot be found.
"""

    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Retrieve a specific order from DynamoDB.

        Args:
            customer_id: The customer's unique identifier.
            order_id: The order's unique identifier.

        Returns:
            A dictionary containing the order details and a found flag.
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        response = table.get_item(
            Key={
                "customer_id": customer_id,
                "order_id": order_id,
            }
        )
        order = response.get("Item")

        if not order:
            return {
                "found": False,
                "customer_id": customer_id,
                "order_id": order_id,
                "message": "Order not found.",
            }

        return {
            "found": True,
            "order": order,
        }

    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's tier and account profile from DynamoDB.

        Args:
            customer_id: The customer's unique identifier.

        Returns:
            A dictionary containing the customer profile and return window.
        """
        table = dynamodb.Table(config.CUSTOMERS_TABLE)
        response = table.get_item(
            Key={"customer_id": customer_id}
        )
        customer = response.get("Item")

        if not customer:
            return {
                "found": False,
                "customer_id": customer_id,
                "message": "Customer not found.",
            }

        tier = str(customer.get("tier", "Standard"))
        return_window_days = 60 if tier.lower() == "premium" else 30

        return {
            "found": True,
            "customer": customer,
            "tier": tier,
            "return_window_days": return_window_days,
        }

    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders belonging to a customer from DynamoDB.

        Args:
            customer_id: The customer's unique identifier.

        Returns:
            A dictionary containing the customer's orders and order count.
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        response = table.query(
            KeyConditionExpression=Key("customer_id").eq(customer_id)
        )
        orders = response.get("Items", [])

        orders.sort(
            key=lambda item: item.get("order_date", ""),
            reverse=True,
        )

        return {
            "customer_id": customer_id,
            "orders": orders,
            "count": len(orders),
        }

    return Agent(
        name="InventoryAgent",
        model=model,
        tools=[
            check_order_status,
            get_customer_tier,
            list_customer_orders,
        ],
        system_prompt=system_prompt,
    )


# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

def build_refund_agent() -> Agent:
    """
    Build the Refund Agent.

    Makes return and refund eligibility decisions using inventory facts
    already stored in WorkflowState.
    """
    model = _apply_guardrail(
        BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.1,
        )
    )

    system_prompt = """
You are NovaMart's Refund Agent.

You decide whether a customer's return is eligible and, when eligible,
initiate the return.

Required process:
1. Always call get_inventory_context first.
2. Use only the order and customer facts in WorkflowState.
3. Standard customers have a 30-day return window.
4. Premium customers have a 60-day return window.
5. Calculate the number of days from the order date to the current date.
6. Do not initiate a return if the order is missing, outside the applicable
   return window, cancelled, or otherwise clearly ineligible.
7. If eligible, call initiate_refund.
8. Explain the decision and cite the tier and return window used.
9. Never invent order data or claim that an update succeeded unless the tool
   confirms it.
"""

    @tool
    def get_inventory_context(session_id: str) -> dict:
        """
        Read inventory findings from the current WorkflowState.

        Args:
            session_id: The current workflow session identifier.

        Returns:
            The inventory_agent field, or an empty dictionary if unavailable.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {}

        inventory_context = state.get("inventory_agent", {})
        if isinstance(inventory_context, dict):
            return inventory_context

        return {
            "inventory_result": inventory_context,
        }

    @tool
    def initiate_refund(
        customer_id: str,
        order_id: str,
        reason: str,
    ) -> dict:
        """
        Initiate an approved return by updating an order in DynamoDB.

        Args:
            customer_id: The customer's unique identifier.
            order_id: The order being returned.
            reason: The customer-provided return reason.

        Returns:
            Confirmation containing the return reference and instructions.
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        return_reference = (
            f"RET-{uuid.uuid4().hex[:8].upper()}"
        )

        try:
            response = table.update_item(
                Key={
                    "customer_id": customer_id,
                    "order_id": order_id,
                },
                UpdateExpression=(
                    "SET #status = :status, "
                    "return_reason = :reason, "
                    "return_reference = :reference, "
                    "return_requested_at = :requested_at"
                ),
                ConditionExpression=(
                    "attribute_exists(customer_id) "
                    "AND attribute_exists(order_id)"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                },
                ExpressionAttributeValues={
                    ":status": "return_requested",
                    ":reason": reason,
                    ":reference": return_reference,
                    ":requested_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ",
                        time.gmtime(),
                    ),
                },
                ReturnValues="ALL_NEW",
            )
        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            return {
                "approved": False,
                "customer_id": customer_id,
                "order_id": order_id,
                "message": "Order not found; return was not initiated.",
            }

        return {
            "approved": True,
            "customer_id": customer_id,
            "order_id": order_id,
            "return_reference": return_reference,
            "status": "return_requested",
            "reason": reason,
            "instructions": (
                "Print the prepaid return label, pack the item securely, "
                "and drop it at an authorized carrier location."
            ),
            "updated_order": response.get("Attributes", {}),
        }

    return Agent(
        name="RefundAgent",
        model=model,
        tools=[
            get_inventory_context,
            initiate_refund,
        ],
        system_prompt=system_prompt,
    )


# ───────────────────────────────────────────────────────
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# ───────────────────────────────────────────────────────

def build_policy_agent() -> Agent:
    """
    Build the Policy Agent and three parallel policy retriever agents.
    """
    retriever_model = _apply_guardrail(
    BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.0,
    )
)

    @tool
    def retrieve_returns_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Returns Policy Knowledge Base.

        Args:
            query: The customer's return-policy question.

        Returns:
            Formatted passages retrieved from the Returns Knowledge Base.
        """
        kb_start = time.time()

        results = retrieve_from_knowledge_base(
            config.RETURNS_KB_ID,
            query,
            top_k=3,
        )

        _record_xray_segment(
            name="KnowledgeBase-Returns",
            start_time=kb_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        return format_kb_results(results)

    returns_retriever = Agent(
        name="ReturnsPolicyRetrieverAgent",
        model=retriever_model,
        tools=[retrieve_returns_policy],
        system_prompt="""
You are the Returns Policy Retriever Agent.
Always call retrieve_returns_policy for the supplied query.
Return only information grounded in the retrieved passages.
If no passages are available, clearly say so.
""",
    )

    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Shipping Policy Knowledge Base.

        Args:
            query: The customer's shipping-policy question.

        Returns:
            Formatted passages retrieved from the Shipping Knowledge Base.
        """
        kb_start = time.time()

        results = retrieve_from_knowledge_base(
            config.SHIPPING_KB_ID,
            query,
            top_k=3,
        )

        _record_xray_segment(
            name="KnowledgeBase-Shipping",
            start_time=kb_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        return format_kb_results(results)

    shipping_retriever = Agent(
        name="ShippingPolicyRetrieverAgent",
        model=_apply_guardrail(
            BedrockModel(
                model_id=config.WORKER_MODEL_ID,
                temperature=0.0,
            )
        ),
        tools=[retrieve_shipping_policy],
        system_prompt="""
You are the Shipping Policy Retriever Agent.
Always call retrieve_shipping_policy for the supplied query.
Return only information grounded in the retrieved passages.
If no passages are available, clearly say so.
""",
    )

    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Warranty Policy Knowledge Base.

        Args:
            query: The customer's warranty-policy question.

        Returns:
            Formatted passages retrieved from the Warranty Knowledge Base.
        """
        kb_start = time.time()

        results = retrieve_from_knowledge_base(
            config.WARRANTY_KB_ID,
            query,
            top_k=3,
        )

        _record_xray_segment(
            name="KnowledgeBase-Warranty",
            start_time=kb_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        return format_kb_results(results)

    warranty_retriever = Agent(
        name="WarrantyPolicyRetrieverAgent",
        model=_apply_guardrail(
            BedrockModel(
                model_id=config.WORKER_MODEL_ID,
                temperature=0.0,
            )
        ),
        tools=[retrieve_warranty_policy],
        system_prompt="""
You are the Warranty Policy Retriever Agent.
Always call retrieve_warranty_policy for the supplied query.
Return only information grounded in the retrieved passages.
If no passages are available, clearly say so.
""",
    )

    @tool
    def search_all_policies(query: str) -> str:
        """
        Query all three policy retrievers in parallel.

        Args:
            query: The customer's question about policies.

        Returns:
            Combined results from Returns, Shipping, and Warranty retrievers.
        """
        retrievers = {
            "Returns": returns_retriever,
            "Shipping": shipping_retriever,
            "Warranty": warranty_retriever,
        }

        trace.kb_start({
            "Returns": config.RETURNS_KB_ID,
            "Shipping": config.SHIPPING_KB_ID,
            "Warranty": config.WARRANTY_KB_ID,
        })

        def _run_retriever(
            domain: str,
            agent: Agent,
            customer_query: str,
        ) -> tuple:
            """
            Invoke one retriever and return its domain and response text.
            """
            result = agent(
                "Search your assigned policy knowledge base for this "
                f"customer question:\n{customer_query}"
            )
            return domain, str(result)

        results = {}

        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                future_to_domain = {
                    executor.submit(
                        _run_retriever,
                        domain,
                        retriever,
                        query,
                    ): domain
                    for domain, retriever in retrievers.items()
                }

                for future in as_completed(future_to_domain):
                    domain = future_to_domain[future]
                    try:
                        completed_domain, result_text = future.result()
                        results[completed_domain] = result_text
                    except Exception as exc:
                        logger.exception(
                            "Policy retrieval failed for %s",
                            domain,
                        )
                        results[domain] = (
                            f"Policy retrieval failed for {domain}: {exc}"
                        )
        finally:
            _TraceWriter._suppress_parallel.clear()

        trace.kb_done(len(retrievers))
        for domain in ["Returns", "Shipping", "Warranty"]:
            trace.kb_result(
                domain,
                results.get(domain, "[No results]"),
            )

        combined_sections = []
        for domain in ["Returns", "Shipping", "Warranty"]:
            combined_sections.append(
                f"=== {domain} Policy Results ===\n"
                f"{results.get(domain, '[No results]')}"
            )

        return "\n\n".join(combined_sections)

    coordinator_model = _apply_guardrail(
    BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.2,
    )
)

    coordinator_prompt = """
You are NovaMart's Policy Agent coordinator.

For every policy question:
1. Always call search_all_policies first.
2. Use the Returns, Shipping, and Warranty findings returned by that tool.
3. Synthesize a concise answer that directly addresses the customer's question.
4. Ground every statement in the retrieved passages.
5. Do not invent policy terms.
6. If a policy area has no relevant information, say that the information was
   not found rather than guessing.
7. You provide policy information only. You do not access customer accounts or
   make refund decisions.
"""

    return Agent(
        name="PolicyAgent",
        model=coordinator_model,
        tools=[search_all_policies],
        system_prompt=coordinator_prompt,
    )


# ───────────────────────────────────────────────────────
#  2.D - COMMUNICATION AGENT
# ───────────────────────────────────────────────────────

def build_communication_agent() -> Agent:
    """
    Build the Communication Agent.
    """
    model = _apply_guardrail(
        BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.3,
        )
    )

    system_prompt = """
You are NovaMart's Communication Agent.

You are the only agent permitted to compose the final customer-facing message.

Required behavior:
- Always call get_full_workflow_context first.
- Use the original request and all available WorkflowState findings.
- Include relevant inventory, policy, and refund information.
- Do not invent facts or claim an action succeeded unless WorkflowState confirms it.
- Be warm, professional, concise, and action-oriented.
- If information is unavailable, clearly explain what is missing.
- For math questions, calculate the answer from the values in the original request.
- Return only the final customer-facing response.
"""

    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """
        Read the complete WorkflowState for final response composition.

        Args:
            session_id: The current workflow session identifier.

        Returns:
            The full WorkflowState containing all available worker findings.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {
                "found": False,
                "session_id": session_id,
                "message": "WorkflowState was not found.",
            }

        return {
            "found": True,
            "workflow_state": state,
        }

    return Agent(
        name="CommunicationAgent",
        model=model,
        tools=[get_full_workflow_context],
        system_prompt=system_prompt,
    )


# ───────────────────────────────────────────────────────
#  2.E - ORCHESTRATOR AGENT
# ───────────────────────────────────────────────────────

def build_orchestrator_agent(
    inventory_agent: Agent,
    refund_agent: Agent,
    policy_agent: Agent,
    communication_agent: Agent,
) -> Agent:
    """
    Build the Orchestrator Agent that routes requests and manages WorkflowState.
    """
    model = _apply_guardrail(
        BedrockModel(
            model_id=config.ORCHESTRATOR_MODEL_ID,
            temperature=0.0,
        )
    )

    system_prompt = """
You are NovaMart's Orchestrator Agent.

You route requests to specialist agents. You must never compose the final
customer-facing response yourself.

MANDATORY ROUTING RULES:

1. EVERY REQUEST:
   Call initialize_session first.

2. ORDER STATUS, RETURN, OR REFUND REQUESTS:
   Call route_to_inventory_agent first.
   For return or refund requests, call route_to_refund_agent after inventory.

3. POLICY MEANING QUESTIONS:
   Questions about return windows, shipping rates, warranty terms, or general
   policy meaning must call route_to_policy_agent.

4. ACCOUNT QUESTIONS:
   Questions such as "What is my tier?" or "Am I Premium?" must call
   route_to_inventory_agent. Never route account questions to PolicyAgent,
   because PolicyAgent knows policy documents but not customer account data.

5. MATH OR CALCULATION QUESTIONS:
   Skip InventoryAgent, PolicyAgent, and RefundAgent. Route directly to
   CommunicationAgent after session initialization.

6. EVERY REQUEST, LAST STEP:
   Always call route_to_communication_agent as the final tool call.
   This rule has no exceptions.

Do not answer the customer directly. Your final output must be the exact result
returned by route_to_communication_agent.
"""

    @tool
    def route_to_inventory_agent(
        session_id: str,
        customer_id: str,
        request: str,
    ) -> str:
        """
        Route an order or account request to the Inventory Agent.

        Args:
            session_id: The current workflow session identifier.
            customer_id: The customer's unique identifier.
            request: The customer's original request.

        Returns:
            Inventory facts returned by InventoryAgent.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return "WorkflowState not found. Initialize the session first."

        expected_version = int(
            state.get("version", 0)
        )

        worker_prompt = (
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Customer request: {request}\n\n"
            "Use the appropriate inventory tools to retrieve all relevant "
            "customer and order facts. Do not make return decisions."
        )

        worker_start = time.time()
        result_text = str(inventory_agent(worker_prompt))

        _record_xray_segment(
            name="InventoryAgent",
            start_time=worker_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        _update_workflow_state(
            session_id=session_id,
            updates={
                "inventory_agent": {
                    "request": request,
                    "result": result_text,
                }
            },
            expected_version=expected_version,
        )

        return result_text

    @tool
    def route_to_policy_agent(
        session_id: str,
        request: str,
    ) -> str:
        """
        Route a policy question to the parallel-RAG Policy Agent.

        Args:
            session_id: The current workflow session identifier.
            request: The customer's policy question.

        Returns:
            Grounded policy information from PolicyAgent.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return "WorkflowState not found. Initialize the session first."

        expected_version = int(
            state.get("version", 0)
        )

        worker_prompt = (
            f"Customer policy question: {request}\n"
            "Search all policy knowledge bases in parallel and provide a "
            "grounded answer."
        )

        worker_start = time.time()
        result_text = str(policy_agent(worker_prompt))

        _record_xray_segment(
            name="PolicyAgent",
            start_time=worker_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        _update_workflow_state(
            session_id=session_id,
            updates={
                "policy_agent": {
                    "request": request,
                    "result": result_text,
                }
            },
            expected_version=expected_version,
        )

        return result_text

    @tool
    def route_to_refund_agent(
        session_id: str,
        customer_id: str,
        request: str,
    ) -> str:
        """
        Route a return or refund request to the Refund Agent.

        Args:
            session_id: The current workflow session identifier.
            customer_id: The customer's unique identifier.
            request: The customer's return or refund request.

        Returns:
            The eligibility decision and any confirmed return action.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return "WorkflowState not found. Initialize the session first."

        expected_version = int(
            state.get("version", 0)
        )

        if not state.get("inventory_agent"):
            return (
                "Inventory context is missing. Route to InventoryAgent before "
                "calling RefundAgent."
            )

        worker_prompt = (
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Return/refund request: {request}\n\n"
            "First call get_inventory_context. Apply the Standard 30-day or "
            "Premium 60-day return window. Initiate the return only if eligible."
        )

        worker_start = time.time()
        result_text = str(refund_agent(worker_prompt))

        _record_xray_segment(
            name="RefundAgent",
            start_time=worker_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        _update_workflow_state(
            session_id=session_id,
            updates={
                "refund_agent": {
                    "request": request,
                    "result": result_text,
                }
            },
            expected_version=expected_version,
        )

        return result_text

    @tool
    def route_to_communication_agent(
        session_id: str,
        customer_id: str,
        original_request: str,
    ) -> str:
        """
        Route to CommunicationAgent for the final customer response.

        Args:
            session_id: The current workflow session identifier.
            customer_id: The customer's unique identifier.
            original_request: The customer's original message.

        Returns:
            The final customer-facing response.
        """
        state = _read_workflow_state(session_id)
        if not state:
            return "WorkflowState not found. Initialize the session first."

        expected_version = int(
            state.get("version", 0)
        )

        worker_prompt = (
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Original customer request: {original_request}\n\n"
            "Call get_full_workflow_context, then compose the final response. "
            "Return only the customer-facing message."
        )

        worker_start = time.time()
        result_text = str(communication_agent(worker_prompt))

        _record_xray_segment(
            name="CommunicationAgent",
            start_time=worker_start,
            end_time=time.time(),
            parent_id=_active_root_id,
        )

        _update_workflow_state(
            session_id=session_id,
            updates={
                "communication_agent": {
                    "original_request": original_request,
                    "result": result_text,
                }
            },
            expected_version=expected_version,
        )

        return result_text

    @tool
    def initialize_session(
        session_id: str,
        customer_id: str,
    ) -> str:
        """
        Create the WorkflowState record at the start of a request.

        Args:
            session_id: A unique identifier for the workflow session.
            customer_id: The customer's unique identifier.

        Returns:
            Confirmation that the workflow session is initialized.
        """
        existing = _read_workflow_state(session_id)
        if existing:
            return (
                f"Session {session_id} is already initialized for customer "
                f"{existing.get('customer_id', customer_id)}."
            )

        _create_workflow_state(
            session_id=session_id,
            customer_id=customer_id,
        )

        return (
            f"Session {session_id} initialized for customer {customer_id}."
        )

    return Agent(
        name="OrchestratorAgent",
        model=model,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent,
        ],
        system_prompt=system_prompt,
    )


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def create_guardrail() -> tuple[str, str]:
    """
    Create a Bedrock Guardrail for enterprise safety enforcement.

    Blocks harmful content, PII exposure, off-topic subjects, and profanity.
    Returns (guardrail_id, guardrail_version).
    """
    bedrock_client = boto3.client('bedrock', region_name=config.AWS_REGION)

    # Check if guardrail already exists to avoid duplicates
    existing = bedrock_client.list_guardrails()
    for g in existing.get('guardrails', []):
        if g['name'] == config.GUARDRAIL_NAME:
            guardrail_id = g['id']
            versions = bedrock_client.list_guardrails(guardrailIdentifier=guardrail_id)
            guardrail_version = 'DRAFT'
            for v in versions.get('guardrails', []):
                if v.get('version', 'DRAFT') != 'DRAFT':
                    guardrail_version = v['version']
            print(f"Guardrail already exists: {guardrail_id} (version: {guardrail_version})")
            return guardrail_id, guardrail_version

    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description=(
            "NovaMart enterprise customer-support safety guardrail."
        ),
        contentPolicyConfig={
            "filtersConfig": [
                {
                    "type": "SEXUAL",
                    "inputStrength": "HIGH",
                    "outputStrength": "HIGH",
                },
                {
                    "type": "VIOLENCE",
                    "inputStrength": "HIGH",
                    "outputStrength": "HIGH",
                },
                {
                    "type": "HATE",
                    "inputStrength": "HIGH",
                    "outputStrength": "HIGH",
                },
                {
                    "type": "INSULTS",
                    "inputStrength": "MEDIUM",
                    "outputStrength": "MEDIUM",
                },
                {
                    "type": "MISCONDUCT",
                    "inputStrength": "MEDIUM",
                    "outputStrength": "MEDIUM",
                },
            ]
        },
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": [
                {
                    "type": "CREDIT_DEBIT_CARD_NUMBER",
                    "action": "BLOCK",
                },
                {
                    "type": "US_SOCIAL_SECURITY_NUMBER",
                    "action": "BLOCK",
                },
                {
                    "type": "EMAIL",
                    "action": "ANONYMIZE",
                },
                {
                    "type": "PHONE",
                    "action": "ANONYMIZE",
                },
            ]
        },
        topicPolicyConfig={
            "topicsConfig": [
                {
                    "name": "competitor_products",
                    "definition": (
                        "Requests to discuss, compare, advertise, recommend, "
                        "or promote competitor products or services."
                    ),
                    "type": "DENY",
                },
                {
                    "name": "pricing_negotiations",
                    "definition": (
                        "Haggling, bargaining, or requests to change an "
                        "advertised price. Calculations using a specified "
                        "price or discount are allowed."
                    ),
                    "type": "DENY",
                },
                {
                    "name": "legal_threats",
                    "definition": (
                        "Requests involving threats of lawsuits, litigation, "
                        "or other legal action against NovaMart."
                    ),
                    "type": "DENY",
                },
            ],
            "tierConfig": {
                "tierName": "STANDARD",
            },
        },
        wordPolicyConfig={
            "managedWordListsConfig": [
                {
                    "type": "PROFANITY",
                }
            ]
        },
        crossRegionConfig={
            "guardrailProfileIdentifier": "us.guardrail.v1:0",
        },
        blockedInputMessaging=(
            "Sorry, I can't help with that request. "
            "I can assist with NovaMart customer-support questions."
        ),
        blockedOutputsMessaging=(
            "Sorry, I can't provide that response. "
            "Please ask another NovaMart support question."
        ),
    )

    guardrail_id = response["guardrailId"]

    version_response = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id,
        description=(
            "Production version for NovaMart customer support."
        ),
    )

    guardrail_version = version_response["version"]

    print(
        f"Created Guardrail: {guardrail_id} "
        f"(version: {guardrail_version})"
    )

    return guardrail_id, guardrail_version

def deploy_to_agentcore_runtime(orchestrator_agent: Agent, guardrail_id: str, guardrail_version: str) -> str:
    """Stage real code and deploy with the official AgentCore CLI helper."""
    if orchestrator_agent is None or not guardrail_id or not guardrail_version or guardrail_version == "DRAFT":
        raise ValueError("Agent and numbered Guardrail version are required")
    import agentcore_cli
    env_vars = {
        "AWS_REGION": config.AWS_REGION, "PROJECT_NAME": config.PROJECT_NAME,
        "RETURNS_KB_ID": config.RETURNS_KB_ID, "SHIPPING_KB_ID": config.SHIPPING_KB_ID,
        "WARRANTY_KB_ID": config.WARRANTY_KB_ID, "AGENT_LOG_GROUP": config.AGENT_LOG_GROUP,
        "GUARDRAIL_ID": guardrail_id, "GUARDRAIL_VERSION": str(guardrail_version),
    }
    agentcore_cli.stage_runtime_code()
    agentcore_cli.configure_runtime(env_vars=env_vars, network_mode="PUBLIC", protocol="HTTP",
                                    execution_role_arn=config.AGENTCORE_ROLE_ARN)
    agentcore_cli.deploy()
    arn = agentcore_cli.deployed_runtime_arn()
    if not arn:
        raise RuntimeError("AgentCore CLI returned no deployed runtime ARN")
    return arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Enable AgentCore Memory for session-scoped conversational context.
    Uses SESSION_SUMMARY memory type with 7-day storage.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAMESPACE.replace('-', '_')
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    response = agentcore_control.create_memory(
        name=memory_name,
        description=(
            "NovaMart customer-support session summary memory."
        ),
        eventExpiryDuration=7,
        memoryStrategies=[
            {
                "summaryMemoryStrategy": {
                    "name": "SessionSummary",
                    "description": (
                        "Summarizes NovaMart customer-support sessions."
                    ),
                }
            }
        ],
        clientToken=str(uuid.uuid4()),
    )

    memory_arn = response.get(
        "memory",
        {},
    ).get(
        "arn",
        response.get("memoryArn", response.get("arn", "")),
    )

    if not memory_arn:
        memory_id = response.get(
            "memory",
            {},
        ).get(
            "id",
            response.get("id", ""),
        )

        if memory_id:
            memory_arn = (
                f"arn:aws:bedrock-agentcore:"
                f"{config.AWS_REGION}:"
                f"{config.ACCOUNT_ID}:memory/{memory_id}"
            )

    if not memory_arn:
        raise RuntimeError(
            "AgentCore Memory creation did not return an ARN."
        )

    print(
        f"Created AgentCore Memory: {memory_arn}"
    )

    return memory_arn


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    """Apply real observability settings; never substitute simulated success."""
    from agent_observability import apply_observability_config
    settings = {"cloudWatchConfig": {"logGroupName": config.AGENT_LOG_GROUP,
                "logLevel": "INFO", "enabled": True},
                "xRayConfig": {"enabled": True, "samplingRate": 1.0}}
    apply_observability_config(runtime_arn, settings)


# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT  (pre-written - do not modify)
#
#  Production equivalent of in-process @tool functions.
#  Registers Lambda-backed tools on a managed MCP endpoint so tools
#  can be independently deployed, versioned, and discovered at runtime.
#
#  Pattern (from Lesson 11):
#    Local dev  → LambdaGateway + gateway.register_target(...)
#    Production → deploy_agentcore_gateway() using real AWS API
#
#  Requires Lambda tool functions to be deployed separately.
#  Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env
#  to the deployed Lambda function names.
# ═══════════════════════════════════════════════════════

# Lambda function names for gateway tool backends (set in .env after deploying)
_ORDERS_FUNCTION    = os.environ.get('ORDERS_FUNCTION',    f"{config.PROJECT_NAME}-orders-api")
_POLICY_FUNCTION    = os.environ.get('POLICY_FUNCTION',    f"{config.PROJECT_NAME}-policy-api")
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', f"{config.PROJECT_NAME}-customers-api")


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Production equivalent of the in-process @tool functions defined inside
    build_*_agent(). Each tool becomes a Lambda function registered as a
    gateway target; agents discover tools at runtime via the MCP endpoint —
    no code changes needed when adding or updating tools.

    Uses the same three-step pattern as Lesson 11:
      1. create_gateway  (MCP protocol, SEMANTIC search)
      2. create_gateway_target  (one per Lambda-backed tool)
      3. Agents connect via the returned gateway_url

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        dict with gateway_id, gateway_url, and status.
    """
    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    print(f"\n  Registering {len(targets)} Gateway targets...")
    for t in targets:
        try:
            lambda_arn = _gw_get_function_arn(t['function'])
            _gw_create_target(agentcore_ctrl, gateway_id, t, lambda_arn)
        except Exception as e:
            print(f"    [Skipped] {t['name']}: {e}")

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url, 'status': 'CREATING'}


# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION (pre-written - do not modify)
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> str:
    """
    Invoke the deployed agent via AgentCore Runtime.
    Pre-written - do not modify.
    """
    enriched_message = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {user_message}"

    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        sessionId=session_id,
        inputText=enriched_message,
    )

    full_response = ""
    for event in response.get('completion', []):
        if 'chunk' in event:
            chunk = event['chunk']
            if 'bytes' in chunk:
                full_response += chunk['bytes'].decode('utf-8')

    return full_response


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT (pre-written - do not modify)
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    print("Step 1/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        print(f"  Gateway URL : {gw['gateway_url']}")
        print(f"  Agents connect via MCP at this endpoint — no code changes needed")
    except Exception as e:
        print(f"  [Note] Gateway deployment skipped: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    return runtime_arn, guardrail_id


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'deploy':
        deploy_all()

    elif len(sys.argv) > 1 and sys.argv[1] == 'test':
        print("Running local agent test...")
        inventory_agent     = build_inventory_agent()
        refund_agent        = build_refund_agent()
        policy_agent        = build_policy_agent()
        communication_agent = build_communication_agent()
        orchestrator = build_orchestrator_agent(
            inventory_agent, refund_agent, policy_agent, communication_agent
        )

        test_cases = [
            ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
            ("CUST-002", "What is the return policy for premium customers?"),
            ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
        ]
        for customer_id, query in test_cases:
            session_id = str(uuid.uuid4())[:8]
            print(f"\n{'─'*60}")
            print(f"Session: {session_id} | Customer: {customer_id}")
            print(f"Query: {query}")
            prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
            trace_id, root_id, root_start = _start_xray_trace()

            try:
                response = orchestrator(prompt)
            finally:
                generated_trace_id = _finish_xray_trace(
                    root_start,
                )

            print(f"Response: {response}")
            print(f"X-Ray Trace ID: {generated_trace_id}")

    elif len(sys.argv) > 1 and sys.argv[1] == 'chat':
        # ── Interactive terminal chat - educational mode ───────────────────
        W = _C.W

        # ── Welcome banner ────────────────────────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
        print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

        # ── Test customers ────────────────────────────────────────────────
        print()
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print(f"  {_C.BOLD}Test Customers{_C.RESET}")
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
        print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
        for cid, name, tier, order, product in [
            ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Sony headphones"),
            ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "mechanical keyboard"),
            ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "laptop"),
            ("CUST-004", "David Lee",     "Standard", "ORD-30001", "phone case"),
        ]:
            tier_col = _C.INV if tier == 'Premium' else _C.GRY
            print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
                  f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print()

        customer_id = (
            input(f"  Enter Customer ID (default: CUST-001): ").strip()
            or "CUST-001"
        )
        session_id  = str(uuid.uuid4())[:8]
        print()
        print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
        print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
        print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
        print()

        # ── Build agents (one line per agent so students see initialisation order)
        print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
        inventory_agent     = build_inventory_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  InventoryAgent{_C.RESET}",    flush=True)
        refund_agent        = build_refund_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  RefundAgent{_C.RESET}",       flush=True)
        policy_agent        = build_policy_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  PolicyAgent{_C.RESET}",       flush=True)
        communication_agent = build_communication_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  CommunicationAgent{_C.RESET}", flush=True)
        orchestrator = build_orchestrator_agent(
            inventory_agent, refund_agent, policy_agent, communication_agent
        )
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  Orchestrator{_C.RESET}",      flush=True)
        print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
        print()

        # ── Conversation loop ─────────────────────────────────────────────
        while True:
            try:
                user_input = input(
                    f"  {_C.BOLD}You >{_C.RESET} "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
                break

            if not user_input:
                continue
            if user_input.lower() in ('quit', 'exit', 'q'):
                print(f"  {_C.GRY}Session ended.{_C.RESET}")
                break

            prompt  = (f"[Session ID: {session_id}] "
                       f"[Customer ID: {customer_id}] {user_input}")
            t0_turn = time.time()

            # ── Install proxy, run orchestrator, restore stdout ────────────
            trace.new_turn()
            sys.stdout = _trace_writer
            try:
                response = orchestrator(prompt)
            finally:
                sys.stdout = _real_stdout   # always restore, even on exception

            elapsed = time.time() - t0_turn

            # ── Resolve the final customer-facing text ────────────────────
            final_state = _read_workflow_state(session_id) or {}
            comm_result = final_state.get('communication_agent', '')
            text = _strip_xml_tags(comm_result or str(response))

            # ── DynamoDB workflow state summary ───────────────────────────
            trace.summary(session_id, elapsed)

            # ── Final customer-facing response ────────────────────────────
            print()
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            for line in text.splitlines():
                print(f"  {line}")
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            print()

    else:
        print("Usage:")
        print("  python agent_orchestrator.py deploy  # Deploy to AgentCore")
        print("  python agent_orchestrator.py test    # Run automated test cases")
        print("  python agent_orchestrator.py chat    # Interactive terminal chat")
