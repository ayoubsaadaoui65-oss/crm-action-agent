from dotenv import load_dotenv; load_dotenv()
import os
from typing import Any, Dict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.knowledge_store import (
    PolicyKnowledgeBase,
    execute_crm_mutation,
    lookup_crm_by_email,
)
from src.state import AgentDecisionPlan, AgentState

# Initialize our ChromaDB Policy Store ONCE when the module loads
policy_kb = PolicyKnowledgeBase()


# =====================================================================
# NODE 1: THE RESEARCHER (Gather CRM + Policy Facts)
# =====================================================================
def node_gather_facts(state: AgentState) -> Dict[str, Any]:
    """Looks up the sender in SQLite CRM and retrieves relevant SOPs from ChromaDB."""
    crm_data = lookup_crm_by_email(state["sender_email"])
    search_query = f"{state['email_subject']} — {state['email_body']}"
    matched_policies = policy_kb.search_policies(query=search_query, top_k=2)

    return {
        "crm_record": crm_data,
        "retrieved_policies": matched_policies,
    }


# =====================================================================
# NODE 2: THE PLANNER (Gemini Reasoner with Pydantic Guardrails)
# =====================================================================
def build_plan_node(api_key: Optional[str] = None):
    """Factory that returns the planner node configured with the active Gemini API key."""

    def node_plan_actions(state: AgentState) -> Dict[str, Any]:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("Missing GEMINI_API_KEY for the Action Planner node.")

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            google_api_key=resolved_key,
            temperature=0.1,  # Low temperature keeps policy reasoning deterministic
        )

        # Force Gemini to reply strictly matching our Pydantic schema
        structured_llm = llm.with_structured_output(AgentDecisionPlan)

        crm_context = (
            state["crm_record"]
            if state["crm_record"]
            else "No matching account found in CRM (unregistered sender)."
        )

        policies_text = "\n\n".join(
            f"[{p['policy_id']} - {p['section']}]: {p['text']}"
            for p in state["retrieved_policies"]
        )

        prompt = f"""
You are a senior Customer Operations & Revenue AI Agent.
Analyze the incoming client email using ONLY the verified CRM Record and Company SOPs below.

=== INCOMING EMAIL ===
From: {state['sender_email']}
Subject: {state['email_subject']}
Body:
{state['email_body']}

=== VERIFIED CRM RECORD ===
{crm_context}

=== RETRIEVED COMPANY SOPs ===
{policies_text}

=== INSTRUCTIONS ===
1. Check if the customer's request qualifies under the retrieved SOPs and their current CRM plan/seat count.
2. Quote the exact Policy ID and Section Title in `policy_citation`.
3. Draft a clear, polite, accurate email reply in `draft_email_body`.
4. Stage every required side effect in `proposed_actions` (e.g., `update_crm_tier`, `issue_credit_memo`, `create_followup_task`, and always include `send_email` as the final action).
5. Use the exact `account_id` from the CRM record as `target` for CRM/billing updates, and `sender_email` as `target` for `send_email`.
"""

        decision: AgentDecisionPlan = structured_llm.invoke(prompt)

        return {
            "decision_plan": decision.model_dump(),
            "approval_status": "pending",
        }

    return node_plan_actions


# =====================================================================
# NODE 3: THE OPERATOR (Executes Approved Actions Only)
# =====================================================================
def node_execute_actions(state: AgentState) -> Dict[str, Any]:
    """Runs after human review. Commits approved actions or aborts safely if rejected."""
    if state.get("approval_status") != "approved":
        note = state.get("manager_notes") or "Rejected by human reviewer."
        return {
            "execution_logs": [f"EXECUTION HALTED: No actions were taken. Reason: {note}"]
        }

    plan = state.get("decision_plan") or {}
    actions = plan.get("proposed_actions", [])
    logs = []

    for action in actions:
        result_msg = execute_crm_mutation(
            thread_id=state["thread_id"],
            action_type=action["action_type"],
            target=action["target"],
            payload=action["payload"],
        )
        logs.append(result_msg)

    if state.get("manager_notes"):
        logs.append(f"Manager Sign-Off Note: {state['manager_notes']}")

    return {"execution_logs": logs}


# =====================================================================
# GRAPH COMPILER (Wires Nodes, Edges, Checkpointer & Pause Gate)
# =====================================================================
def compile_action_agent(checkpointer: MemorySaver, api_key: Optional[str] = None):
    """Builds and compiles the LangGraph workflow with a Human-in-the-Loop pause gate."""
    workflow = StateGraph(AgentState)

    # 1. Register the 3 worker nodes
    workflow.add_node("gather_facts", node_gather_facts)
    workflow.add_node("plan_actions", build_plan_node(api_key=api_key))
    workflow.add_node("execute_actions", node_execute_actions)

    # 2. Draw the directed edges (flowchart arrows)
    workflow.add_edge(START, "gather_facts")
    workflow.add_edge("gather_facts", "plan_actions")
    workflow.add_edge("plan_actions", "execute_actions")
    workflow.add_edge("execute_actions", END)

    # 3. Compile with Checkpointer + Mandatory Pause before execution
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["execute_actions"],
    )