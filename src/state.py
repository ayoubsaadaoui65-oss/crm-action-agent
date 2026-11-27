from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


# =====================================================================
# PART 1: PYDANTIC MODELS (Strict Output Contracts for Gemini)
# =====================================================================

class ProposedAction(BaseModel):
    """Represents ONE concrete action the agent wants to take after approval."""
    action_type: Literal[
        "send_email",
        "update_crm_tier",
        "create_followup_task",
        "issue_credit_memo",
    ] = Field(description="The exact system tool to execute once approved.")

    target: str = Field(
        description="Who or what is affected (e.g., customer email or CRM account ID like 'ACC-104')."
    )
    summary: str = Field(
        description="Plain-English explanation shown to the manager on the approval card."
    )
    payload: Dict[str, Any] = Field(
        description="Exact structured parameters needed by the database or email tool."
    )


class AgentDecisionPlan(BaseModel):
    """The complete structured plan Gemini must return after reading CRM + SOPs."""
    intent_category: Literal[
        "billing_dispute",
        "enterprise_upgrade",
        "sla_escalation",
        "general_inquiry",
    ] = Field(description="Primary business category of the incoming email.")

    urgency: Literal["low", "medium", "high"] = Field(
        description="Operational urgency level based on SLA rules and client tier."
    )

    policy_citation: str = Field(
        description="Exact policy ID and section title quoted from the retrieved company SOPs."
    )

    reasoning: str = Field(
        description="Step-by-step justification connecting the client's CRM record to the company policy."
    )

    draft_email_subject: str = Field(description="Subject line for the proposed reply email.")
    draft_email_body: str = Field(description="Full email response ready for manager review.")

    proposed_actions: List[ProposedAction] = Field(
        description="Ordered list of actions to execute ONLY after a human approves."
    )


# =====================================================================
# PART 2: LANGGRAPH STATE (The Shared Clipboard Passed Across Nodes)
# =====================================================================

class AgentState(TypedDict):
    """The shared memory dictionary passed from station to station in LangGraph."""
    # 1. Inputs (Provided when a new email arrives)
    thread_id: str
    sender_email: str
    email_subject: str
    email_body: str

    # 2. Gathered Facts (Filled in by Node 1: Researcher)
    crm_record: Optional[Dict[str, Any]]
    retrieved_policies: List[Dict[str, str]]

    # 3. Staged Proposal (Filled in by Node 2: Planner)
    decision_plan: Optional[Dict[str, Any]]

    # 4. Human Safety Gate (Updated by the Manager before Node 4 runs)
    approval_status: Literal["pending", "approved", "rejected"]
    manager_notes: str

    # 5. Execution Receipt (Filled in by Node 4: Operator)
    execution_logs: List[str]