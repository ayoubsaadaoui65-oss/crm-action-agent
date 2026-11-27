from dotenv import load_dotenv; load_dotenv()
import uuid
from typing import Any, Dict, List, Literal, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from src.graph import compile_action_agent
from src.knowledge_store import init_crm_database, lookup_crm_by_email

app = FastAPI(title="Inbox & CRM Action Agent API")

# Allow your portfolio HTML page to communicate with this local server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared checkpointer storing paused LangGraph threads between /triage and /approve
shared_memory = MemorySaver()
init_crm_database()


# =====================================================================
# REQUEST / RESPONSE SCHEMAS FOR FASTAPI
# =====================================================================
class TriageRequest(BaseModel):
    sender_email: str
    email_subject: str
    email_body: str
    api_key: str


class ApprovalRequest(BaseModel):
    thread_id: str
    decision: Literal["approved", "rejected"]
    manager_notes: str = ""
    edited_email_body: Optional[str] = None


# =====================================================================
# ENDPOINT 1: RUN NODES 1 & 2, THEN PAUSE AT HUMAN APPROVAL GATE
# =====================================================================
@app.post("/api/triage")
def triage_incoming_email(req: TriageRequest) -> Dict[str, Any]:
    """Gathers CRM + SOP context, drafts an action plan, and pauses before execution."""
    thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    try:
        agent = compile_action_agent(checkpointer=shared_memory, api_key=req.api_key)
        paused_state = agent.invoke(
            {
                "thread_id": thread_id,
                "sender_email": req.sender_email,
                "email_subject": req.email_subject,
                "email_body": req.email_body,
                "crm_record": None,
                "retrieved_policies": [],
                "decision_plan": None,
                "approval_status": "pending",
                "manager_notes": "",
                "execution_logs": [],
            },
            config=config,
        )

        return {
            "status": "awaiting_approval",
            "thread_id": thread_id,
            "crm_record": paused_state.get("crm_record"),
            "retrieved_policies": paused_state.get("retrieved_policies", []),
            "decision_plan": paused_state.get("decision_plan"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# =====================================================================
# ENDPOINT 2: RESUME PAUSED THREAD AFTER MANAGER APPROVES OR REJECTS
# =====================================================================
@app.post("/api/approve")
def resolve_approval_gate(req: ApprovalRequest) -> Dict[str, Any]:
    """Updates the paused LangGraph state with manager sign-off and resumes Node 3."""
    config = {"configurable": {"thread_id": req.thread_id}}

    try:
        # API key isn't needed for Node 3 (pure deterministic execution), pass placeholder
        agent = compile_action_agent(checkpointer=shared_memory, api_key="not-used-in-node-3")
        snapshot = agent.get_state(config)

        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail="Paused thread not found or expired.")

        state_updates: Dict[str, Any] = {
            "approval_status": req.decision,
            "manager_notes": req.manager_notes,
        }

        # If the manager edited the draft email in the UI, save their edits before executing
        if req.edited_email_body is not None and snapshot.values.get("decision_plan"):
            updated_plan = dict(snapshot.values["decision_plan"])
            updated_plan["draft_email_body"] = req.edited_email_body
            state_updates["decision_plan"] = updated_plan

        agent.update_state(config, state_updates)
        final_state = agent.invoke(None, config=config)

        # Fetch updated CRM row so UI can show Before vs. After changes
        sender = final_state.get("sender_email", "")
        updated_crm = lookup_crm_by_email(sender)

        return {
            "status": req.decision,
            "thread_id": req.thread_id,
            "execution_logs": final_state.get("execution_logs", []),
            "updated_crm": updated_crm,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))