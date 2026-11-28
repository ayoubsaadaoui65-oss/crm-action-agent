# Knowledge-Backed Inbox & CRM Action Agent

An agentic operations workflow that triages incoming client emails against company SOPs and live CRM records, drafts policy-compliant replies, stages database updates, and pauses at a mandatory human approval checkpoint before executing external actions.

## Architecture & Workflow

1. **SOP Knowledge & Live CRM Lookup:**
   - Queries ChromaDB company policy documents alongside a relational SQLite CRM database (`crm_demo.db`) to verify client account tiers, open invoices, and support rules before drafting responses.
2. **Checkpointed LangGraph Execution:**
   - Uses LangGraph state persistence (`MemorySaver`) with `interrupt_before=["execute_actions"]` so the agent physically halts after preparing its proposed email reply and CRM mutations.
3. **Human-in-the-Loop Approval Gate:**
   - Allows an operator to inspect the retrieved SOP citations, edit the drafted email reply, and explicitly approve or reject staged CRM updates before any record changes or outbound messages occur.
4. **FastAPI REST Endpoints (`api.py`):**
   - `GET /api/crm/accounts` — Lists current client records and account tiers in the CRM database.
   - `POST /api/triage` — Runs knowledge retrieval, drafts a reply, stages CRM actions, and pauses at the approval checkpoint.
   - `POST /api/approve` — Resumes the paused graph thread to commit approved CRM changes and finalize the response.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api:app --reload