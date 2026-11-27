import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions

# Stores the SQLite database file in the project root folder
DB_PATH = Path(__file__).resolve().parent.parent / "crm_demo.db"

# =====================================================================
# 1. COMPANY RULEBOOK (Unstructured SOPs for Semantic Search)
# =====================================================================
COMPANY_SOPS = [
    {
        "policy_id": "SOP-FIN-01",
        "section": "Billing & Invoice Adjustments",
        "text": (
            "Clients on Enterprise or Growth plans experiencing a verified service outage "
            "exceeding 4 hours are eligible for an automatic 15% invoice credit on their next "
            "billing cycle. Credits above $500 require manager approval before issuance."
        ),
    },
    {
        "policy_id": "SOP-SLS-02",
        "section": "Enterprise Seat Upgrades & Volume Discounts",
        "text": (
            "Accounts expanding above 50 active seats qualify for an automatic 12% annual "
            "volume discount and upgrade from Growth to Enterprise tier, including a dedicated "
            "Slack support channel and 2-hour SLA."
        ),
    },
    {
        "policy_id": "SOP-SUP-03",
        "section": "Critical SLA Escalation Protocol",
        "text": (
            "Any production API outage reported by an Enterprise tier client must be acknowledged "
            "within 30 minutes, escalated to the Tier-2 On-Call Engineering queue, and flagged "
            "as High Urgency in the CRM."
        ),
    },
    {
        "policy_id": "SOP-REF-04",
        "section": "Annual Subscription Cancellation & Refunds",
        "text": (
            "Annual contracts may be canceled within 14 days of renewal for a full refund. "
            "After 14 days, accounts remain active until the end of the billing period with no "
            "pro-rated cash refunds unless approved by VP of Operations."
        ),
    },
]


# =====================================================================
# 2. CUSTOMER DATABASE (Structured SQLite CRM + Audit Log)
# =====================================================================
def init_crm_database() -> None:
    """Creates and seeds the local SQLite CRM database with sample client accounts."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS accounts (
            account_id TEXT PRIMARY KEY,
            company_name TEXT NOT NULL,
            contact_name TEXT NOT NULL,
            contact_email TEXT UNIQUE NOT NULL,
            plan_tier TEXT NOT NULL,
            seat_count INTEGER NOT NULL,
            mrr_usd REAL NOT NULL,
            open_invoice_usd REAL NOT NULL,
            account_status TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS action_audit_log (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            action_type TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    seed_accounts = [
        (
            "ACC-104",
            "Northstar Logistics",
            "Sarah Jenkins",
            "sarah@northstarlogistics.io",
            "Growth",
            42,
            2400.00,
            2400.00,
            "Active",
        ),
        (
            "ACC-209",
            "Vanguard Health Systems",
            "Dr. Marcus Vance",
            "mvance@vanguardhealth.org",
            "Enterprise",
            180,
            9500.00,
            0.00,
            "Active",
        ),
        (
            "ACC-315",
            "Kiteworks Studio",
            "Elena Rostova",
            "elena@kiteworks.design",
            "Starter",
            8,
            320.00,
            320.00,
            "Past Due",
        ),
    ]

    cur.executemany(
        """
        INSERT OR IGNORE INTO accounts
        (account_id, company_name, contact_name, contact_email, plan_tier, seat_count, mrr_usd, open_invoice_usd, account_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        seed_accounts,
    )
    conn.commit()
    conn.close()


def lookup_crm_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Looks up a customer account in SQLite by email and returns a dictionary."""
    init_crm_database()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Lets us convert rows directly into dicts
    cur = conn.cursor()
    cur.execute("SELECT * FROM accounts WHERE LOWER(contact_email) = LOWER(?)", (email.strip(),))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def execute_crm_mutation(thread_id: str, action_type: str, target: str, payload: Dict[str, Any]) -> str:
    """Executes an approved database change and logs an immutable receipt."""
    init_crm_database()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    if action_type == "update_crm_tier":
        new_tier = payload.get("new_tier", "Enterprise")
        new_seats = int(payload.get("new_seats", 50))
        cur.execute(
            "UPDATE accounts SET plan_tier = ?, seat_count = ? WHERE account_id = ?",
            (new_tier, new_seats, target),
        )
        summary = f"CRM Updated: Account {target} upgraded to {new_tier} ({new_seats} seats)."

    elif action_type == "issue_credit_memo":
        credit_amount = float(payload.get("credit_amount", 0.0))
        cur.execute(
            "UPDATE accounts SET open_invoice_usd = MAX(0, open_invoice_usd - ?) WHERE account_id = ?",
            (credit_amount, target),
        )
        summary = f"Billing Updated: Applied ${credit_amount:.2f} credit memo to Account {target}."

    elif action_type == "create_followup_task":
        owner = payload.get("owner", "Account Executive")
        task_title = payload.get("task_title", "Follow up with client")
        summary = f"Task Created: Assigned '{task_title}' to {owner}."

    elif action_type == "send_email":
        subject = payload.get("subject", "")
        summary = f"Email Dispatched: Sent '{subject}' to {target}."

    else:
        summary = f"Logged action '{action_type}' for {target}."

    cur.execute(
        "INSERT INTO action_audit_log (thread_id, action_type, details) VALUES (?, ?, ?)",
        (thread_id, action_type, summary),
    )
    conn.commit()
    conn.close()
    return summary


# =====================================================================
# 3. VECTOR SEARCH ENGINE (ChromaDB Policy Store)
# =====================================================================
class PolicyKnowledgeBase:
    """In-memory ChromaDB vector store indexing company SOPs for semantic search."""

    def __init__(self) -> None:
        self.client = chromadb.Client()
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="BAAI/bge-small-en-v1.5"
        )
        self.collection = self.client.get_or_create_collection(
            name="company_sops",
            embedding_function=self.embed_fn,
        )
        if self.collection.count() == 0:
            self.collection.add(
                ids=[sop["policy_id"] for sop in COMPANY_SOPS],
                documents=[sop["text"] for sop in COMPANY_SOPS],
                metadatas=[
                    {"policy_id": sop["policy_id"], "section": sop["section"]}
                    for sop in COMPANY_SOPS
                ],
            )

    def search_policies(self, query: str, top_k: int = 2) -> List[Dict[str, str]]:
        """Finds the top_k most relevant SOP rules for an incoming email."""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        matched = []
        for idx in range(len(results["ids"][0])):
            meta = results["metadatas"][0][idx]
            matched.append(
                {
                    "policy_id": meta["policy_id"],
                    "section": meta["section"],
                    "text": results["documents"][0][idx],
                }
            )
        return matched