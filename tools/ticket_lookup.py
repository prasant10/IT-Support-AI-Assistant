from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from database.db import get_employee, find_tickets

def closure_label(ticket: dict) -> str:
    """Closure state derived from the ticket status. closure_requested_at is kept as history after an
    IT Admin closes the ticket, so it must not be used on its own to say a request is still pending."""
    status = ticket.get("status")
    if status == "Closed":
        return "Closed by IT Admin (no further action needed)"
    if status == "Closure Requested":
        return "Pending IT Admin approval"
    return "Not requested"


@tool
def ticket_lookup(employee_id: Annotated[str, InjectedState("user_id")], keyword: str = "") -> str:
    """Look up tickets belonging only to the signed-in employee. The employee ID is injected by the application, not chosen by the model."""
    employee_id = (employee_id or "").strip().upper()
    employee = get_employee(employee_id)
    if not employee:
        return "No employee profile found for the current session. Please sign in again."
    tickets = find_tickets(employee_id, keyword)
    if not tickets:
        return f"No matching tickets found for your employee ID ({employee_id})."
    return "\n".join([f"Employee: {employee['full_name']} ({employee_id})"] + [
        f"{t['ticket_id']} | {t['category']} | Status: {t['status']} | Priority: {t['priority']} | Created: {t['created_at']} | Description: {t['description']} | Last admin update: {t.get('updated_at') or 'None'} | Resolution/update notes: {t.get('resolution_notes') or 'None'} | Closure request: {closure_label(t)}" for t in tickets[:10]
    ])
