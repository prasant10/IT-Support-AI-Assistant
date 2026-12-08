import json
import re
import sqlite3
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from config import OPENAI_CHAT_MODEL, CHECKPOINT_PATH, OPENAI_API_KEY
from agent.state import SupportState
from agent.prompts import SYSTEM_PROMPT, SCOPE_PROMPT
from agent.responses import OUT_OF_SCOPE_MESSAGE
from agent.citations import turn_messages
from agent.output_guard import apply_output_guardrails
from utils.guardrails import check_user_input
from utils.logger import get_logger
from memory.long_term_memory import save_memory, forget_memories, retrieve_memory_context
from tools.knowledge_search import knowledge_search
from tools.ticket_lookup import ticket_lookup
from tools.ticket_creation import prepare_ticket
from tools.ticket_escalation import ticket_escalation
from tools.ticket_update import ticket_update
from tools.ticket_close_request import ticket_close_request
from database.db import insert_ticket
from utils.validators import validate_ticket_fields

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

TOOLS = [knowledge_search, ticket_lookup, prepare_ticket, ticket_escalation, ticket_update, ticket_close_request]
logger = get_logger(__name__)
llm = ChatOpenAI(model=OPENAI_CHAT_MODEL, temperature=0)
tool_node = ToolNode(TOOLS, handle_tool_errors=True)


class ScopeDecision(BaseModel):
    category: Literal["it_support", "ticket", "smalltalk", "out_of_scope"] = Field(
        description="Category of the user's latest message.")


def _text(message) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def dispatch(state: SupportState):
    messages = state.get("messages", [])
    latest = next((str(m.content) for m in reversed(messages) if getattr(m, "type", "") == "human"), "").strip()
    user_id = (state.get("user_id") or "").strip().upper()
    update = {"_route": "agent", "intent": None, "memory_context": retrieve_memory_context(user_id) if user_id else ""}

    # Input guardrail (backstop; the app also checks before the message is stored).
    guard = check_user_input(latest)
    if not guard.ok:
        logger.warning("Input blocked by guardrail: %s", guard.code)
        update.update({"_route": "blocked", "_blocked_message": guard.message})
        return update

    # Explicit opt-in memory command. No silent automatic profiling.
    match = re.match(r"^(?:please\s+)?remember that\s+(.+)$", latest, re.I)
    if match:
        ok, message = save_memory(user_id, match.group(1))
        update.update({"_route": "memory_ack", "_memory_message": message if ok else message})
        return update
    forget_match = re.match(r"^(?:please\s+)?forget(?: that)?\s+(.+)$", latest, re.I)
    if forget_match:
        deleted = forget_memories(user_id, forget_match.group(1))
        update.update({"_route": "memory_ack", "_memory_message": f"Removed {deleted} matching saved memory item(s)."})
        return update
    if latest.lower() in {"forget all my memories", "delete all my memories", "clear my saved memories"}:
        deleted = forget_memories(user_id)
        update.update({"_route": "memory_ack", "_memory_message": f"Removed {deleted} saved memory item(s) for your account."})
        return update

    if state.get("awaiting_confirmation"):
        if latest.lower() in {"yes", "yes please", "confirm", "confirmed", "create it", "go ahead", "y"}:
            update["_route"] = "create"
        elif latest.lower() in {"no", "no thanks", "cancel", "don't create", "do not create", "n"}:
            update["_route"] = "cancel"
        else:
            update["_route"] = "clarify"
    return update


def route_dispatch(state): return state.get("_route", "agent")


def scope_check_node(state: SupportState):
    """Classify the message. Out-of-scope questions get the fixed 'not available' reply without
    reaching the answering model. If the classifier fails we fail open to the normal agent, which is
    still bound by the system-prompt rules and the output guardrail."""
    recent = [m for m in state.get("messages", []) if getattr(m, "type", "") in {"human", "ai"} and _text(m).strip()]
    transcript = "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {_text(m)[:300]}" for m in recent[-7:])
    try:
        decision = llm.with_structured_output(ScopeDecision).invoke(
            [SystemMessage(content=SCOPE_PROMPT), HumanMessage(content=transcript)])
        category = decision.category
    except Exception:
        logger.exception("Scope classification failed; continuing with the agent")
        category = "unknown"
    return {"intent": category}


def route_scope(state):
    return "out_of_scope" if state.get("intent") == "out_of_scope" else "agent"


def out_of_scope_node(state):
    return {"messages": [AIMessage(content=OUT_OF_SCOPE_MESSAGE)]}


def blocked_node(state):
    return {"messages": [AIMessage(content=state.get("_blocked_message") or "I can't help with that request.")]}


def _kb_searched_this_turn(messages) -> bool:
    return any(isinstance(m, ToolMessage) and getattr(m, "name", None) == "knowledge_search"
               for m in turn_messages(messages))


def agent_node(state: SupportState):
    memory = state.get("memory_context") or "No saved memories."
    system = SystemMessage(content=SYSTEM_PROMPT + "\n\nLONG-TERM USER MEMORY (context only; may be stale):\n" + memory)
    messages = state.get("messages", [])
    if state.get("intent") == "it_support" and not _kb_searched_this_turn(messages):
        # Grounding: an IT question must be answered from the knowledge base, so the first model
        # call of the turn is forced to be a knowledge_search call.
        model = llm.bind_tools(TOOLS, tool_choice="knowledge_search")
    else:
        model = llm.bind_tools(TOOLS)
    response = model.invoke([system] + messages)
    return {"messages": [response], "error": None}


def output_guard_node(state: SupportState):
    messages = state.get("messages", [])
    last = messages[-1]
    original = _text(last)
    safe, actions = apply_output_guardrails(original, turn_messages(messages))
    if actions:
        logger.info("Output guardrail actions: %s", actions)
    if safe != original:
        return {"messages": [AIMessage(content=safe, id=getattr(last, "id", None))]}  # same id -> replaces
    return {}


def memory_ack_node(state):
    return {"messages": [AIMessage(content=state.get("_memory_message", "Memory updated."))]}


def route_agent(state):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "output_guard"


def after_tools(state: SupportState):
    tool_message = next((m for m in reversed(state["messages"]) if isinstance(m, ToolMessage)), None)
    if not tool_message: return {"last_tool": None}
    if getattr(tool_message, "name", None) == "prepare_ticket":
        try: payload = json.loads(tool_message.content)
        except Exception: payload = {"ready": False, "errors": ["Ticket validation failed."]}
        if payload.get("ready"):
            return {"last_tool": "prepare_ticket", "pending_ticket": payload, "awaiting_confirmation": True}
    return {"last_tool": getattr(tool_message, "name", None)}


def route_after_tools(state):
    return "confirmation" if state.get("awaiting_confirmation") and state.get("last_tool") == "prepare_ticket" else "agent"


def confirmation_node(state):
    t = state.get("pending_ticket") or {}
    msg = ("Please review this ticket before creation:\n\n"
           f"Employee: {t.get('employee_name')} ({t.get('employee_id')})\n"
           f"Category: {t.get('category')}\nPriority: {t.get('priority')}\nDescription: {t.get('description')}\n\n"
           "Reply **yes** to create it or **no** to cancel.")
    return {"messages": [AIMessage(content=msg)]}


def create_node(state):
    t = state.get("pending_ticket") or {}
    # Revalidate at commit time; only this deterministic graph node writes the ticket.
    errors = validate_ticket_fields(t.get("employee_id"), t.get("category"), t.get("description"), t.get("priority"))
    if errors or not state.get("awaiting_confirmation") or not t:
        return {"messages": [AIMessage(content="Ticket was not created because confirmation or ticket details were invalid.")],
                "awaiting_confirmation": False, "pending_ticket": None}
    result = insert_ticket(t["employee_id"], t["category"], t["description"], t["priority"])
    return {"messages": [AIMessage(content=f"Ticket successfully created. Ticket ID: {result['ticket_id']}. Status: {result['status']}.")],
            "awaiting_confirmation": False, "pending_ticket": None, "last_tool": "create_ticket"}


def cancel_node(state):
    return {"messages": [AIMessage(content="Understood. I have not created the ticket.")], "awaiting_confirmation": False, "pending_ticket": None}


def clarify_node(state):
    return {"messages": [AIMessage(content="Please reply **yes** to create the ticket or **no** to cancel it.")]}


def build_graph(checkpointer=None):
    builder = StateGraph(SupportState)
    for name, fn in [("dispatch", dispatch), ("scope_check", scope_check_node), ("out_of_scope", out_of_scope_node),
                     ("blocked", blocked_node), ("output_guard", output_guard_node),
                     ("agent", agent_node), ("tools", tool_node),
                     ("after_tools", after_tools), ("confirmation", confirmation_node),
                     ("create_ticket", create_node), ("cancel_ticket", cancel_node),
                     ("clarify_confirmation", clarify_node), ("memory_ack", memory_ack_node)]:
        builder.add_node(name, fn)
    builder.add_edge(START, "dispatch")
    builder.add_conditional_edges("dispatch", route_dispatch, {
        "agent": "scope_check", "create": "create_ticket", "cancel": "cancel_ticket",
        "clarify": "clarify_confirmation", "memory_ack": "memory_ack", "blocked": "blocked"})
    builder.add_conditional_edges("scope_check", route_scope, {"agent": "agent", "out_of_scope": "out_of_scope"})
    builder.add_conditional_edges("agent", route_agent, {"tools": "tools", "output_guard": "output_guard"})
    builder.add_edge("tools", "after_tools")
    builder.add_conditional_edges("after_tools", route_after_tools, {"confirmation": "confirmation", "agent": "agent"})
    for node in ["confirmation", "create_ticket", "cancel_ticket", "clarify_confirmation", "memory_ack",
                 "out_of_scope", "blocked", "output_guard"]:
        builder.add_edge(node, END)
    return builder.compile(checkpointer=checkpointer)


# Persistent LangGraph checkpoints survive process restarts. SQLite connection is shared by Streamlit.
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
_checkpoint_conn = sqlite3.connect(CHECKPOINT_PATH, check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_conn)
checkpointer.setup()
graph = build_graph(checkpointer)
