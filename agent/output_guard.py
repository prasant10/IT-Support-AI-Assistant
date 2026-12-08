"""Output guardrail applied to every final model answer before the user sees it."""
from langchain_core.messages import ToolMessage

from agent.citations import collect_turn_sources, sanitize_citations, extract_citation_ids
from agent.prompts import PROMPT_CANARY
from agent.responses import NOT_IN_KB_MESSAGE, NOT_AVAILABLE_MARKER, LEAK_MESSAGE
from utils.guardrails import redact_secrets


def apply_output_guardrails(answer: str, turn: list) -> tuple[str, list[str]]:
    """Return (safe_answer, actions_taken). `turn` = messages produced in the current turn.

    1. Never leak the system prompt (canary string) and redact anything that looks like an API key.
    2. If the knowledge base was searched and found nothing, and no ticket tool was used, the answer
       is replaced by the fixed "not available" reply (no answering from general knowledge).
    3. Citations must refer to articles retrieved in this turn; others are removed.
    4. A knowledge-based answer always carries at least one citation.
    """
    actions: list[str] = []
    text = answer or ""

    if PROMPT_CANARY in text:
        return LEAK_MESSAGE, ["system_prompt_leak_blocked"]
    redacted = redact_secrets(text)
    if redacted != text:
        text, actions = redacted, actions + ["secret_redacted"]

    tool_names = [m.name for m in turn if isinstance(m, ToolMessage)]
    kb_called = "knowledge_search" in tool_names
    other_tools = any(n != "knowledge_search" for n in tool_names)
    sources = collect_turn_sources(turn)

    if kb_called and not sources and not other_tools:
        if text.strip() != NOT_IN_KB_MESSAGE:
            actions.append("ungrounded_answer_replaced")
        return NOT_IN_KB_MESSAGE, actions

    if sources:
        allowed = {s["ref_id"] for s in sources}
        text, removed = sanitize_citations(text, allowed)
        if removed:
            actions.append(f"invalid_citations_removed:{','.join(removed)}")
        if NOT_AVAILABLE_MARKER not in text and not extract_citation_ids(text, allowed):
            text = text.rstrip() + "\n\nSources: " + ", ".join(f"[{s['ref_id']}]" for s in sources[:2])
            actions.append("citation_added")
    return text, actions
