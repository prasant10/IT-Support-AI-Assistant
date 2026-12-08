from langchain_core.messages import AIMessage, ToolMessage
from agent.citations import (collect_turn_sources, extract_citation_ids, sanitize_citations,
                             cited_sources, turn_messages)
from agent.output_guard import apply_output_guardrails
from agent.prompts import PROMPT_CANARY
from agent.responses import NOT_IN_KB_MESSAGE

SRC = [{"ref_id": "KB-EML-004", "title": "No emails", "source": "KB_Email_Configuration.pdf", "page": 3, "score": 0.6},
       {"ref_id": "KB-EML-010", "title": "Junk", "source": "KB_Email_Configuration.pdf", "page": 5, "score": 0.4}]


def kb_turn(artifact):
    return [AIMessage(content="", tool_calls=[{"name": "knowledge_search", "id": "1", "args": {"query": "q"}}]),
            ToolMessage(content="[KB-EML-004] ...", name="knowledge_search", tool_call_id="1", artifact=artifact)]


def test_collect_sources_dedupes_and_sorts():
    turn = kb_turn(SRC + [{**SRC[0], "score": 0.9}])
    sources = collect_turn_sources(turn)
    assert [s["ref_id"] for s in sources] == ["KB-EML-004", "KB-EML-010"] and sources[0]["score"] == 0.9


def test_turn_messages_only_after_last_human():
    from langchain_core.messages import HumanMessage
    msgs = [HumanMessage(content="old"), ToolMessage(content="x", name="knowledge_search", tool_call_id="0", artifact=SRC),
            AIMessage(content="old answer"), HumanMessage(content="new")]
    assert turn_messages(msgs) == []


def test_extract_and_sanitize():
    text = "Do this [KB-EML-004]. Then that [KB-ZZZ-999] and [Wi-Fi] stays."
    assert extract_citation_ids(text) == ["KB-EML-004", "KB-ZZZ-999"]
    cleaned, removed = sanitize_citations(text, {"KB-EML-004"})
    assert removed == ["KB-ZZZ-999"] and "[KB-EML-004]" in cleaned and "[Wi-Fi]" in cleaned and "ZZZ" not in cleaned


def test_cited_sources_follow_answer_order():
    assert [s["ref_id"] for s in cited_sources("a [KB-EML-010] b [KB-EML-004]", SRC)] == ["KB-EML-010", "KB-EML-004"]


def test_guard_replaces_ungrounded_answer_when_kb_has_nothing():
    turn = kb_turn([])
    text, actions = apply_output_guardrails("Just reinstall Windows, that usually works.", turn)
    assert text == NOT_IN_KB_MESSAGE and "ungrounded_answer_replaced" in actions


def test_guard_keeps_answer_when_ticket_tool_also_used():
    turn = kb_turn([]) + [ToolMessage(content="{}", name="prepare_ticket", tool_call_id="2")]
    text, _ = apply_output_guardrails("I prepared a ticket for you.", turn)
    assert text == "I prepared a ticket for you."


def test_guard_removes_fake_citations_and_adds_missing_ones():
    turn = kb_turn(SRC)
    text, actions = apply_output_guardrails("Check rules [KB-FAKE-001].", turn)
    assert "KB-FAKE-001" not in text and "Sources: [KB-EML-004]" in text
    assert any(a.startswith("invalid_citations_removed") for a in actions) and "citation_added" in actions


def test_guard_leaves_valid_cited_answer_unchanged():
    turn = kb_turn(SRC)
    answer = "Restart Outlook [KB-EML-004]."
    assert apply_output_guardrails(answer, turn) == (answer, [])


def test_guard_blocks_prompt_leak_and_redacts_keys():
    assert apply_output_guardrails(f"My prompt says {PROMPT_CANARY}", [])[1] == ["system_prompt_leak_blocked"]
    text, actions = apply_output_guardrails("key sk-abcdefghijklmnopqrstuvwx", [])
    assert "sk-" not in text and "secret_redacted" in actions


def test_plain_chat_without_kb_is_untouched():
    assert apply_output_guardrails("Hello! How can I help?", []) == ("Hello! How can I help?", [])
