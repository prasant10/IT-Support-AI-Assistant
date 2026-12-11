"""Tests for graceful handling of expected tool and workflow failures."""

import json
import sqlite3

from langchain_core.messages import HumanMessage, ToolMessage

import rag.hybrid_retriever as retriever_module
import tools.knowledge_search as knowledge_module
from agent import graph as graph_module
from database.db import init_db, update_ticket_status


class BrokenRetriever:
    def search(self, *args, **kwargs):
        raise sqlite3.OperationalError("database unavailable")


def test_knowledge_search_returns_unavailable_message_when_retriever_fails(monkeypatch):
    monkeypatch.setattr(
        knowledge_module,
        "get_retriever",
        lambda: BrokenRetriever(),
    )

    content, artifact = knowledge_module.knowledge_search.func("VPN is down")

    assert "temporarily unavailable" in content
    assert artifact == []


def test_scope_classifier_failure_fails_open_to_normal_agent(monkeypatch):
    class BrokenClassifier:
        def with_structured_output(self, _schema):
            outer = self

            class BrokenRouter:
                def invoke(self, _messages):
                    raise RuntimeError("classifier unavailable")

            return BrokenRouter()

    monkeypatch.setattr(graph_module, "llm", BrokenClassifier())

    result = graph_module.scope_classifier_node({
        "messages": [HumanMessage(content="How do I reset my VPN password?")]
    })

    assert result == {"intent": "unknown"}


def test_process_tool_results_handles_invalid_json_content():
    message = ToolMessage(
        content="not valid json",
        name="prepare_ticket",
        tool_call_id="call-1",
    )

    result = graph_module.process_tool_results_node({"messages": [message]})

    assert result == {"last_tool": "prepare_ticket"}


def test_process_tool_results_handles_missing_messages():
    assert graph_module.process_tool_results_node({}) == {"last_tool": None}


def test_process_tool_results_handles_non_text_content():
    message = ToolMessage(
        content=[{"type": "text", "text": '{"ready": false, "errors": ["Invalid data"]}'}],
        name="prepare_ticket",
        tool_call_id="call-2",
    )

    result = graph_module.process_tool_results_node({"messages": [message]})

    assert result == {"last_tool": "prepare_ticket"}


def test_ticket_update_rejects_regular_employee(tmp_path, monkeypatch):
    monkeypatch.setattr("database.db.DATABASE_PATH", tmp_path / "failure.db")
    init_db()

    result = update_ticket_status(
        "EMP005",
        "INC999999XX",
        "Resolved",
        "Test update",
    )

    assert result["success"] is False
    assert "IT Admin" in result["message"]


def test_ticket_update_returns_invalid_status_error(tmp_path, monkeypatch):
    monkeypatch.setattr("database.db.DATABASE_PATH", tmp_path / "failure.db")
    init_db()

    result = update_ticket_status(
        "EMP030",
        "INC999999XX",
        "Not A Real Status",
        "Test update",
    )

    assert result["success"] is False
    assert "Invalid status" in result["message"]
