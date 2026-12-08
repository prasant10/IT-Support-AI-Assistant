import pytest
from memory.long_term_memory import save_memory, list_memories, forget_memories
from database.db import init_db

def test_user_memory_is_scoped_and_deletable(tmp_path, monkeypatch):
    # Uses the configured SQLite DB; test is an integration smoke test for the local demo DB.
    init_db()
    ok, _ = save_memory("EMP1024", "I prefer concise troubleshooting steps")
    assert ok
    assert any("concise" in x["memory_text"] for x in list_memories("EMP1024"))
    assert not any("concise" in x["memory_text"] for x in list_memories("EMP1025"))
    assert forget_memories("EMP1024", "concise") >= 1

def test_sensitive_memory_is_rejected():
    ok, message = save_memory("EMP1024", "My password is abc123")
    assert not ok
    assert "can't save" in message
