from datetime import datetime, timedelta, timezone

import database.db as db


def setup_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "test.db")
    db.init_db()
    with db.get_connection() as conn:
        conn.execute("""INSERT INTO tickets
            (ticket_id, employee_id, category, description, priority, status, created_at)
            VALUES ('INC1001', 'EMP001', 'VPN', 'VPN authentication fails', 'Medium', 'Open', ?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),))


def set_ticket_age(ticket_id, age):
    created_at = (datetime.now(timezone.utc) - age).isoformat(timespec="seconds")
    with db.get_connection() as conn:
        conn.execute("UPDATE tickets SET created_at = ?, status = 'In Progress', escalated_at = NULL WHERE ticket_id = ?",
                     (created_at, ticket_id))


def test_escalation_rejected_before_four_hours(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    set_ticket_age("INC1001", timedelta(hours=3, minutes=30))
    result = db.request_ticket_escalation("EMP001", "INC1001", "Still unresolved")
    assert result["success"] is False
    assert result["code"] == "too_early"
    assert "wait" in result["message"].lower()


def test_escalation_allowed_after_four_hours(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    set_ticket_age("INC1001", timedelta(hours=4, minutes=1))
    result = db.request_ticket_escalation("EMP001", "INC1001", "Still unresolved")
    assert result["success"] is True
    assert result["status"] == "Escalated"
    with db.get_connection() as conn:
        row = conn.execute("SELECT status, escalated_at FROM tickets WHERE ticket_id = 'INC1001'").fetchone()
    assert row["status"] == "Escalated"
    assert row["escalated_at"] is not None


def test_employee_cannot_escalate_another_employees_ticket(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    set_ticket_age("INC1001", timedelta(hours=5))
    result = db.request_ticket_escalation("EMP002", "INC1001", "Unauthorized")
    assert result["success"] is False
    assert result["code"] == "not_found"


def test_duplicate_escalation_is_rejected(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    set_ticket_age("INC1001", timedelta(hours=5))
    first = db.request_ticket_escalation("EMP001", "INC1001", "Still unresolved")
    second = db.request_ticket_escalation("EMP001", "INC1001", "Again")
    assert first["success"] is True
    assert second["success"] is False
    assert second["code"] == "already_escalated"
