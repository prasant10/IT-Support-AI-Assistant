import database.db as db


def setup_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "test.db")
    db.init_db()
    with db.get_connection() as conn:
        conn.execute("""INSERT INTO tickets
            (ticket_id, employee_id, category, description, priority, status, created_at)
            VALUES ('INCADMIN1', 'EMP001', 'Network', 'Cannot connect', 'High', 'Open', '2026-01-01T00:00:00+00:00')""")


def test_csv_import_assigns_last_five_as_admins(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    employees = db.list_employees()
    assert len(employees) == 30
    admins = [employee for employee in employees if employee["role"] == "it_admin"]
    assert [employee["employee_id"] for employee in admins] == ["EMP026", "EMP027", "EMP028", "EMP029", "EMP030"]


def test_it_admin_can_update_ticket_and_audit_is_written(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    result = db.update_ticket_status("EMP026", "INCADMIN1", "In Progress", "Assigned to support")
    assert result["success"] is True
    history = db.get_ticket_status_history("INCADMIN1")
    assert len(history) == 1
    assert history[0]["updated_by"] == "EMP026"
    assert history[0]["note"] == "Assigned to support"


def test_regular_employee_cannot_update_ticket_status(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    result = db.update_ticket_status("EMP001", "INCADMIN1", "Resolved", "Done")
    assert result["success"] is False
    assert "IT Admin" in result["message"]
    tickets = db.list_all_tickets()
    assert tickets[0]["status"] == "Open"


def test_employee_cannot_request_closure_before_resolved(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    result = db.request_ticket_closure("EMP001", "INCADMIN1")
    assert result["success"] is False
    assert "must be Resolved" in result["message"]


def test_employee_requests_closure_then_it_admin_can_close(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    resolved = db.update_ticket_status("EMP026", "INCADMIN1", "Resolved", "VPN profile repaired")
    assert resolved["success"] is True

    request = db.request_ticket_closure("EMP001", "INCADMIN1", "Issue is fixed")
    assert request["success"] is True
    assert request["status"] == "Closure Requested"

    closed = db.update_ticket_status("EMP026", "INCADMIN1", "Closed", "Closure approved")
    assert closed["success"] is True
    assert closed["new_status"] == "Closed"


def test_it_admin_cannot_close_without_employee_request(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    db.update_ticket_status("EMP026", "INCADMIN1", "Resolved", "Fixed")
    result = db.update_ticket_status("EMP026", "INCADMIN1", "Closed", "Close it")
    assert result["success"] is False
    assert "employee must request" in result["message"].lower()


def test_employee_cannot_request_closure_for_another_employee_ticket(tmp_path, monkeypatch):
    setup_database(tmp_path, monkeypatch)
    db.update_ticket_status("EMP026", "INCADMIN1", "Resolved", "Fixed")
    result = db.request_ticket_closure("EMP002", "INCADMIN1")
    assert result["success"] is False
    assert "not found" in result["message"].lower()
