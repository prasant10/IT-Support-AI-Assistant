import database.db as db
from utils.identity import find_employee_in_text, looks_like_id_attempt, remove_employee_id, has_question


def setup_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "t.db")
    db.init_db()


def test_valid_id_matches_case_insensitively_and_returns_role(tmp_path, monkeypatch):
    setup_db(tmp_path, monkeypatch)
    assert find_employee_in_text("EMP005")["full_name"] == "Vikram Singh"
    assert find_employee_in_text("emp005")["employee_id"] == "EMP005"
    assert find_employee_in_text("my employee id is EMP005 please")["role"] == "employee"
    assert find_employee_in_text("EMP030")["role"] == "it_admin"            # role comes from the database


def test_unknown_or_missing_id_does_not_match(tmp_path, monkeypatch):
    setup_db(tmp_path, monkeypatch)
    assert find_employee_in_text("EMP999") is None
    assert find_employee_in_text("my vpn is not working again") is None
    find_employee_in_text("x' OR '1'='1'; DROP TABLE employees;--")          # parameterised; must not raise
    assert len(db.list_employees()) == 30
    assert find_employee_in_text("") is None


def test_inactive_employee_cannot_sign_in(tmp_path, monkeypatch):
    setup_db(tmp_path, monkeypatch)
    with db.get_connection() as conn:
        conn.execute("UPDATE employees SET is_active=0 WHERE employee_id='EMP005'")
    assert find_employee_in_text("EMP005") is None


def test_helpers():
    assert looks_like_id_attempt("EMP5") and looks_like_id_attempt("my id is EMP5")
    assert not looks_like_id_attempt("my vpn keeps disconnecting when I work from home")
    assert remove_employee_id("EMP005 my vpn is not working", "EMP005") == "my vpn is not working"
    assert remove_employee_id("my employee id is EMP005", "EMP005") == ""
    assert remove_employee_id("EMP005 the number is wrong, no network", "EMP005") == "the number is wrong, no network"
    assert not has_question("") and has_question("vpn down")
