import pytest

from database.db import init_db, insert_ticket, find_duplicate_ticket, get_connection


@pytest.fixture(autouse=True)
def database():
    init_db()


def test_duplicate_issue_is_detected_at_preview():
    first = insert_ticket("EMP005", "Network", "VPN authentication is failing on laptop", "High")

    duplicate = find_duplicate_ticket(
        "EMP005",
        "Network",
        "My VPN authentication keeps failing on the laptop",
    )

    assert duplicate is not None
    assert duplicate["ticket_id"] == first["ticket_id"]


def test_duplicate_ticket_is_blocked_at_database_insert():
    insert_ticket("EMP005", "Email", "Outlook is not syncing on my phone", "Medium")

    with pytest.raises(ValueError, match="Duplicate ticket found"):
        insert_ticket("EMP005", "Email", "Outlook will not synchronize on phone", "High")


def test_closed_issue_allows_a_new_ticket():
    first = insert_ticket("EMP005", "Printer", "Printer is offline in meeting room", "Medium")
    with get_connection() as conn:
        conn.execute("UPDATE tickets SET status='Closed' WHERE ticket_id=?", (first["ticket_id"],))

    assert find_duplicate_ticket(
        "EMP005", "Printer", "Printer is offline in meeting room"
    ) is None

    new_ticket = insert_ticket("EMP005", "Printer", "Printer is offline in meeting room", "Medium")
    assert new_ticket["ticket_id"] != first["ticket_id"]
