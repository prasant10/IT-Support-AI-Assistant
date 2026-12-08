from utils.validators import validate_ticket_fields

def test_valid_ticket():
    assert validate_ticket_fields("EMP1024", "VPN", "VPN authentication fails", "Medium") == []

def test_short_description():
    assert validate_ticket_fields("EMP1024", "VPN", "VPN", "Medium")
