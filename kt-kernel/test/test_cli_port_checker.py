import pytest

from kt_kernel.cli.utils import port_checker


@pytest.mark.parametrize("start_port", [65534, 65535, 65536])
def test_port_search_stops_at_last_tcp_port(monkeypatch, start_port):
    attempted = []

    def occupied(host, port):
        attempted.append(port)
        return False

    monkeypatch.setattr(port_checker, "is_port_available", occupied)
    assert port_checker.find_available_port("localhost", start_port) == (False, start_port)
    assert attempted == list(range(start_port, 65536))


def test_port_search_can_suggest_last_tcp_port(monkeypatch):
    monkeypatch.setattr(port_checker, "is_port_available", lambda host, port: port == 65535)
    assert port_checker.find_available_port("localhost", 65534, max_attempts=1) == (False, 65534)
    assert port_checker.find_available_port("localhost", 65534, max_attempts=2) == (True, 65535)
