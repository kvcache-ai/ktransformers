"""
Port availability checking utilities.
"""

import socket
import sys
from typing import Tuple


def is_port_available(host: str, port: int) -> bool:
    """Check if a port is available on the given host.

    Args:
        host: IPv4 or IPv6 address (e.g., "0.0.0.0", "127.0.0.1", "::1")
        port: Port number to check

    Returns:
        True if port is available, False if occupied
    """
    try:
        bind_host = "" if host == "0.0.0.0" else host
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, port))
        return True

    except OSError:
        # If any error occurs, assume port is not available
        return False


def find_available_port(host: str, start_port: int, max_attempts: int = 100) -> Tuple[bool, int]:
    """Find an available port starting from start_port.

    Args:
        host: Host address
        start_port: Starting port number to check
        max_attempts: Maximum number of ports to try

    Returns:
        Tuple of (found, port_number)
        - found: True if an available port was found
        - port_number: The available port number (or start_port if not found)
    """
    for port in range(start_port, min(start_port + max_attempts, 65536)):
        if is_port_available(host, port):
            return True, port

    return False, start_port
