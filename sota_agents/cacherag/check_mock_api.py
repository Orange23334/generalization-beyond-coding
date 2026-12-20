"""Exit 0 when the CRAG mock API accepts a connection on the given address.

    check_mock_api.py http://127.0.0.1:8000
"""
import socket
import sys
import urllib.parse

u = urllib.parse.urlparse(sys.argv[1])
socket.create_connection((u.hostname, u.port or 80), timeout=5).close()
