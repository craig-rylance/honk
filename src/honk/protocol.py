"""Lightweight stdlib-only Unix domain socket IPC protocol for honk/honkd."""

from __future__ import annotations

import json
import os
import socket
from typing import Any

DEFAULT_SOCKET_NAME = "honk.sock"
MAX_LINE_BYTES = 65536  # requests
MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # LIST replies grow with the number of assets


def default_socket_path() -> str:
    """Resolve the default Unix domain socket path."""
    override = os.environ.get("HONK_SOCKET")
    if override:
        return os.path.expanduser(override)
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return os.path.join(runtime_dir, DEFAULT_SOCKET_NAME)
    login_runtime_dir = f"/run/user/{os.getuid()}"
    if os.path.isdir(login_runtime_dir):
        return os.path.join(login_runtime_dir, DEFAULT_SOCKET_NAME)
    # Never a shared directory such as /tmp, where another user could claim the name first.
    return os.path.join(os.path.expanduser("~"), ".cache", "honk", DEFAULT_SOCKET_NAME)


def encode_request(command: str, arg: str | None = None) -> bytes:
    """Encode a single-line request payload."""
    cmd = command.strip().upper()
    if not cmd or any(ch in cmd for ch in ("\r", "\n", " ", "\t")):
        raise ValueError(f"Invalid IPC command: {command!r}")
    if arg is not None:
        if any(ch in arg for ch in ("\r", "\n")):
            raise ValueError("IPC argument cannot contain newline characters")
        line = f"{cmd} {arg}\n"
    else:
        line = f"{cmd}\n"
    raw = line.encode("utf-8")
    if len(raw) > MAX_LINE_BYTES:
        raise ValueError("IPC request exceeds maximum length")
    return raw


def parse_request(line: str) -> tuple[str, str | None]:
    """Parse a single-line IPC request into (COMMAND, optional_arg)."""
    stripped = line.strip()
    if not stripped:
        raise ValueError("Empty request")
    parts = stripped.split(None, 1)
    cmd = parts[0].upper()
    arg = parts[1].strip() if len(parts) > 1 else None
    if arg == "":
        arg = None
    return cmd, arg


def encode_ok(payload: Any = None) -> bytes:
    """Encode a successful IPC response."""
    if payload is None:
        return b"OK\n"
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return f"OK {body}\n".encode("utf-8")


def encode_err(reason: str) -> bytes:
    """Encode an error IPC response."""
    clean = " ".join(str(reason).splitlines()).strip() or "unknown error"
    return f"ERR {clean}\n".encode("utf-8")


def parse_response(line: str) -> tuple[bool, Any]:
    """Parse a single-line IPC response into (is_ok, payload_or_error_message)."""
    stripped = line.rstrip("\r\n")
    if stripped == "OK":
        return True, None
    if stripped.startswith("OK "):
        raw_payload = stripped[3:]
        try:
            return True, json.loads(raw_payload)
        except json.JSONDecodeError:
            return True, raw_payload
    if stripped.startswith("ERR "):
        return False, stripped[4:]
    if stripped == "ERR":
        return False, "unknown error"
    return False, f"malformed daemon response: {stripped!r}"


def _recv_line(sock: socket.socket) -> str:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            chunks.append(chunk[:nl])
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > MAX_RESPONSE_BYTES:
            raise ValueError("IPC response exceeded maximum line size")
    return b"".join(chunks).decode("utf-8", errors="replace")


def send_request(
    socket_path: str,
    command: str,
    arg: str | None = None,
    timeout: float = 2.0,
) -> tuple[bool, Any]:
    """Send a single IPC request to honkd and return (is_ok, payload_or_error)."""
    payload = encode_request(command, arg)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(socket_path)
        sock.sendall(payload)
        sock.shutdown(socket.SHUT_WR)
        line = _recv_line(sock)
    if not line:
        return False, "empty response from daemon"
    return parse_response(line)
