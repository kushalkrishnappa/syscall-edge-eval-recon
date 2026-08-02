"""Thin HTTP layer over :class:`backend.confirmer.BackendConfirmer`.

JSON over HTTP (HTTPS acceptable per REQ-09); no web framework, just the stdlib
``http.server`` so the backend stays dependency-light. The request-handling
logic is a pure function (:func:`handle_confirm_request`) so it can be tested
without a socket; :func:`make_handler` / :func:`run_server` wire it to HTTP,
optionally over TLS.

Wire protocol:  POST /confirm  {"sequence": [int, ...], "pid": int,
"context": str}  ->  {"confirmed": bool, "scores": {...}, "primary": str,
"threshold": float, "pid": ..., "context": ...}
"""

from __future__ import annotations

import json
import ssl
from http.server import BaseHTTPRequestHandler, HTTPServer

from backend.confirmer import BackendConfirmer


def handle_confirm_request(confirmer: BackendConfirmer, payload: dict) -> dict:
    """Validate a decoded request body, run the confirmer, attach passthroughs.

    Raises:
        ValueError: if ``sequence`` is missing or not a list of ints.
    """
    seq = payload.get("sequence")
    if not isinstance(seq, list) or not all(isinstance(x, int) for x in seq):
        raise ValueError("request 'sequence' must be a list of integers")
    result = confirmer.confirm(seq)
    result["pid"] = payload.get("pid")
    result["context"] = payload.get("context")
    return result


def make_handler(confirmer: BackendConfirmer):
    """Build a BaseHTTPRequestHandler subclass bound to `confirmer`."""

    class ConfirmHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (stdlib naming)
            if self.path != "/confirm":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw or b"{}")
                result = handle_confirm_request(confirmer, payload)
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, result)

        def _json(self, code: int, obj: dict):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # keep the test/output quiet
            pass

    return ConfirmHandler


def run_server(confirmer: BackendConfirmer, host: str = "127.0.0.1",
               port: int = 8443, certfile: str | None = None,
               keyfile: str | None = None) -> None:
    """Run the confirmer HTTP(S) server (blocking).

    If both `certfile` and `keyfile` are given, the socket is wrapped in TLS
    (HTTPS); otherwise it serves plain HTTP (suitable behind a TLS terminator or
    for the local functional demo).
    """
    httpd = HTTPServer((host, port), make_handler(confirmer))
    if certfile and keyfile:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    httpd.serve_forever()
