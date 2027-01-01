"""The local demo window: a small web server on this computer only, and one page.

    python -m sharesafe.ui

Standard library only, so there is nothing to install for the presentation. It listens
on 127.0.0.1, keeps the images in a temporary folder and deletes it when it stops.
The full web UI (FastAPI, choosing a scenario, approving masks) is semester B, #28 and #30.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sharesafe.ui.checker import Checker, UploadError

HOST = "127.0.0.1"
PAGE = Path(__file__).parent / "page.html"
MAX_BYTES = 20_000_000
IMAGE = re.compile(r"/image/([0-9a-f]{16})/(original|masked|repaired)")
ACTION = re.compile(r"/(attack|repair)/([0-9a-f]{16})")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server

    def do_GET(self) -> None:
        if not self._from_this_computer():
            return
        if self.path.split("?")[0] == "/":
            return self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        found = IMAGE.fullmatch(self.path)
        if found:
            try:
                return self._send(200, "image/png", self.server.checker.image_path(*found.groups()).read_bytes())
            except KeyError:
                pass
        self._json(404, {"error": "לא נמצא"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BYTES:
            self.close_connection = True  # the body is not read
            return self._json(413, {"error": "הקובץ גדול מדי. נסו צילום מסך רגיל."})
        body = self.rfile.read(length)
        # Only our page sends this header; a page of another site cannot add it.
        if not self._from_this_computer(self.headers.get("X-ShareSafe") == "1"):
            return
        action = ACTION.fullmatch(self.path)
        try:
            with self.server.engine:  # one image at a time
                if self.path == "/scan":
                    return self._json(200, self.server.checker.scan(body))
                if action:
                    name, upload_id = action.groups()
                    run = self.server.checker.attack if name == "attack" else self.server.checker.repair
                    return self._json(200, run(upload_id))
        except UploadError as e:
            return self._json(400, {"error": str(e)})
        except KeyError:
            pass  # an image of an earlier session
        except Exception as e:  # the window stays usable; the details are in the terminal
            self.log_error("%s: %s", type(e).__name__, e)
            return self._json(500, {"error": f"הבדיקה נעצרה: {e}"})
        self._json(404, {"error": "לא נמצא"})

    def _from_this_computer(self, allowed: bool = True) -> bool:
        port = self.server.server_port
        if allowed and self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}"):
            return True
        self._json(403, {"error": "הגישה חסומה"})
        return False

    def _json(self, status: int, data: dict) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _send(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, *args) -> None:
        pass  # only errors are printed


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, checker: Checker, port: int):
        super().__init__((HOST, port), Handler)
        self.checker = checker
        self.engine = threading.Lock()


def make_server(checker: Checker, port: int) -> Server:
    """A server for this checker; port 0 picks a free one."""
    return Server(checker, port)
