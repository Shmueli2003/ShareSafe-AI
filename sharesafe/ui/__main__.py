"""python -m sharesafe.ui : open the demo window in the browser."""

from __future__ import annotations

import argparse
import sys
import tempfile
import webbrowser
from pathlib import Path

from sharesafe.ui.checker import Checker
from sharesafe.ui.server import make_server


def main() -> None:
    parser = argparse.ArgumentParser(description="ShareSafe AI: drop an order screenshot and see what an attacker can rebuild.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", dest="open", action="store_false", help="do not open the browser")
    args = parser.parse_args()

    print("Loading Tesseract, Presidio and the Hebrew name model...", flush=True)  # before the first image, so it does not wait
    try:
        from sharesafe.masking.detect import analyzer
        from sharesafe.masking.names import model
        from sharesafe.ocr.tesseract import tesseract
        tesseract()
        analyzer()
        if model() is None:
            print("without the name model: full names in free text are not found", flush=True)
    except ModuleNotFoundError as e:
        sys.exit(f"missing {e.name}: pip install -e \".[masking]\"")

    with tempfile.TemporaryDirectory(prefix="sharesafe_") as work_dir:
        try:
            server = make_server(Checker(Path(work_dir)), args.port)
        except OSError:
            sys.exit(f"port {args.port} is in use: another window is open, or choose --port")
        url = f"http://localhost:{server.server_port}/"
        print(f"ShareSafe AI is running at {url}  (Ctrl+C stops it and deletes the images)", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
