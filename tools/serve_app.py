"""
Serve only the app/ folder, only on this computer.

Usage:
    python tools/serve_app.py [port]
"""

import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    # Windows sometimes maps .js to text/plain in the registry, so be explicit
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
app = Path(__file__).resolve().parents[1] / "app"
print(f"http://localhost:{port}  (Ctrl+C to stop)", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(app))).serve_forever()
