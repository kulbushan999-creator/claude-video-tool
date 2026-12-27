#!/usr/bin/env python3
"""
Instant browser download page for a finished video.

The problem this solves: a video file sitting in a folder (or in an AI
chat sandbox) often has no working download button. This starts a tiny
local web server in well under 5 seconds and opens a page in the browser
with a big Download button plus an in-browser preview.

    python download_server.py output.mp4
    python download_server.py output.mp4 --port 8765 --no-open

Then open the printed URL (it opens automatically unless --no-open) and
click Download. Press Ctrl-C in the terminal to stop the server.

Standard library only — no pip packages.

Safety:
- Serves exactly ONE file (the one you name). No folder listing, no
  other paths, so nothing else on the disk is reachable.
- Binds to 127.0.0.1 (this computer only) by default.
- With --host 0.0.0.0 (share on your home Wi-Fi / LAN), a random token
  is added to the URL and required for every request, so other people
  on the network cannot guess the link.
- Supports HTTP Range requests, so the browser preview can seek and a
  paused download can resume instead of starting over.

Honest limit: this serves the file from the machine running the script.
If the video was made inside a remote AI sandbox (e.g. a Claude chat),
running this there gives a link that only works inside that sandbox —
the file still has to be attached/exported by that service, or this
script has to run on a machine your browser can reach (your own PC).
"""

import argparse
import html
import mimetypes
import re
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

DEFAULT_PORT = 8765
CHUNK = 256 * 1024


def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0


def page_html(filename, size_text, token_qs):
    name = html.escape(filename)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Download {name}</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee;
      display:flex;flex-direction:column;align-items:center;padding:24px}}
 h1{{font-size:20px;word-break:break-all;text-align:center}}
 video{{max-width:min(960px,100%);border-radius:12px;background:#000}}
 a.btn{{display:inline-block;margin:20px 0 8px;padding:16px 40px;font-size:20px;
      font-weight:700;color:#fff;background:#1a9e4b;border-radius:12px;
      text-decoration:none}}
 a.btn:active{{background:#14803c}}
 p{{color:#aaa}}
</style></head><body>
<h1>{name}</h1>
<video controls preload="metadata" src="/video{token_qs}"></video>
<a class="btn" href="/download{token_qs}" download="{name}">⬇ Download video ({size_text})</a>
<p>If the download does not start, right-click the button and choose
“Save link as…”. Keep the terminal window open until it finishes.</p>
</body></html>""".encode("utf-8")


def make_handler(video_path, token):
    video_path = Path(video_path).resolve()
    filename = video_path.name
    content_type = mimetypes.guess_type(filename)[0] or "video/mp4"
    token_qs = f"?t={token}" if token else ""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "ClaudeVideoTool/1.0"

        def log_message(self, fmt, *args):  # keep terminal clean
            pass

        def _authorized(self, query):
            if not token:
                return True
            return parse_qs(query).get("t", [""])[0] == token

        def _send(self, code, body=b"", ctype="text/plain; charset=utf-8",
                  extra=None, head_only=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if body and not head_only:
                self.wfile.write(body)

        def do_HEAD(self):
            self._handle(head_only=True)

        def do_GET(self):
            self._handle(head_only=False)

        def _handle(self, head_only):
            parsed = urlparse(self.path)
            route = parsed.path
            if not self._authorized(parsed.query):
                self._send(403, b"Forbidden: bad or missing token.",
                           head_only=head_only)
                return
            if route == "/health":
                self._send(200, b"ok", head_only=head_only)
            elif route in ("/", "/index.html"):
                size = human_size(video_path.stat().st_size)
                self._send(200, page_html(filename, size, token_qs),
                           ctype="text/html; charset=utf-8",
                           head_only=head_only)
            elif route in ("/download", "/video"):
                self._serve_file(download=(route == "/download"),
                                 head_only=head_only)
            else:
                self._send(404, b"Not found.", head_only=head_only)

        def _serve_file(self, download, head_only):
            size = video_path.stat().st_size
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range", "")
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:  # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self._send(416, b"Range not satisfiable",
                               extra={"Content-Range": f"bytes */{size}"},
                               head_only=head_only)
                    return
                end = min(end, size - 1)
                status = 206

            length = end - start + 1
            disposition = "attachment" if download else "inline"
            # RFC 5987 filename* keeps non-ASCII names intact.
            cd = (f"{disposition}; filename*=UTF-8''{quote(filename)}")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Disposition", cd)
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range",
                                 f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return
            remaining = length
            with open(video_path, "rb") as f:
                f.seek(start)
                while remaining > 0:
                    block = f.read(min(CHUNK, remaining))
                    if not block:
                        break
                    try:
                        self.wfile.write(block)
                    except (BrokenPipeError, ConnectionResetError):
                        return  # user cancelled; nothing to fix
                    remaining -= len(block)

    return Handler


def start_server(video_path, host="127.0.0.1", port=DEFAULT_PORT):
    """Bind and return (server, url). Tries the next ports if busy.

    Binding is the only setup, so the download page is reachable in
    well under a second — no waiting for anything to process.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    local_only = host in ("127.0.0.1", "localhost", "::1")
    token = "" if local_only else secrets.token_urlsafe(16)
    handler = make_handler(video_path, token)

    last_error = None
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate), handler)
            break
        except OSError as e:
            last_error = e
    else:
        raise OSError(f"no free port in {port}-{port + 19}: {last_error}")

    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{shown_host}:{server.server_address[1]}/"
    if token:
        url += f"?t={token}"
    return server, url


def serve_file(video_path, host="127.0.0.1", port=DEFAULT_PORT,
               open_browser=True):
    """Serve one video with a download page until Ctrl-C."""
    started = time.time()
    server, url = start_server(video_path, host=host, port=port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    ready_in = time.time() - started

    size = human_size(Path(video_path).stat().st_size)
    print(f"Download page ready in {ready_in:.2f}s: {url}", flush=True)
    print(f"  {Path(video_path).name} ({size}) — open the link, "
          f"click the green Download button.", flush=True)
    if host in ("0.0.0.0", "::"):
        print("  Shared on your local network: anyone with this exact "
              "link (token included) can download. Do not post it "
              "publicly.", flush=True)
    print("  Keep this window open while downloading. "
          "Ctrl-C stops the server.", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass  # headless machine: the printed URL still works
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\nDownload server stopped.")
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(
        description="Instant browser download page for one video file "
                    "(ready in under 5 seconds).")
    parser.add_argument("video", help="path to the finished video file")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default 127.0.0.1, this PC "
                             "only; use 0.0.0.0 to share on home Wi-Fi)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port (default {DEFAULT_PORT}; next free "
                             "port is used if busy)")
    parser.add_argument("--no-open", action="store_true",
                        help="do not auto-open the browser")
    args = parser.parse_args()
    try:
        serve_file(args.video, host=args.host, port=args.port,
                   open_browser=not args.no_open)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
