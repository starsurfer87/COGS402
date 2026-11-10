"""
server.py - local web server for the breath labeling tool (labeling/DESIGN.md).

Edit the labels of an existing recording:
    python labeling/server.py --audio data/recordings/session1.wav

Record a new one, holding I (inhale) or E (exhale) as you breathe, then
fine-tune:
    python labeling/server.py --record session1

You only mark inhales and exhales (plus `ignore` regions in the editor). Holds
are inferred from the silences between them (see holds.py).

Run from the breath/ folder. Labels are saved next to the audio as
<recording>.labels.txt (tab-separated, seconds) and are checked with
annotations.validate before they are written. The server listens on
127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from labeling.holds import DEFAULT_HOLD_MIN                                 # noqa: E402
from labeling.marking import DEFAULT_LAG                                    # noqa: E402
from labeling.session import Session, SessionError                         # noqa: E402

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        server_version = "BreathLabeler"

        def log_message(self, fmt, *args):          # keep the console quiet
            pass

        # ---- helpers ---------------------------------------------------
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _error(self, e: SessionError) -> None:
            self._json({"error": str(e), "problems": e.problems}, e.status)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except ValueError:
                raise SessionError("request body is not valid JSON")

        # ---- routes ----------------------------------------------------
        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    return self._static("editor.html")
                if url.path.startswith("/static/"):
                    return self._static(url.path[len("/static/"):])
                if url.path == "/api/record/live":
                    # No session.lock: polled ~10x a second while recording.
                    return self._json(session.live(
                        float(q.get("seconds", ["12"])[0]), int(q.get("bins", ["800"])[0])))
                with session.lock:
                    if url.path == "/api/info":
                        return self._json(session.info())
                    if url.path == "/api/labels":
                        return self._json(session.labels())
                    if url.path == "/api/audio":
                        if not session.duration:
                            return self._json({"error": "no audio yet"}, 404)
                        return self._send(200, session.wav(), "audio/wav")
                    if url.path == "/api/peaks":
                        t0 = float(q.get("start", ["0"])[0])
                        t1 = float(q.get("end", [str(session.duration)])[0])
                        bins = int(q.get("bins", ["1000"])[0])
                        return self._json(session.peaks(t0, t1, bins))
                self._json({"error": "not found"}, 404)
            except SessionError as e:
                self._error(e)
            except ValueError as e:
                self._json({"error": f"bad request: {e}"}, 400)

        def do_POST(self):
            url = urlparse(self.path)
            try:
                body = self._body()
                if url.path == "/api/labels":
                    with session.lock:
                        inferred = session.set_labels(body.get("segments", []),
                                                      body.get("hold_min"))
                    return self._json({"ok": True, **inferred})
                if url.path == "/api/holds":              # preview, saves nothing
                    with session.lock:
                        inferred = session.preview_holds(body.get("segments", []),
                                                         body.get("hold_min"))
                    return self._json(inferred)
                if url.path == "/api/record/start":
                    with session.lock:
                        session.start_recording()
                    return self._json({"ok": True})
                if url.path == "/api/record/mark":
                    # No session.lock: the recorder has its own, and key
                    # events must be stamped without waiting on anything.
                    t = session.mark(body.get("label"), bool(body.get("down")))
                    return self._json({"ok": True, "t": t})
                if url.path == "/api/record/stop":
                    with session.lock:
                        session.stop_recording(
                            float(body.get("lag_start", DEFAULT_LAG)),
                            float(body.get("lag_end", DEFAULT_LAG)),
                            body.get("hold_min"))
                    return self._json({"ok": True})
                self._json({"error": "not found"}, 404)
            except SessionError as e:
                self._error(e)
            except (TypeError, ValueError) as e:
                self._json({"error": f"bad request: {e}"}, 400)

        def _static(self, name: str) -> None:
            path = os.path.join(STATIC, os.path.basename(name))
            ext = os.path.splitext(path)[1]
            if ext not in TYPES or not os.path.isfile(path):
                return self._json({"error": "not found"}, 404)
            with open(path, "rb") as f:
                self._send(200, f.read(), TYPES[ext])

    return Handler


def make_server(session: Session, port: int = 8770) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--audio", help="audio file to label (wav, m4a, mp4 ...)")
    what.add_argument("--record", metavar="NAME",
                      help="record a new clip to data/recordings/NAME.wav")
    ap.add_argument("--port", type=int, default=8770,
                    help="web port (default 8770; the detector's WebSocket uses 8765)")
    ap.add_argument("--rate", type=int, default=16000, help="recording sample rate")
    ap.add_argument("--device", help="sounddevice input device (name or index)")
    ap.add_argument("--hold-min", type=float, default=DEFAULT_HOLD_MIN, metavar="SECONDS",
                    help="a silence between two breath phases at least this long "
                         f"is labelled a hold (default {DEFAULT_HOLD_MIN:g}; "
                         "changeable in the page)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = ap.parse_args()

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    if args.audio and not os.path.isfile(args.audio):
        ap.error(f"audio file not found: {args.audio}")

    try:
        session = Session(audio_path=args.audio, record_name=args.record,
                          sample_rate=args.rate, device=device, hold_min=args.hold_min)
    except SessionError as e:
        ap.error(str(e))
    server = make_server(session, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Labeling tool at {url}  (Ctrl+C to stop)")
    if args.record:
        print(f"Recording will be saved to {os.path.relpath(session.record_path)}")
    elif session.labels_path:
        print(f"Labels file: {session.labels_path}")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
