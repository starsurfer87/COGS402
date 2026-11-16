"""
sinks.py - where derived messages go: stdout, CSV, WebSocket, OSC, and the
console level meter. Also hosts the WebSocket server, whose clients can send
commands ("inhale" = sync, "flip") that are queued in `cmds`.
"""

from __future__ import annotations

import collections
import csv
import json
import sys
import threading
import time

# Commands from the keyboard / WebSocket clients ("inhale" = sync, "flip")
cmds = collections.deque()

_ws_clients: set = set()
_level_clients: set = set()   # clients that opted in to the level stream with {"subscribe": "level"}

_ws_out = collections.deque(maxlen=200)   # oldest messages dropped if clients stall
_ws_wake = threading.Event()


def _ws_send(evt: dict, level_only: bool = False):
    """Queue a message; the sender thread delivers it. Never blocks the caller.
    level_only messages go only to clients subscribed to the level stream."""
    _ws_out.append((json.dumps(evt), level_only))
    _ws_wake.set()


def _ws_sender():
    while True:
        _ws_wake.wait()
        _ws_wake.clear()
        while _ws_out:
            msg, level_only = _ws_out.popleft()
            dead = set()
            for ws in list(_level_clients if level_only else _ws_clients):
                try:
                    ws.send(msg)
                except Exception:
                    dead.add(ws)
            _ws_clients.difference_update(dead)
            _level_clients.difference_update(dead)


def start_ws_server(port: int):
    from websockets.sync.server import serve as ws_serve

    def _handler(websocket):
        _ws_clients.add(websocket)
        print(f"[ws] client connected  total={len(_ws_clients)}", file=sys.stderr)
        try:
            for msg in websocket:
                # Accept plain "inhale" / "flip" or {"cmd": "inhale"}.
                # A client opts in to the level stream with {"subscribe": "level"}.
                try:
                    data = json.loads(msg)
                    if data.get("subscribe") == "level":
                        _level_clients.add(websocket)
                    cmd = data.get("cmd", "")
                except Exception:
                    cmd = str(msg).strip()
                if cmd in ("inhale", "flip"):
                    cmds.append(cmd)
        finally:
            _ws_clients.discard(websocket)
            _level_clients.discard(websocket)
            print(f"[ws] client disconnected  total={len(_ws_clients)}", file=sys.stderr)

    def _thread():
        try:
            with ws_serve(_handler, "localhost", port) as server:
                print(f"[ws] server listening on port {port}", file=sys.stderr)
                server.serve_forever()
        except Exception as e:
            print(f"[ws] server error: {e}", file=sys.stderr)

    threading.Thread(target=_thread, daemon=True).start()
    threading.Thread(target=_ws_sender, daemon=True).start()


class Sinks:
    """Routes derived messages: events -> stdout + CSV (+ WS, OSC);
    level messages -> WS (subscribers) / OSC / stdout when `levels_stdout`."""

    # Start events leave duration_s / amplitude blank (not known yet); `id`
    # ties a segment's start, end and corrections together; `corrected` is
    # auto / manual / sync on rows that relabel an earlier phase.
    CSV_FIELDS = ["timestamp", "event", "duration_s", "amplitude", "bpm_rolling",
                  "id", "corrected"]

    def __init__(self, csv_path: str, ws: bool = False, osc_client=None,
                 levels_stdout: bool = False):
        self.ws, self.osc, self.levels_stdout = ws, osc_client, levels_stdout
        self._csv_file = open(csv_path, "w", newline="", buffering=1)
        self._csv = csv.DictWriter(
            self._csv_file,
            fieldnames=self.CSV_FIELDS,
            extrasaction="ignore",
        )
        self._csv.writeheader()

    def send(self, msg: dict) -> None:
        if msg["event"] == "level":
            self._level(msg)
        else:
            self._event(msg)

    def _event(self, evt: dict) -> None:
        print(json.dumps(evt), flush=True)
        self._csv.writerow(evt)
        if self.ws:
            _ws_send(evt)
        if self.osc:
            # Fixed six arguments. Fields that don't apply to an event (for
            # example the duration of a phase that has just started) are 0.0;
            # ids start at 1, so an id of 0 means "none". `corrected` is not
            # sent over OSC.
            self.osc.send_message(
                "/breath/event",
                [evt["event"], evt["timestamp"],
                 evt.get("duration_s", 0.0), evt.get("amplitude", 0.0),
                 evt["bpm_rolling"], evt.get("id", 0)],
            )

    def _level(self, msg: dict) -> None:
        # Too frequent for stdout / CSV unless asked for (--levels).
        if self.levels_stdout:
            print(json.dumps(msg), flush=True)
        if self.ws and _level_clients:
            _ws_send(msg, level_only=True)
        if self.osc:
            self.osc.send_message(
                "/breath/level",
                [msg["level"], msg["amplitude"], int(msg["active"]),
                 msg["phase"] or "", int(msg["held"])],
            )

    def close(self) -> None:
        self._csv_file.close()


class Meter:
    """ASCII level meter on stderr (does not pollute JSON stdout)."""

    WIDTH = 40

    def __init__(self, hz: float = 20, enabled: bool = True):
        self.hz, self.enabled = hz, enabled
        self._last = 0.0

    def update(self, level: float, speech: bool, label: str, scale: float) -> None:
        if not self.enabled:
            return
        t = time.time()
        if t - self._last < 1.0 / self.hz:
            return
        self._last = t
        # Auto-scale: full bar ~ 1.5 x your loudest typical breath (once known)
        filled = min(self.WIDTH, int(self.WIDTH * level / max(scale, 1e-9)))
        bar    = "█" * filled + "░" * (self.WIDTH - filled)
        gate   = " \033[31m[SPEECH]\033[0m" if speech else "         "
        tag    = f"  \033[32m{label}\033[0m" if label else ""
        sys.stderr.write(f"\r[{bar}] {level:.5f}{gate}{tag}   ")
        sys.stderr.flush()
