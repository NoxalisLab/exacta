#!/usr/bin/env python3
"""One address for several models of which only one fits in memory. Contract with the services: spec/switch.md.

  exacta_switch.py CONFIG.json

CONFIG.json: {"models": [{"name": "qwen4", "aliases": ["qengine"], "url": "http://127.0.0.1:8011"}, ...], "min_dwell_s": 60, ...}
An alias "*" receives the requests whose model is not in the list. Settings and defaults: DEFAULTS below.
Environment: QE_HOST, QE_PORT (127.0.0.1:8000), QE_API_KEY (the same key as the services; empty: none).

Each request waits here, connection open, until its model serves. Nothing is written down: started again, this program asks the services
where they are. The requests that waited in it are then lost for good, and their clients see a closed connection. A request is sent to a
service once: when the answer is lost, the client is told, and nothing is sent again.
"""
import http.client
import json
import os
import select
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

DEFAULTS = {
    "min_dwell_s": 60,    # shortest stay on a model, from the moment it serves
    "patience_s": 60,     # after that, a model with work to do keeps the machines until a request for another one has waited this long
    "max_wait_s": 300,    # a request that has not started after this long is refused, unless the machines are already on their way to its model
    "load_max_s": 330,    # longer than QE_STANDBY_LOAD_S: the service gives up first
    "retry_s": 60,        # a model that did not load is refused for this long, twice as long each time, 900 s at most
    "queue_max": 64,      # waiting requests per model
    "inflight": 0,        # requests sent to a service at a time; 0: twice the sequences it decodes together, or what it admits if that is less
}
KEY = os.environ.get("QE_API_KEY", "")
READ_S = 120  # a client that takes or sends nothing for this long is dropped: its request would hold the machines for ever
BODY_MAX = 64 << 20  # bytes of a request; a longer one is refused before it is read


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "switch:", *a, file=sys.stderr, flush=True)


def left(sock):
    """The client has closed its end, whatever it sent before that. Never waits, reads nothing."""
    try:
        p = select.poll()  # select() stops at descriptor 1023
        p.register(sock, select.POLLRDHUP)
        return bool(p.poll(0))
    except (OSError, ValueError):
        return True


class Refused(Exception):
    def __init__(self, code, text, retry=None):
        super().__init__(text)
        self.code, self.retry = code, retry


class Model:
    def __init__(self, c):
        self.name, self.aliases = c["name"], list(c.get("aliases", []))
        u = urlsplit(c["url"])
        self.host, self.port = u.hostname, u.port or 80
        self.info = {"state": "unknown", "boot": "", "error": None}
        self.queue = []       # tickets that wait, oldest first
        self.running = 0      # requests sent to the service and not finished
        self.opened = 0.0     # when it began to serve
        self.fails, self.barred = 0, 0.0
        self.mute = 0         # looks in a row without an answer in time

    def ask(self, order=None, timeout=5):
        """State of the service, or its answer to an order. An unreachable service is a state too."""
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request("POST" if order else "GET", "/switch", json.dumps(order) if order else None, h)
            r = c.getresponse()
            d = json.loads(r.read())
            if not order and (r.status != 200 or d.get("contract") != 1):
                raise ValueError(f"HTTP {r.status}, not a service of this contract")
            self.mute = 0
            return d
        except (OSError, ValueError, http.client.HTTPException) as e:
            self.mute += isinstance(e, TimeoutError)
            if isinstance(e, TimeoutError) and self.mute < 4:
                return self.info  # slow is not dead: a dead one refuses the connection
            return {"state": "unreachable", "boot": "", "error": f"{type(e).__name__}: {e}"}
        finally:
            c.close()


class Ticket:
    def __init__(self, sock, model, free):
        self.sock, self.t0, self.go, self.error, self.lost = sock, time.monotonic(), False, None, False
        self.model, self.free = model, free  # free: the client named no model, it follows the one that serves


class Switch:
    def __init__(self, conf):
        self.set = {k: conf.get(k, v) for k, v in DEFAULTS.items()}
        self.models = [Model(c) for c in conf["models"]]
        self.names = {}
        for m in self.models:
            for n in [m.name, *m.aliases]:
                if n in self.names:
                    raise SystemExit(f"two models are called {n}")
                self.names[n] = m
        self.cv = threading.Condition()
        self.open = None        # the model whose requests go through
        self.since = 0.0        # when it was opened
        self.last = None        # the last one that served
        self.coming = None      # the one that is about to serve
        self.doing = "start"
        self.history = []

    # ---- requests -----------------------------------------------------------------------------------
    def resolve(self, name):
        if name is None:  # a client that does not choose does not cause a switch
            return self.open or self.coming or self.last or self.models[0]
        if not isinstance(name, str):
            raise Refused(400, "model must be a string")
        m = self.names.get(name) or self.names.get("*")
        if not m:
            raise Refused(404, f"model {name!r} not found; available: {', '.join(m.name for m in self.models)}")
        return m

    def limit(self, m):
        return self.set["inflight"] or min(2 * max(1, int(m.info.get("slots") or 1)), int(m.info.get("queue_max") or 64))

    def busy(self, m):
        """Requests in the service, those it still computes for a router that was started again included."""
        return m.running or m.info.get("running") or 0

    def asked(self, m):  # cv held
        """Since when somebody who is still there waits for m by its name; None: nobody."""
        return min((t.t0 for t in m.queue if not t.free and not left(t.sock)), default=None)

    def _follow(self, m):  # cv held
        """Requests that name no model must not bring the machines back to the model that leaves: they wait for m."""
        for x in self.models:
            for t in [t for t in x.queue if t.free and x is not m]:
                x.queue.remove(t)
                t.model = m
                m.queue.append(t)
        m.queue.sort(key=lambda t: t.t0)

    def _grant(self):  # cv held
        if self.open or self.coming:
            self._follow(self.open or self.coming)
        m = self.open
        while m and m.queue and m.running < self.limit(m):
            t = m.queue.pop(0)
            t.lost = left(t.sock)
            t.go = not t.lost
            m.running += t.go
        self.cv.notify_all()

    def admit(self, name, sock):
        """Returns the model once the request may be sent to it; done() must follow. Raises Refused; returns None when the client has left."""
        with self.cv:
            m = self.resolve(name)
            now = time.monotonic()
            if m.barred > now:
                raise Refused(503, f"model {m.name} could not be loaded ({m.info.get('error')})", m.barred - now)
            if len(m.queue) >= self.set["queue_max"]:
                raise Refused(503, f"{len(m.queue)} requests already wait for model {m.name}", 30)
            t = Ticket(sock, m, name is None)
            m.queue.append(t)
            self._grant()
            while not (t.go or t.error or t.lost):
                self.cv.wait(0.5)
                if t.go or t.error or t.lost:
                    break
                m = t.model
                # Counted again from the moment its model serves: those that waited through a switch are not all refused at its end.
                late = time.monotonic() - max(t.t0, m.opened) > self.set["max_wait_s"] and m is not self.coming
                if late or left(sock):
                    m.queue.remove(t)
                    if not late:
                        return None
                    raise Refused(503, f"model {m.name} was not available within {self.set['max_wait_s']:.0f} s (now: {self.doing}; its state: "
                                       f"{m.info['state']}{', ' + m.info['error'] if m.info.get('error') else ''})", 30)
            if t.error:
                raise t.error
            return None if t.lost else t.model

    def done(self, m):
        with self.cv:
            m.running -= 1
            self._grant()

    # ---- decisions: one thread ------------------------------------------------------------------------
    def look(self):
        for m in self.models:
            d = m.ask()
            if m.info["state"] != d["state"]:
                log(f"{m.name}: {m.info['state']} -> {d['state']}" + (f" ({d['error']})" if d.get("error") else ""))
            with self.cv:
                m.info = d

    def say(self, what):
        self.doing = what
        log(what)

    def run(self):
        while True:
            try:
                self.turn()
            except Exception as e:  # a bug here must not leave every client waiting without a word
                log(f"decision failed: {type(e).__name__}: {e}")
                time.sleep(1)

    def turn(self):
        self.look()
        active = next((m for m in self.models if m.info["state"] == "active"), None)
        if active is not self.open or self.coming:  # coming: a switch that did not end; requests for that model wait and expire like others
            with self.cv:
                if active and self.last is not active or not self.since:
                    self.since = time.monotonic()
                self.open, self.coming = active, None
                self.last = active or self.last
                if active:
                    active.fails, active.barred = 0, 0.0  # also one that loaded after it was given up
                    active.opened = active.opened or self.since
                self._grant()
            self.say(f"{active.name} serves" if active else "no model serves")
        if active:
            b = self.wanted(active)
            return self.hand_over(active, b) if b else self.pause(0.5)
        if any(m.info["state"] in ("loading", "leaving") for m in self.models):
            return self.pause(0.2)  # started again in the middle of a switch: its end tells what to do
        m = self.next()
        return self.load(m) if m else self.pause(0.2)

    def pause(self, s):
        with self.cv:
            self.cv.wait(s)

    def able(self, m):
        return m.info["state"] == "standby" and m.barred <= time.monotonic()

    def next(self):
        with self.cv:
            asked = {m: self.asked(m) for m in self.models if m.barred <= time.monotonic()}
            asked = {m: t for m, t in asked.items() if t is not None}
            ready = [m for m in asked if self.able(m)]
            if ready:
                return min(ready, key=asked.get)
        m = self.last or self.models[0]
        return m if not asked and self.able(m) else None

    def wanted(self, a):
        now = time.monotonic()
        with self.cv:
            since = {m: self.asked(m) for m in self.models if m is not a and self.able(m) and not (m.mute or a.mute)}
            w = [m for m in since if since[m] is not None]
            if not w or now - self.since < self.set["min_dwell_s"]:
                return None
            b = min(w, key=since.get)
            return b if not (self.busy(a) or a.queue) or now - since[b] > self.set["patience_s"] else None

    def hand_over(self, a, b):
        t0 = time.monotonic()
        with self.cv:
            self.open, self.coming = None, b  # requests for a wait from now on; those that run finish
            self._follow(b)
        self.say(f"{a.name} finishes {self.busy(a)} request(s), then {b.name}")
        idle = None
        while True:
            a.info = a.ask()
            b.info = b.ask()
            if a.info["state"] != "active":
                return  # it died: turn() starts from what is there
            with self.cv:
                wanted = self.asked(b) is not None
            # Every request for b may have left, and b may have ended: nothing was given up yet, turn() opens a again.
            if not wanted or b.info["state"] != "standby":
                log(f"{b.name} is {b.info['state']}, {'somebody waits' if wanted else 'nobody waits any more'} for it: {a.name} goes on")
                return
            if not self.busy(a):
                if not (a.mute or b.mute):  # mute: no answer this time, what is known of it is old
                    break
                idle = idle or time.monotonic()
                if time.monotonic() - idle > 20:
                    log(f"{a.name} and {b.name} do not answer in time: {a.name} goes on")
                    return
            self.pause(0.2)
        t1 = time.monotonic()
        a.ask({"do": "release", "boot": a.info["boot"]})  # its answer may be lost: only the state counts
        while True:
            a.info = a.ask()
            if a.info["state"] not in ("active", "leaving"):
                break
            if a.info["state"] == "active" and time.monotonic() - t1 > 10:
                log(f"{a.name} did not take the order to leave")
                return
            time.sleep(0.05)
        t2 = time.monotonic()
        if self.load(b):
            self.history = [*self.history[-19:], {"from": a.name, "to": b.name, "finish_s": round(t1 - t0, 2), "leave_s": round(t2 - t1, 2),
                                                 "load_s": round(time.monotonic() - t2, 2)}]
            log("switch", json.dumps(self.history[-1]))

    def load(self, m):
        m.info = m.ask()
        boot = m.info["boot"]
        self.coming = m
        self.say(f"{m.name} loads")
        t0 = time.monotonic()
        there = m.info["state"] == "standby"  # if not, it ended since the last look: a load that failed, the machines go to another one
        if there:
            m.ask({"do": "load", "boot": boot})
        while there:
            m.info = d = m.ask()
            t = time.monotonic() - t0
            if d["state"] == "active":
                with self.cv:
                    m.fails, self.open, self.last, self.coming, self.since = 0, m, m, None, time.monotonic()
                    m.opened = self.since
                    self._grant()
                self.say(f"{m.name} serves")
                return True
            if d["state"] == "standby" and d["boot"] == boot and t < 10 or d["state"] == "loading" and t < self.set["load_max_s"] or \
                    d["state"] == "unreachable" and t < 10:
                time.sleep(0.1)
                continue
            break
        d = m.info
        with self.cv:
            m.fails += 1
            self.coming = None
            wait = min(self.set["retry_s"] * 2 ** (m.fails - 1), 900)
            m.barred = time.monotonic() + wait
            why = d.get("error") or d["state"]
            if self.last and self.last is not m:
                self._follow(self.last)
            for x in m.queue:
                x.error = Refused(503, f"model {m.name} could not be loaded ({why})", wait)
            m.queue.clear()
            self.cv.notify_all()
        self.say(f"{m.name} could not be loaded ({why}): refused for {wait:.0f} s")
        return False

    def status(self):
        with self.cv:
            return {"serving": self.open.name if self.open else None, "doing": self.doing, "switches": self.history,
                    "models": [{"name": m.name, **{k: m.info.get(k) for k in ("state", "error")}, "waiting": len(m.queue), "running": m.running,
                                "refused_for_s": max(0, round(m.barred - time.monotonic()))} for m in self.models]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = READ_S  # between two requests of a connection, and while one is read
    switch = None

    def log_message(self, fmt, *a):
        log(self.address_string(), fmt % a)

    def _json(self, code, obj, retry=None):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if retry is not None:
            self.send_header("Retry-After", str(max(1, int(retry + .999))))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b)

    def _err(self, code, msg, retry=None):
        kind = {401: "authentication_error", 502: "unavailable", 503: "unavailable"}.get(code, "invalid_request_error")
        self._json(code, {"error": {"message": msg, "type": kind, "code": code}}, retry)

    def _auth(self):
        if not KEY or self.headers.get("Authorization", "") == "Bearer " + KEY:
            return True
        self._err(401, "invalid API key")
        return False

    def do_GET(self):
        if self.headers.get_all("Content-Length", ["0"]) != ["0"] or "Transfer-Encoding" in self.headers:
            self.close_connection = True  # a body that nobody reads would be taken for the next request
        s = self.switch
        if self.path == "/health":  # healthy while a switch goes on: the requests wait, they are not refused
            ok = any(m.info["state"] not in ("unknown", "unreachable") for m in s.models)
            return self._json(200 if ok else 503, {"status": "ok" if ok else "no service", "serving": s.open.name if s.open else None})
        if not self._auth():
            return
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": m.name, "object": "model", "owned_by": "exacta", "state": m.info["state"],
                                                                 **({"max_model_len": m.info["max_model_len"]} if m.info.get("max_model_len") else {})}
                                                                for m in s.models]})
        if self.path == "/switch":
            return self._json(200, s.status())
        self._err(404, "not found")

    def _discard(self, n):
        """Reads the start of a body that is refused, and keeps nothing: closing on unread bytes would reset the connection before
        the client has read why."""
        n, end = min(n, 1 << 20), time.monotonic() + 3
        try:
            while n > 0 and time.monotonic() < end:
                self.connection.settimeout(1)
                b = self.rfile.read1(min(n, 65536))
                if not b:
                    break
                n -= len(b)
        except TimeoutError:
            pass
        self.connection.settimeout(READ_S)

    def do_POST(self):
        # What is refused here is refused before the body is read: nobody without the key makes this program keep anything.
        close, self.close_connection = self.close_connection, True
        length = self.headers.get("Content-Length", "")
        good = length.isascii() and length.isdigit() and len(length) < 20 and "Transfer-Encoding" not in self.headers and \
            len(self.headers.get_all("Content-Length")) == 1
        known = self.path in ("/v1/chat/completions", "/v1/completions")
        if KEY and self.headers.get("Authorization", "") != "Bearer " + KEY or not known or not good or int(length) > BODY_MAX:
            self._discard(int(length) if good else 0)
            if not self._auth():
                return
            if not known:
                return self._err(404, "not found")
            if not good:
                return self._err(400 if length else 411, "a Content-Length is needed")
            return self._err(413, f"the request has {length} bytes, {BODY_MAX} at most")
        raw = self.rfile.read(int(length))
        if len(raw) < int(length):
            return
        self.close_connection = close
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._err(400, "the request body must be a JSON object")
        try:
            m = self.switch.admit(body.get("model"), self.connection)
            if not m:
                self.close_connection = True
                return
        except Refused as e:
            return self._err(e.code, str(e), e.retry)
        try:
            self._forward(m, raw)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        finally:
            self.switch.done(m)

    def _forward(self, m, raw):
        up = http.client.HTTPConnection(m.host, m.port, timeout=10)
        over, lost = threading.Event(), threading.Event()

        def watch(sock):
            """An answer that is not streamed writes nothing for minutes: the client is looked at here. The service sees this
            connection close, and cancels the generation."""
            while not over.wait(0.5):
                if left(self.connection):
                    lost.set()
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return
        guard = None
        try:
            try:
                up.connect()
                up.sock.settimeout(None)  # no limit on an answer: a silent engine is ended by its own service, which closes this
                guard = threading.Thread(target=watch, args=(up.sock,), daemon=True)
                guard.start()
                h = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept")}
                up.request("POST", self.path, raw, h)
                r = up.getresponse()
            except (OSError, http.client.HTTPException) as e:
                if lost.is_set():
                    self.close_connection = True
                    return log(f"{m.name}: the client went away")
                return self._err(502, f"model {m.name} stopped before it answered ({type(e).__name__}); the request was not sent again")
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("connection", "transfer-encoding", "date", "server", "keep-alive"):
                    self.send_header(k, v)
            size, events = r.getheader("Content-Length"), (r.getheader("Content-Type") or "").startswith("text/event-stream")
            if size is None:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            got, tail, ended = 0, b"\n", False
            try:
                while True:
                    b = r.read1(65536)
                    if not b:
                        break
                    got += len(b)
                    # A line of the service, never a text of the model: a line feed inside JSON is written as two characters.
                    seen = tail + b
                    ended = ended or b"\ndata: [DONE]" in seen or b'\ndata: {"error"' in seen
                    tail = seen[-64:]
                    try:
                        self.wfile.write(b)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):  # the service is told below, which cancels the generation
                        self.close_connection = True
                        return
            except (OSError, http.client.HTTPException):
                self.close_connection = True
            if lost.is_set():
                self.close_connection = True
                return
            if size is not None and got < int(size):
                self.close_connection = True  # cut short: the client sees fewer bytes than announced
            if events and not (ended and tail.endswith(b"\n\n")):  # the last event is whole
                self.wfile.write(b"\n\ndata: " + json.dumps({"error": {"message": f"model {m.name} stopped during the answer", "type": "unavailable"}}).encode() + b"\n\n")
        finally:
            over.set()
            if guard:
                guard.join()  # it must not touch a connection that is closed, or a later request of this client
            up.close()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as f:
        conf = json.load(f)
    unknown = set(conf) - set(DEFAULTS) - {"models"}
    if unknown or not conf.get("models"):
        raise SystemExit(f"{sys.argv[1]}: " + (f"unknown settings {sorted(unknown)}" if unknown else "no models"))
    s = Handler.switch = Switch(conf)
    host, port = os.environ.get("QE_HOST", "127.0.0.1"), int(os.environ.get("QE_PORT", "8000"))
    ThreadingHTTPServer.request_queue_size = 256
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # as process 1 of a container it would be ignored without this
    threading.Thread(target=s.run, daemon=True).start()
    log(f"listening on {host}:{port}, models: {', '.join(m.name for m in s.models)}, {json.dumps(s.set)}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
