#!/usr/bin/env python3
"""A client that sends its next request as soon as an answer ends must find its place free, and there are never more than QE_MAX_QUEUE requests
(server/exacta_server.py).

  python3 tests/server_queue_test.py [path of exacta_server.py]

Real server process, false engine and false tokenizer (server_stop_test.py): no model, no GPU, Linux. The false engine also writes down how many
requests it holds when each one comes. As many clients as there are places, each on its own: a refusal is always wrong. The clients act on the last
event of a stream, on its finish_reason or on the last byte of a plain answer, without waiting for the connection to close.
"""
import json
import os
import signal
import socket
import sys
import threading
import time

sys.dont_write_bytecode = True
import server_stop_test as base

GEN = '''if w[0] == "GEN": run[w[1]] = [0, int(w[2])]'''
assert GEN in base.ENGINE
base.ENGINE = base.ENGINE.replace(GEN, GEN + '; log.write("held %d\\n" % len(run))').replace("    time.sleep(.02)\n    if os", "    time.sleep(.002)\n    if os")
# On a busy machine a thread may lose its turn right before or after a write: here it always does, for LATE_MS (for the writes with LATE_ONLY in them). The refusals of v0.2.1 are then certain, not one in a hundred.
base.TRANSFORMERS["../sitecustomize.py"] = '''
import os, socketserver, time
late, only = float(os.environ.get("LATE_MS") or 0) / 1000, os.environ.get("LATE_ONLY", "").encode()
if late:
    write = socketserver._SocketWriter.write
    def slow(self, b):
        time.sleep(late * (only in b))
        n = write(self, b)
        time.sleep(late * (only in b))
        return n
    socketserver._SocketWriter.write = slow
'''
check = base.check


def ask(port, n, stream, until, sock=None, prompt=(5, 6, 7), chat=False):
    """One request, left as soon as `until` (bytes) or the whole plain answer is there. (status, number of tokens)"""
    c = sock or socket.create_connection(("127.0.0.1", port), timeout=30)
    b = dict(max_tokens=n, temperature=0, stream=stream, return_token_ids=True)
    b.update({"messages": [{"role": "user", "content": "x"}]} if chat else {"prompt": list(prompt)})
    b = json.dumps(b).encode()
    c.sendall(b"POST /v1/%s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % (b"chat/completions" if chat else b"completions", len(b)) + b)
    data = b""
    while True:
        head, sep, rest = data.partition(b"\r\n\r\n")
        if sep:
            status = int(head.split()[1])
            size = [int(l.split(b":")[1]) for l in head.split(b"\r\n") if l.lower().startswith(b"content-length:")]
            if size and len(rest) >= size[0]:
                got = json.loads(rest)
                count = got["usage"]["completion_tokens"] if status == 200 else got["error"]["message"]
                break
            if not size and until in rest:
                count = rest.count(b'"text": "w') + rest.count(b'"content": "w')
                break
        more = c.recv(65536)
        if not more:
            status, count = 0, "closed: " + repr(data[-200:])
            break
        data += more
    if not sock:
        c.close()
    return status, count


def there(s, n):
    """Waits until n requests hold a place; gives how many do."""
    for _ in range(200):
        k = s.call(None, path="/health")[1]["waiting"]
        if k == n:
            break
        time.sleep(.03)
    return k


def chain(name, places, slots, each, late=5, **how):
    """`places` clients, `each` requests one after the other, of 2 to 8 tokens: they do not end all together."""
    base.ENV.update(QE_MAX_QUEUE=str(places), LATE_MS=str(late))
    s = base.Service(slots=slots)
    bad, good, lock = [], [], threading.Lock()
    keep = how.pop("keep", False)

    def client(k):
        n = 2 + k % 7
        sock = None
        for _ in range(each):
            try:
                sock = sock or keep and socket.create_connection(("127.0.0.1", s.port), timeout=30) or None
                r = ask(s.port, n, sock=sock, **how)
            except Exception as e:
                r = 0, repr(e)
            with lock:
                (good if r == (200, n) else bad).append(r)
        if sock:
            sock.close()
    try:
        t = [threading.Thread(target=client, args=(k,)) for k in range(places)]
        for x in t:
            x.start()
        for x in t:
            x.join()
        seen = (s.d / "seen").read_text().split("\n")
        held = max(int(l.split()[1]) for l in seen if l.startswith("held"))
        check(f"{name}: {places * each} requests, none refused", not bad and len(good) == places * each, f"{len(bad)} not answered as they should: {bad[:2]}; {len(good)} right")
        check(f"{name}: never more than {min(places, slots)} in the engine", held <= min(places, slots), str(held))
        left = there(s, 0)
        check(f"{name}: every place given back, once", left == 0, str(left))
    finally:
        s.close()
        base.ENV.clear()


def last():
    """64 places, 64 slots: 63 long answers run, and one client goes from answer to answer in the place that is left."""
    base.ENV.update(LATE_MS="5")
    s = base.Service(slots=64)
    try:
        for _ in range(63):
            s.later(10 ** 5)
        check("63 long answers run", there(s, 63) == 63)
        for how, stream in (("streams", True), ("plain", False)):
            r = [ask(s.port, 2, stream, b"data: [DONE]") for _ in range(40)]
            bad = [x for x in r if x != (200, 2)]
            check(f"63 long answers, a client in the last place, {how}: 40 requests, none refused", not bad, f"{len(bad)} not answered as they should: {bad[:2]}")
        check("the 63 were still running", s.call(None, path="/health")[1]["waiting"] == 63)
    finally:
        s.close()
        base.ENV.clear()


def full():
    """The limit itself: with four places and two slots, a fifth request is refused as long as four are there, and only then."""
    base.ENV.update(QE_MAX_QUEUE="4")
    s = base.Service(slots=2)
    try:
        (s.d / "frozen").touch()  # no answer goes on until it is removed
        run = [s.later(150, stream=k % 2 == 0) for k in range(4)]
        check("four requests hold a place", there(s, 4) == 4)
        r = [ask(s.port, 2, False, b"") for _ in range(5)]
        check("four requests there: the next ones are refused", all(x == (503, "server busy") for x in r), str(r))
        check("/health counts the four", s.call(None, path="/health")[1]["waiting"] == 4)
        (s.d / "frozen").unlink()
        a = [x() for x in run]
        check("the four are answered whole", all(x[0] == 200 for x in a) and all(len(a[k][1]["choices"][0]["token_ids"]) == 150 for k in (1, 3))
              and all(base.finishes(a[k][1]) == ["length"] for k in (0, 2)), str(a)[:200])
        r = [ask(s.port, 2, False, b"") for _ in range(5)]
        check("the four gone: the next ones are served", all(x == (200, 2) for x in r), str(r))
        # refused for their content, or left by their client: the place comes back too, and only one
        for _ in range(6):
            s.call(3, prompt=[5] * 99999)
            c = socket.create_connection(("127.0.0.1", s.port))
            b = json.dumps(dict(prompt=[5], max_tokens=10 ** 4, stream=True)).encode()
            c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
            c.recv(100)
            c.close()
        left = there(s, 0)
        check("requests without room, clients gone: every place given back, once", left == 0, str(left))
    finally:
        s.close()
        base.ENV.clear()


def told():
    """The end of the service waits for the clients that are still to be told, though they hold no place any more."""
    lost = 0
    for _ in range(3):
        base.ENV.update(LATE_MS="100", LATE_ONLY="error")
        s = base.Service(slots=64)
        try:
            run = [s.later(10 ** 5, stream=k % 2 == 0) for k in range(60)]
            here = there(s, 60)
            s.p.send_signal(signal.SIGTERM)
            for k, x in enumerate(run):
                r = x()
                lost += not (r[0] == 200 and isinstance(r[1][-1], dict) and r[1][-1].get("error", {}).get("code") == 503 if k % 2 == 0 else r[0] == 503)
        finally:
            s.close()
            base.ENV.clear()
    check("SIGTERM with 60 answers running, three times: every client is told", lost == 0 and here == 60, f"{lost} were not, {here} were running")


def main():
    done, fin = b"data: [DONE]", b'"finish_reason": "length"'
    chain("one place, stream left at [DONE]", 1, 1, 50, stream=True, until=done)
    chain("one place, plain", 1, 1, 50, stream=False, until=b"")
    chain("64 places, stream left at [DONE]", 64, 64, 12, stream=True, until=done)
    chain("64 places, stream left at its finish_reason", 64, 64, 12, stream=True, until=fin)
    chain("64 places, chat stream", 64, 64, 12, stream=True, until=done, chat=True)
    chain("64 places, plain", 64, 64, 12, stream=False, until=b"")
    chain("64 places, plain, connections kept", 64, 64, 12, stream=False, until=b"", keep=True)
    chain("64 places, 8 slots, stream", 64, 8, 12, stream=True, until=done)
    chain("64 places, 8 slots, stream, no thread held up", 64, 8, 24, late=0, stream=True, until=done)
    last()
    full()
    told()
    print("FAILED: %d" % base.failures if base.failures else "ALL OK")
    sys.exit(bool(base.failures))


if __name__ == "__main__":
    main()
