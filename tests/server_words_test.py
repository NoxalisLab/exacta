#!/usr/bin/env python3
"""What a streamed answer shows, and when (server/exacta_server.py): the thinking part, the answer, and the tag between them cut anywhere.

  python3 tests/server_words_test.py [path of exacta_server.py] [--before PATH of an earlier one]

Real server process, false engine and false tokenizer (server_stop_test.py): no model, no GPU, Linux. One token is one byte; the prompt says what the
engine answers and how many tokens come at once. --before: every answer, streamed or not, must hold the same characters as with the earlier server.
"""
import http.client
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

args = sys.argv[1:]
BEFORE = args.pop(args.index("--before") + 1) if "--before" in args else None
sys.argv = [sys.argv[0]] + [a for a in args if a != "--before"]
sys.path.insert(0, str(Path(__file__).parent))
import server_stop_test as base

base.ENGINE = r'''#!/usr/bin/env python3
import sys, time
print("READY 100000 8", flush=True); run = {}
for l in sys.stdin:
    w = l.split()
    if w[0] != "GEN": continue
    r, n, ids = w[1], int(w[2]), [int(x) for x in w[9:]]
    step, body = ids[0], ids[ids.index(9999) + 1:]; end = "stop" if len(body) < n else "length"; body = body[:n] + ([1] if end == "stop" else [])
    for i in range(0, len(body), step):
        print("TOK", r, *body[i:i + step], flush=True); time.sleep(.002)
    print("END", r, end, len(body), 3, 1.0, 1.0, 0, flush=True)
'''
base.TRANSFORMERS["__init__.py"] = '''
class AutoTokenizer:
    eos_token_id = 1; unk_token_id = 0
    from_pretrained = classmethod(lambda c, *a, **k: c())
    def convert_tokens_to_ids(self, t): return None
    def decode(self, ids, **k): return bytes(i - 1000 for i in ids if 1000 <= i < 1256).decode("utf-8", "replace") + ("<think>" if 9998 in ids else "")
    def encode(self, s, **k): return self.apply_chat_template([{"content": s}])
    def apply_chat_template(self, m, **k):
        step, opened, text = m[0]["content"].split("|", 2)
        return [int(step)] + [9998] * int(opened) + [9999] + [1000 + b for b in text.encode()]
'''
base.MODEL["encoding_qwen4.py"] = '''
def parse_assistant_response_ids(ids, tok):
    t = tok.decode([i for i in ids if i >= 1000])
    r, _, c = t.partition("</think>") if "</think>" in t else ("", "", t)
    c, _, call = c.partition("[CALL]")
    return {"reasoning_content": r, "content": c, "tool_calls": [{"function": {"name": "f", "arguments": {"path": call}}}] if call else []}
'''
# the engine's script is the prompt: 9998 (thinking opened by the template) must be among its last four tokens, so the script goes before it
base.TRANSFORMERS["__init__.py"] = base.TRANSFORMERS["__init__.py"].replace(
    'return [int(step)] + [9998] * int(opened) + [9999] + [1000 + b for b in text.encode()]',
    'return [int(step), 9999] + [1000 + b for b in text.encode()] + ([9998] if int(opened) else [9997])')
base.ENGINE = base.ENGINE.replace("ids[ids.index(9999) + 1:]", "ids[2:-1]")
END = "</think>"


def ask(s, text, step=1, opened=1, stream=True, n=5000, **more):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=20)
    b = dict(messages=[{"role": "user", "content": f"{step}|{opened}|{text}"}], max_tokens=n, temperature=0, stream=stream, **more)
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"X-Sent-Us": str(time.monotonic_ns() // 1000)})
    d = c.getresponse().read().decode()
    c.close()
    if not stream:
        m = json.loads(d)["choices"][0]
        return m["message"].get("reasoning_content") or "", m["message"].get("content") or "", m["finish_reason"], json.dumps(m["message"].get("tool_calls") and [x["function"] for x in m["message"]["tool_calls"]]), json.loads(d)["usage"]["completion_tokens"]
    r = a = ""
    fin, calls, seen = None, [], []
    ev = [e[6:] for e in d.split("\n\n") if e]
    assert ev.pop() == "[DONE]", ev[-1]
    for e in map(json.loads, ev):
        x = e["choices"][0]
        r += x["delta"].get("reasoning_content") or ""
        a += x["delta"].get("content") or ""
        calls += x["delta"].get("tool_calls") or []
        fin = x["finish_reason"] or fin
        if x["delta"].get("reasoning_content") or x["delta"].get("content"):
            seen.append((r, a))
    return r, a, fin, json.dumps([x["function"] for x in calls] or None), seen


def begun(t):
    return max(k for k in range(len(END)) if t.endswith(END[:k]))


THINK = ["We look at a < b, then </ and </thin air.", "é≤😀 needs four bytes: 😀", "", "<", "x</think", "<</<</t"]
CASES = [(f"thinking {i}, tokens by {s}", dict(text=t + END + "\n\nThe answer: 3 < 4 </b> é😀.", step=s)) for i, t in enumerate(THINK) for s in (1, 2, 3, 5, 7, 8, 9, 1000)]
CASES += [(f"tag cut after {k}", dict(text="abcdefgh"[:8 - k] + END + "Yes", step=8)) for k in range(9)]
CASES += [(f"ends {k} characters into the tag", dict(text="thinking" + END[:k], step=s)) for k in range(9) for s in (1, 4)]
CASES += [(f"length reached {k} characters into the tag", dict(text="thinking" + END + "Yes", n=8 + k)) for k in range(9)]
CASES += [(f"stop string {w!r}, tokens by {s}", dict(text="one two </thi three" + END + "four five", step=s, stop=[w])) for w in ("two", "three", "</think", "five", "</thi") for s in (1, 6)]
CASES += [(f"thinking opened by the answer, tokens by {s}", dict(text="<think>one < two" + END + "\nthree", step=s, opened=0)) for s in (7, 9, 1000)]
CASES += [("no thinking", dict(text="a </think b </think> c", opened=0)), ("two tags", dict(text="a" + END + "b" + END + "c"))]
TOOLS = [{"type": "function", "function": {"name": "f"}}]
CASES += [(f"tools, {len(t)} characters, tokens by {s}", dict(text="I call </th" + END + t, step=s, tools=TOOLS)) for s in (1, 5) for t in ("\n\nplain words", "\n\nHere: [CALL]a </think b", "[CALL]é😀")]


def times(name, text, want):
    """QE_HTTP_TRACE: off, not a line; on, the times of a request in their order, and whatever held the whole process."""
    base.ENV.update(QE_HTTP_TRACE=text)
    s = base.Service()
    try:
        r = ask(s, "abc" + END + "yes")
        ask(s, "abc" + END + "yes", stream=False)
        os.kill(s.p.pid, signal.SIGSTOP)
        time.sleep(.3)
        os.kill(s.p.pid, signal.SIGCONT)
        time.sleep(.2)
        log = (s.d / "log").read_text()
    finally:
        s.close()
        base.ENV.clear()
    lines = [dict(re.findall(r"(\w+)=(\d+)", x)) for x in log.split("\n") if " REQ " in x]
    held = [int(x) for x in re.findall(r"HELD from=\d+ us=(\d+)", log)]
    order = "sent conn recv ids turn pipe tok text end".split()
    if want:
        ok = len(lines) == 2 and list(lines[0]) == order and [*lines[1]] == [x for x in order if x != "text"] and all([int(v) for v in x.values()] == sorted(int(v) for v in x.values()) for x in lines)
        base.check(f"{name}: the times of each request, in their order", ok, str(lines))
        base.check(f"{name}: a hold of 0.3 s is seen", any(250_000 < h < 600_000 for h in held), str(held))
        base.check(f"{name}: what was loaded at start is left alone by the collections", int((re.findall(r"frozen=(\d+)", log) or [0])[0]) > 1000, log[-300:])
    else:
        base.check(f"{name}: not a line", not lines and not held and "WATCH" not in log, log[-300:])
    base.check(f"{name}: same answer", r[:3] == ("abc", "yes", "stop"), str(r))


def main():
    s = base.Service()
    try:
        got = {}
        for name, k in CASES:
            got[name] = ask(s, **k), ask(s, stream=False, **k)
            (r, a, fin, calls, seen), whole = got[name]
            t = k["text"].removeprefix("<think>") if not k.get("opened", 1) else k["text"]
            if k.get("stop") or "n" in k or "tools" in k or name == "no thinking":
                continue
            wr, _, wa = t.partition(END)
            if (r, a.lstrip("\n"), fin) != (wr, wa.lstrip("\n"), "stop"):
                base.check(name, False, f"{r!r} {a!r} {fin}")
        base.check(f"{len(CASES)} answers: thinking and answer whole, in their place", not base.failures)
        # held back: only what can begin the tag. After each token of one byte, all the rest has been shown
        for i, t in enumerate(THINK):
            r, a, _, _, seen = got[f"thinking {i}, tokens by 1"][0]
            whole = [t.encode()[:n].decode("utf-8", "ignore") for n in range(1, len(t.encode()) + 1)]
            want = sorted({w[:len(w) - begun(w)] for w in whole} - {""}, key=len)
            shown = [x for x, y in seen if not y]
            base.check(f"thinking {i}: shown at once, but for a beginning of the tag", [x for x in shown if x != t] == [x for x in want if x != t], f"{shown} {want}")
        first = ask(s, "Here is" + END + "x")[4][0]
        calls = next(v for k, v in got.items() if k.startswith("tools") and "a </think b" in v[0][3])
        base.check("tool call: whole, with its reason to end", calls[0][:4] == ("I call </th", "Here: ", "tool_calls", calls[1][3]) and '"f"' in calls[0][3] and calls[1][2] == "tool_calls", str(calls))
        base.check("the first token is shown by itself", first == ("H", ""), str(first))
        # the tokens counted are those whose text lies before the stop string; here one token is one byte, so é is two of them
        for w, a in (("é", "one "), ("two", "one é "), ("o", "")):
            said = {n: ask(s, text=END + "one é two", step=n, stream=False, stop=[w]) for n in (1, 2, 3, 6, 1000)}
            base.check(f"stop string {w}: the tokens before it are counted, no part of it", all(x[1] == a and x[4] == len((END + a).encode()) for x in said.values()), str(said))
        # what is not a number, or not a text to stop at, is said: the connection was dropped without a word
        for k, v in [("max_tokens", "ten"), ("max_tokens", [5]), ("max_tokens", float("inf")), ("max_completion_tokens", {"n": 5}), ("qengine", 7), ("qengine", {"drafts": "three"}), ("top_k", float("inf")), ("temperature", float("nan")), ("temperature", float("inf")), ("stream_options", 7), ("stop", 5), ("stop", [5])]:
            c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=20)
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "1|1|a"}], "max_tokens": 5, k: v}))
            try:
                got_ = c.getresponse()
                said = got_.status, json.loads(got_.read())["error"]["type"]
            except (http.client.HTTPException, OSError, KeyError) as e:
                said = repr(e)
            base.check(f"{k} = {v}: refused with a reason", said == (400, "invalid_request_error"), str(said))
        # stop strings: where they end an answer does not depend on how the engine groups its tokens, those of its end included, nor on their order
        for w in (["two"], ["three"], ["</think"], ["five"], ["e"], ["five", "four"], ["our five", "ou"], ["five", "x"]):
            k = dict(text="one two </thi three" + END + "four five", stop=w)
            said = {n: (ask(s, step=n, **k)[:3], ask(s, step=n, stream=False, **k)[:3], ask(s, step=n, stream=False, **k)[4]) for n in (1, 2, 3, 4, 5, 6, 9, 1000)}
            base.check(f"stop strings {w}: the same answer and as many tokens however they are grouped", len(set(map(repr, said.values()))) == 1 and said[1][0][2] == said[1][1][2] == "stop" and w[-1] not in "".join(said[1][0][:2]), str(said))
    finally:
        s.close()
    times("times off", "0", False)
    times("times on", "1", True)
    if BEFORE:
        base.SERVER = BEFORE
        s = base.Service()
        try:
            bad = [name for name, k in CASES for new, old in [(got[name], (ask(s, **k), ask(s, stream=False, **k)))] if new[0][:4] != old[0][:4] or new[1][:4] != old[1][:4]]
        finally:
            s.close()
        base.check(f"{len(CASES)} answers, streamed and not: the same characters as with the server of before", not bad, ", ".join(bad[:5]))
    print("ALL OK" if not base.failures else f"{base.failures} FAILED")
    return bool(base.failures)


if __name__ == "__main__":
    sys.exit(main())
