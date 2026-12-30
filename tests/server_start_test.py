#!/usr/bin/env python3
"""QE_COMMON_START (server/exacta_server.py): the part that several prompts begin with is read once, as a request of its own, and never when nobody gains from it.

  python3 tests/server_start_test.py [path of exacta_server.py] [--mutants]

Real server process, false engine and false tokenizer (server_stop_test.py): no model, no GPU, Linux. The false engine reads the prompts one after the other and keeps states
as the real one does: one for each prompt, at the last multiple of 1,024 below its last token, found again by the tokens before it and the next one, the oldest dropped first.
--mutants: the same test on servers with one mistake each; every one of them must fail. --mutants=WORDS: only those whose name has these words."""
import array
import ast
import collections
import hashlib
import http.client
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

MUTANTS = next((a[10:] or " " for a in sys.argv if a.startswith("--mutants")), None)
sys.argv = [a for a in sys.argv if not a.startswith("--mutants")]
sys.path.insert(0, str(Path(__file__).parent))
import server_stop_test as base

base.ENGINE = r'''#!/usr/bin/env python3
import os, sys, time
D = os.path.dirname(os.path.abspath(__file__)); log = open(D + "/seen", "a", buffering=1); pool = {}; most, longest = int(os.environ.get("POOL", 32)), int(os.environ.get("LONGEST", 14336))
print("NCCL version 2.31.2+cuda13.3\nREADY 100000", os.environ["QE_SLOTS"], flush=True)   # NCCL writes that line of its own on rank 0
for l in sys.stdin:
    w = l.split()
    if w[0] != "GEN": continue
    r, n, ids = w[1], int(w[2]), tuple(map(int, w[9:]))
    if not ids or len(ids) != int(w[8]) or max(ids) > 200000: print("ERR", r, "bad prompt", flush=True); continue
    time.sleep(float(os.environ.get("SLOW", 0)))
    best = None
    for t in pool:
        if len(ids) > len(t) - 1 and ids[:len(t)] == t and (best is None or len(t) > len(best)): best = t
    has = len(best) - 1 if best else 0
    if best: pool[best] = pool.pop(best)
    b = (len(ids) - 1) // 1024 * 1024
    if 0 < b <= longest:
        t = ids[:b + 1]; pool.pop(t, None); pool[t] = 1
        if len(pool) > most: del pool[next(iter(pool))]
    log.write("%s %d %d %d %d\n" % (r, n, len(ids), has, ids[-1]))
    for i in range(n): print("TOK", r, 100 + i, flush=True)
    print("END", r, "length", n, len(ids), 1.0, 1.0, has, flush=True)
'''
check = base.check


def text(seed, n):
    """n tokens of their own for each seed"""
    return [1000 + (seed * 7919 + i * 31) % 90000 for i in range(n)]


class Run(base.Service):
    def __init__(self, **env):
        slots = env.pop("QE_SLOTS", 8)
        base.ENV.clear()
        base.ENV.update({k: str(v) for k, v in env.items()})
        try:
            super().__init__(slots=slots)
        except SystemExit as e:
            check("the server is ready, whatever a library of the engine writes before READY", False, str(e)[-300:])
            sys.exit(1)
        base.ENV.clear()
        self.n = 0

    def ask(self, ids):
        """cached tokens that the client is told, and the lines (kind, tokens allowed, tokens, found) that the engine has had since the last call"""
        try:
            r = self.call(2, prompt=ids)
        except (OSError, http.client.HTTPException) as e:  # the server is gone
            return repr(e)[:80], []
        cached = r[1]["usage"]["prompt_tokens_details"]["cached_tokens"] if r[0] == 200 and r[1]["choices"][0]["token_ids"] == [100, 101] else r
        return cached, self.lines()

    def lines(self):
        a = [l.split() for l in (self.d / "seen").read_text().splitlines()] if (self.d / "seen").exists() else []
        new, self.n = a[self.n:], len(a)
        return [("start" if l[0].startswith("start-") else "own", *map(int, l[1:4])) for l in new]


def case(name, env, asks, want):
    s = Run(**env)
    try:
        got = [s.ask(a) for a in asks]
    finally:
        s.close()
    check(name, got == want, "\n       " + "\n       ".join(f"{i}: {g}   wanted {w}" for i, (g, w) in enumerate(zip(got, want)) if g != w)[:900])


def main():
    on, C = dict(QE_COMMON_START=2048), text(1, 8000)
    own = lambda n, has, m=2: ("own", m, n, has)
    group = [C + text(10 + i, 700 + 300 * i) for i in range(5)]
    alone = [(0, [own(len(g), 0)]) for g in group]
    case("off: every prompt of a group is read whole", {}, group, alone)
    case("a group: its beginning goes once, before the second one, and all go on from there", on, group,
         [alone[0], (7168, [("start", 1, 7168 + 129, 0), own(len(group[1]), 7168)])] + [(7168, [own(len(g), 7168)]) for g in group[2:]])
    talk = [C + text(20, 700)]
    for i in range(4): talk.append(talk[-1] + text(30 + i, 900 + 700 * i))
    b = lambda p: (len(p) - 1) // 1024 * 1024
    turns = [(0, [own(len(talk[0]), 0)])] + [(b(p), [own(len(q), b(p))]) for p, q in zip(talk, talk[1:])]
    case("one conversation, five turns: nothing is added", on, talk, turns)
    case("its states were dropped: nothing is added either", dict(on, POOL=1), [x for t in talk[:4] for x in (t, text(99, 3000))],
         [y for t in talk[:4] for y in ((0, [own(len(t), 0)]), (0, [own(3000, 0)]))])
    lens = [len(t) for t in talk]; short = dict(on, QE_PREFIX_LEN=4096, LONGEST=4096)
    case("one conversation longer than the states that are kept: its second turn asks for the longest one, once, and all go on from there", short, talk,
         [(0, [own(lens[0], 0)]), (4096, [("start", 1, 4096 + 129, 0), own(lens[1], 4096)])] + [(4096, [own(n, 4096)]) for n in lens[2:]])
    long = [C + text(3, 100)] + [C + text(40 + i, 2000) for i in range(3)]
    case("a group whose first prompt ends with the beginning, longer than the states that are kept: the second one asks", short, long,
         [(0, [own(8100, 0)]), (4096, [("start", 1, 4096 + 129, 0), own(10000, 4096)]), (4096, [own(10000, 4096)]), (4096, [own(10000, 4096)])])
    L = text(2, 16000); full = [L + text(110 + i, 100 + i) for i in range(4)]
    case("a group whose prompts all end behind the longest state, in the same 1,024 tokens: the second one asks", on, full,
         [(0, [own(16100, 0)]), (14336, [("start", 1, 14336 + 129, 0), own(16101, 14336)]), (14336, [own(16102, 14336)]), (14336, [own(16103, 14336)])])
    near = L[:13000]; few = [near] + [L + text(110 + i, 12) for i in range(3)]   # its state is 2,048 tokens behind the longest one: enough for a group, too little for one conversation
    case("a group with four words of their own and the eight marks behind them: the second one asks, for 2,048 tokens", on, few,
         [(0, [own(13000, 0)]), (12288, [own(16012, 12288)]), (14336, [("start", 1, 14336 + 129, 12288), own(16012, 14336)]), (14336, [own(16012, 14336)])])
    slow = [near, L + text(120, 50)]
    for i in range(4): slow.append(slow[-1][:-8] + text(130 + i, 108))
    case("a conversation that grows slowly there, its last eight tokens written otherwise each time: nothing is added for 2,048 tokens", on, slow,
         [(0, [own(13000, 0)])] + [(12288, [own(16050 + 100 * i, 12288)]) for i in range(5)])
    same = L + text(140, 100); ask14 = lambda n: (14336, [("start", 1, 14336 + 129, 0), own(n, 14336)])
    case("a long prompt sent again: the second time asks, the third goes on from there", on, [same] * 3, [(0, [own(16100, 0)]), ask14(16100), (14336, [own(16100, 14336)])])
    case("a long prompt and its branches: the first branch asks", on, [same] + [same + text(141 + i, 1500 + i) for i in range(3)],
         [(0, [own(16100, 0)]), ask14(17600), (14336, [own(17601, 14336)]), (14336, [own(17602, 14336)])])
    many = [C + text(100 + i, 1500 + i) for i in range(7)]
    case("an engine that keeps shorter states than the server believes: three beginnings are asked for in vain, then there is a pause", dict(on, LONGEST=4096), many,
         [(0, [own(9500, 0)])] + [(0, [("start", 1, 7168 + 129, 0), own(9500 + i, 0)]) for i in (1, 2, 3)] + [(0, [own(9500 + i, 0)]) for i in (4, 5, 6)])
    D = text(4, 3000); two = [D + text(150 + i, 2000) for i in range(2)]; ask = lambda n, k, has: (has, [("start", 1, k + 129, 0), own(n, has)])
    case("one that serves in between: the count starts again", dict(on, LONGEST=4096), many[:3] + two + many[3:],
         [(0, [own(9500, 0)]), ask(9501, 7168, 0), ask(9502, 7168, 0), (0, [own(5000, 0)]), ask(5000, 2048, 2048), ask(9503, 7168, 0), ask(9504, 7168, 0), ask(9505, 7168, 0), (0, [own(9506, 0)])])
    bare = [C[:3000] + text(5, 8)] + [C[:3000] + text(6 + i, 2000) for i in range(3)]
    case("the instructions alone first; their state serves, is dropped, and is asked for again", dict(on, POOL=1), bare,
         [(0, [own(3008, 0)]), (2048, [own(5000, 2048)]), (0, [own(5000, 0)]), ask(5000, 2048, 2048)])
    twice = [C + text(3, 100), text(99, 3000), C + text(3, 100), C + text(6, 2000)]
    case("a prompt read again because its state was dropped: the state is back, another agent goes on from it", dict(on, POOL=1), twice,
         [(0, [own(8100, 0)]), (0, [own(3000, 0)]), (0, [own(8100, 0)]), (7168, [own(10000, 7168)])])
    again = [talk[1], text(99, 3000), talk[1], talk[2]]
    case("a prompt read again because its state was dropped, then its next turn: nothing is added", dict(on, POOL=1), again,
         [(0, [own(len(talk[1]), 0)]), (0, [own(3000, 0)]), (0, [own(len(talk[1]), 0)]), (b(talk[1]), [own(len(talk[2]), b(talk[1]))])])
    ways = [talk[1], text(99, 3000), talk[1] + text(35, 1500), talk[1] + text(36, 1600)]
    case("a prompt whose state was dropped, and two ways to go on from it: they have it in common, the second one asks", dict(on, POOL=1), ways,
         [(0, [own(len(w), 0)]) for w in ways[:3]] + [(9216, [("start", 1, 9216 + 129, 0), own(len(ways[3]), 9216)])])
    case("the same prompt three times: nothing is added", on, [talk[1]] * 3, [(0, [own(len(talk[1]), 0)])] + [(b(talk[1]), [own(len(talk[1]), b(talk[1]))])] * 2)
    case("a beginning shorter than asked: nothing is added", on, [C[:2000] + text(40 + i, 3000) for i in range(3)], [(0, [own(5000, 0)])] * 3)
    case("the same for a number between two multiples", dict(QE_COMMON_START=1500), [C[:2000] + text(40 + i, 3000) for i in range(3)], [(0, [own(5000, 0)])] * 3)
    case("the engine is slow, not silent: 0.7 s for the beginning, 0.7 s for the prompt, a limit of 1 s", dict(on, SLOW=.7, QE_STALL_SECONDS=1), group[:2],
         [alone[0], (7168, [("start", 1, 7168 + 129, 0), own(len(group[1]), 7168)])])
    x = [C[:2048] + text(50 + i, 3000) for i in range(3)]
    case("common tokens that end on a multiple of 1,024: a state also needs the next one, so 1,024 of them", dict(QE_COMMON_START=1024), x,
         [(0, [own(5048, 0)]), (1024, [("start", 1, 1024 + 129, 0), own(5048, 1024)]), (1024, [own(5048, 1024)])])
    y = [C[:2049] + text(50 + i, 3000) for i in range(3)]
    case("one token more: 2,048", on, y, [(0, [own(5049, 0)]), (2048, [("start", 1, 2048 + 129, 0), own(5049, 2048)]), (2048, [own(5049, 2048)])])
    case("the engine keeps shorter states: the beginning stops there", dict(on, QE_PREFIX_LEN=4096, LONGEST=4096), group[:3],
         [alone[0], (4096, [("start", 1, 4096 + 129, 0), own(len(group[1]), 4096)]), (4096, [own(len(group[2]), 4096)])])
    inner = [C[:4000] + text(60 + i, 5000) for i in range(2)] + [C[:4000] + text(70, 6000) + text(80 + i, 2000) for i in range(3)] + [C[:4000] + text(66, 5000)]
    case("a group inside a group: each beginning once, and the shorter one is still there after", on, inner,
         [(0, [own(9000, 0)]), (3072, [("start", 1, 3072 + 129, 0), own(9000, 3072)]), (3072, [own(12000, 3072)]),
          (9216, [("start", 1, 9216 + 129, 3072), own(12000, 9216)]), (9216, [own(12000, 9216)]), (3072, [own(9000, 3072)])])
    lost = group[:3] + [text(90 + i, 2500) for i in range(2)] + group[3:] + [C + text(77, 5000)]
    case("the state of the beginning was dropped: one answer says so, the next prompt brings it back", dict(on, POOL=2), lost,
         [alone[0], (7168, [("start", 1, 7297, 0), own(len(group[1]), 7168)]), (7168, [own(len(group[2]), 7168)]), (0, [own(2500, 0)]), (0, [own(2500, 0)]),
          (0, [own(len(group[3]), 0)]), (7168, [("start", 1, 7297, 0), own(len(group[4]), 7168)]), (7168, [own(13000, 7168)])])
    small, other = dict(on, QE_PREFIX_ENTRIES=4, POOL=4), lambda i: text(90 + i, 2500)
    first, read = [alone[0], (7168, [("start", 1, 7297, 0), own(len(group[1]), 7168)])], (0, [own(2500, 0)])
    case("a group comes back after as many states as the engine keeps: its first prompt asks again, no other one reads the beginning", small, group[:2] + [other(i) for i in range(3)] + group[2:4], first + [read] * 3 + [(7168, [("start", 1, 7297, 0), own(len(group[2]), 7168)]), (7168, [own(len(group[3]), 7168)])])
    case("the same, one state less in between: nothing is added", small, group[:2] + [other(i) for i in range(2)] + group[2:4], first + [read] * 2 + [(7168, [own(len(g), 7168)]) for g in group[2:4]])
    case("a group in which each prompt leaves its state, as many as the engine keeps and more: a use of the beginning counts, it goes once", small, [C + text(300 + i, 1500 + i) for i in range(9)],
         [(0, [own(9500, 0)]), (7168, [("start", 1, 7297, 0), own(9501, 7168)])] + [(7168, [own(9500 + i, 7168)]) for i in range(2, 9)])
    case("the engine still had it (it keeps more than the server was told): the few tokens behind it are read, no more", dict(small, POOL=32), group[:2] + [other(i) for i in range(4)] + group[2:3], first + [read] * 4 + [(7168, [("start", 1, 7297, 7168), own(len(group[2]), 7168)])])
    small32 = dict(QE_COMMON_START=1024); far = [text(500 + i, 2500) for i in range(32)]; P = lambda i: C + text(600 + i, 1500); start = lambda n, has=0: ("start", 1, n + 129, has); two = [P(2), P(3)]
    begun = [(0, [own(9500, 0)]), (7168, [start(7168), own(9500, 7168)])]; none = (0, [own(2500, 0)]); E = C + text(7, 2000); nested = [E + text(610 + i, 2000) for i in range(2)]
    case("a group inside a group: the shorter beginning grows old from its own last use", small32, two + nested + far[:30] + [P(7)],
         begun + [(7168, [own(12000, 7168)]), (9216, [start(9216, 7168), own(12000, 9216)])] + [none] * 30 + [(7168, [start(7168), own(9500, 7168)])])
    case("a beginning used half way is not old: nothing is added", small32, two + far[:20] + [P(4)] + far[20:] + [text(640 + i, 2500) for i in range(8)] + [P(5)],
         begun + [none] * 20 + [(7168, [own(9500, 7168)])] + [none] * 20 + [(7168, [own(9500, 7168)])])
    case("one prompt sent 32 times is one state: nothing is added", small32, two + [far[0]] * 32 + [P(4)] + [far[0]] * 32 + [P(5)], begun + [none] + [(2048, [own(2500, 2048)])] * 31 + [(7168, [own(9500, 7168)])] + [(2048, [own(2500, 2048)])] * 32 + [(7168, [own(9500, 7168)])])
    case("a short question brings the beginning back: nothing is added after it", small32, two + far + [C + text(8, 100), P(4)], begun + [none] * 32 + [(0, [own(8100, 0)]), (7168, [own(9500, 7168)])])
    deep = [L + text(160, 60)]; deep.append(deep[0] + text(161, 40)); deep.append(deep[1] + text(162, 40))
    case("a conversation longer than the states that are kept, alone after as many states as the engine keeps: as before, one turn asks and the next one does not", small32, deep[:2] + far + deep[2:],
         [(0, [own(16060, 0)]), (14336, [start(14336), own(16100, 14336)])] + [none] * 32 + [(0, [own(16140, 0)])])
    turns4 = [text(700, 2500)]
    for i in range(6): turns4.append(turns4[-1] + text(701 + i, 1100))
    case("a conversation of seven turns has one state, not seven: the beginning is still there", dict(small, POOL=32), group[:2] + turns4 + group[2:3],
         first + [(0, [own(2500, 0)])] + [(b(p), [own(len(q), b(p))]) for p, q in zip(turns4, turns4[1:])] + [(7168, [own(len(group[2]), 7168)])])
    case("a conversation that comes back after as many states as the engine keeps: nothing is added", small, [talk[1]] + [other(i) for i in range(4)] + [talk[2]], [(0, [own(len(talk[1]), 0)])] + [read] * 4 + [(0, [own(len(talk[2]), 0)])])
    case("a short question behind the instructions leaves a state that the others find: nothing is added", on, [C + text(3, 100), C + text(4, 2000), C + text(5, 2000)],
         [(0, [own(8100, 0)]), (7168, [own(10000, 7168)]), (7168, [own(10000, 7168)])])
    case("the same, behind a longer one: it leaves that state itself, nothing is added", on, [C + text(3, 3000), C + text(4, 100), C + text(5, 2000)],
         [(0, [own(11000, 0)]), (0, [own(8100, 0)]), (7168, [own(10000, 7168)])])
    case("the engine keeps no states: nothing is added", dict(on, QE_PREFIX_ENTRIES=0, POOL=0), group[:3], alone[:3])
    s = Run(**on, SLOW=.04)   # the first answers are not there when the last ones of the eight places are written
    try:
        got = [s.call(2, prompt=p)[0] for p in ([5, 1 << 40] * 1000, [5, 300000] * 1000, [], [5])]
        check("prompts that the engine refuses: an error for them, and the server goes on", got == [400, 400, 400, 200] or got == [400, 400, 200, 200], str(got))
        s.lines(); waits = [s.later(2, prompt=C + text(200 + i, 1500 + i)) for i in range(24)]; back = [w() for w in waits]; l = s.lines()
        check("24 at once: all are answered, the beginning goes once, 22 of them go on from it",
              all(r[0] == 200 and r[1]["choices"][0]["token_ids"] == [100, 101] for r in back) and len(l) == 25 and [x[0] for x in l].count("start") == 1 and sum(x[0] == "own" and x[3] == 7168 for x in l) == 23, str(l)[:900])
    finally:
        s.close()
    s = Run(**on, SLOW=.5, QE_SLOTS=1)
    try:
        turn = [L + text(150, 100)]
        for i in range(2): turn.append(turn[-1] + text(151 + i, 500))
        s.ask(turn[0]); waits = []
        for p in (text(98, 50), turn[1], text(97, 50)): waits.append(s.later(2, prompt=p)); time.sleep(.12)   # the second turn is written while the last one waits
        back = [w()[0] for w in waits]; crowd = s.lines(); alone = s.ask(turn[2])
        check("a long conversation while others wait for a place: nothing is added; once they are gone it asks", back == [200] * 3 and crowd == [own(50, 0), own(16600, 0), own(50, 0)] and alone == ask14(17100), str((back, crowd, alone)))
    finally:
        s.close()
    now = [1000.0]; new = lambda: scope["Starts"](2048, 14336)   # the class alone, with a clock of its own: what a request learns once another one has gone by
    scope = dict(array=array, collections=collections, hashlib=hashlib, threading=threading, time=types.SimpleNamespace(monotonic=lambda: now[0]))
    exec(compile(ast.Module([x for x in ast.parse(Path(base.SERVER).read_text(encoding="utf-8")).body if isinstance(x, ast.ClassDef) and x.name == "Starts"], []), base.SERVER, "exec"), scope)
    P = [C + text(400 + i, 1500 + i) for i in range(12)]
    s = new(); plans = [s.first(*s.keys(p)) for p in P[:4]]; k = [s.keys(p)[0] for p in P]   # the second one asks; the third and the fourth start from what it had made
    s.told(k[1], plans[1], 7168); s.told(k[2], plans[2], 0)   # it was dropped, the third one says so first
    again = s.first(*s.keys(P[4])); s.told(k[3], plans[3], 0); after = s.first(*s.keys(P[5]))   # asked for again; then the fourth one, written before, says the same
    check("two answers that miss the same beginning, another prompt between them: it is asked for once", [p[0] for p in plans] == [0, 7297, 0, 0] and again[0] == 7297 and after[:2] == (0, 7), str((plans, again, after)))
    s = new(); plans = [s.first(*s.keys(p)) for p in P[:4]]; s.told(k[1], plans[1], 7168); s.told(k[3], plans[3], 0)   # the fourth one says that it was dropped; the third one, that had found it before, says so after
    s.told(k[2], plans[2], 7168); again = s.first(*s.keys(P[4]))
    check("an answer that had found the beginning ends after one that no longer had: it is asked for again", [p[0] for p in plans] == [0, 7297, 0, 0] and again[0] == 7297, str((plans, again)))
    s = scope["Starts"](2048, 14336, 2); plans = [s.first(*s.keys(p)) for p in P[:3] + [text(420 + i, 2500) for i in range(2)]]   # two states kept: the two others have made the beginning fall out
    s.told(k[2], plans[2], 7168); again = s.first(*s.keys(P[4]))   # the third one had found it, and says so only now
    check("an answer that had found the beginning ends after it has fallen out: it is asked for again", [p[0] for p in plans] == [0, 7297, 0, 0, 0] and again[0] == 7297, str((plans, again)))
    s = new(); s.MOST = 20
    for i in range(12): s.first(*s.keys(P[i]))
    check("no more beginnings are remembered than allowed", len(s.held) == 20, str(len(s.held)))
    s = new(); s.first(*s.keys(P[0])); got = []
    for p in P[1:4]: q = s.first(*s.keys(p)); got.append((q[0], s.told(s.keys(p)[0], q, 0)))
    now[0] += s.PAUSE - 1; early = s.first(*s.keys(P[4])); s.told(k[4], early, 0); now[0] += 2; late = s.first(*s.keys(P[5]))
    check("three beginnings in vain: a pause of ten minutes, then they are asked for again", got == [(7297, False), (7297, False), (7297, True)] and early[0] == 0 and late[0] == 7297 and s.PAUSE == 600, str((got, early, late)))
    for v in ("7", "-1", "2k"):
        r = subprocess.run([sys.executable, base.SERVER], env={**os.environ, "QE_MODEL_DIR": "x", "QE_COMMON_START": v, "PYTHONPATH": LIB}, capture_output=True, text=True)
        check(f"QE_COMMON_START={v}: refused at start", r.returncode == 1 and "QE_COMMON_START" in r.stderr, r.stderr[-200:])
    print("FAILED: %d" % base.failures if base.failures else "ALL OK")
    sys.exit(bool(base.failures))


BAD = {"the reading of a beginning counts as silence": ("                    self.behind = True  # a prompt also", "                    pass  # a prompt also"),
       "the end of a beginning is not looked at": ('''            if self.behind and kind in ("TOK", "END"):''', '''            if self.behind and kind in ("TOK", "END") and not rid.startswith("start-"):'''),
       "shorter beginnings than asked": ("-(-least // self.UNIT)", "least // self.UNIT"),
       "a beginning is never missing": ("if x and x[3]:  #", "if False:  #"),
       "one state less": ("while len(self.table) > self.room:", "while len(self.table) >= self.room:"),
       "one state more": ("while len(self.table) > self.room:", "while len(self.table) > self.room + 1:"),
       "any state can be missing": ("if x and x[3]:  #", "if x:  #"),
       "a late answer brings back what has fallen out": ("x[1], self.number, True", "x[1], x[2], True"),
       "remembers without a limit": ("while len(self.held) > self.MOST:", "while False:"),
       "a use does not count": ("                self.use(keys[has - 1])\n", "                pass\n"),
       "the order of use is not kept": ("            self.table.move_to_end(d)\n", ""),
       "a beginning made again does not count": ("shared or group and k == common", "group and k == common"),
       "a conversation outgrows a beginning": (" and not now[has - 1][3]:", ":"),
       "an outgrown state keeps its place": ("                    self.table.pop(keys[has - 1], None)", "                    pass"),
       "a long conversation is taken for a group": ("and not crowded, False  #", "and not crowded, True  #"),
       "asks for a prompt that only goes on": ("common = min(seen, self.longest)", "common = min(seen, self.longest); has = has if has < common else 0"),
       "asks for the whole of a prompt": ("<= common < len(keys) and", "<= common and"),
       "never told that a state is gone": ("held, by = False, number\n", "pass\n"),
       "told too much": ("and cached // self.UNIT < k <= start:", "and k <= start:"),
       "forgets the state of a prompt read again": ("and (k == cached // self.UNIT or k == len(keys) <= self.longest):", "and k == cached // self.UNIT:"),
       "one token short": ("range(4 * (self.UNIT + 1), len(b) + 1, 4 * self.UNIT)", "range(4 * self.UNIT, len(b) + 1, 4 * self.UNIT)"),
       "longer than a state": ("common = min(seen, self.longest)", "common = seen"),
       "does not remember what it has asked": ("if ask and k == common or k == len", "if k == len"),
       "asks for a conversation longer than the states": ("            if ask and now[seen - 1][1] and", "            if False and"),
       "takes a group for a conversation": ("== now[seen - 1][1]:\n", "is not None:\n"),
       "the last tokens count": ("    TAIL = 8 ", "    TAIL = 0 "),
       "too many last tokens do not count": ("    TAIL = 8 ", "    TAIL = 16 "),
       "an end is never forgotten": ("self.own(b, k) if k == len(keys) else None", "self.own(b, k) if k == len(keys) else (now[k - 1] or (0, None))[1]"),
       "never gives up": ("self.missed, self.until = 0, time.monotonic() + self.PAUSE", "self.missed = 0"),
       "gives up for good": ("time.monotonic() + self.PAUSE", "float('inf')"),
       "a conversation too long to leave a state asks for nothing": ("ask, group = has + self.AHEAD <= common and not crowded,", "ask, group = False,"),
       "asks when others wait": (" and not crowded, False  #", ", False  #"),
       "a conversation asks for little": ("    AHEAD = 4 ", "    AHEAD = 2 "),
       "a late answer undoes what was made since": ("elif by <= number and", "elif"),
       "a late answer brings back what was dropped since": ("if by <= number and (", "if True and ("),
       "no value before READY": ("        self.srpt = self.behind = False", "        pass"),
       "gives up after one that was there": ("if cached < start * self.UNIT else 0", "if cached < start * self.UNIT else self.missed"),
       "sent after its prompt": ('''            if lead:
                self.p.stdin.write(lead + "\\n")
            self.p.stdin.write(line + "\\n")''', '''            self.p.stdin.write(line + "\\n")
            if lead:
                self.p.stdin.write(lead + "\\n")''')}
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as LIB:
        os.makedirs(LIB + "/transformers")
        for n, t in base.TRANSFORMERS.items():
            Path(LIB, "transformers", n).write_text(t)
        if MUTANTS is None: main()
        src, bad = Path(base.SERVER).read_text(encoding="utf-8"), 0
        chosen = {n: x for n, x in BAD.items() if (MUTANTS or "").strip() in n}
        if not chosen: sys.exit("no mistake has these words")
        for name, (a, b) in chosen.items():
            if src.count(a) != 1: sys.exit(f"the mistake \"{name}\" cannot be planted")
            m = Path(LIB, "bad.py"); m.write_text(src.replace(a, b), encoding="utf-8")
            r = subprocess.run([sys.executable, __file__, str(m)], capture_output=True, text=True); f = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
            seen = r.returncode == 1 and f; bad += not seen; print(("seen  " if seen else "MISSED ") + name + ": " + (f[0][5:120] if f else r.stdout[-200:] + r.stderr[-200:]), flush=True)
        print("FAILED: %d mistakes not seen" % bad if bad else "ALL SEEN"); sys.exit(bool(bad))
