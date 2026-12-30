#!/usr/bin/env python3
"""OpenAI-compatible HTTP front for Exacta.

Starts `exacta serve` (rank 0) as a child process, tokenises requests with the model's own tokenizer
and chat template, and streams the results. Up to QE_SLOTS generations are decoded together; further
requests wait in a bounded queue (FIFO by default, HTTP 503 above QE_MAX_QUEUE).

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions
(both with "stream": true or false).

An answer that the server cannot finish (it stops, or its engine ends) is never returned as a finished one:
  - nothing sent yet: HTTP 503, "type": "unavailable"; the request can be sent again
  - stream already open: a last event {"error": {"type": "unavailable", "code": 503, ...}}, then the connection
    closes: no "finish_reason", no [DONE]
SIGTERM stops the service that way: new requests get 503, running ones are interrupted, the engine then exits.

Environment:
  Prefer EXA_* for the variables below. Explicit QE_* values win.
  QE_MODEL_DIR      checkpoint directory (required)
  QE_ENGINE         path of the exacta binary (default: exacta next to this file, then PATH)
  QE_HOST, QE_PORT  listen address (default 127.0.0.1:8000)
  QE_SERVED_NAME    model name reported by /v1/models (default: the directory name)
  QE_API_KEY        if set, requests must send "Authorization: Bearer <key>"
  QE_MAX_QUEUE      requests running or waiting before 503 (default 64)
  QE_SRPT           1 exposes the queue to rank 0 for shortest remaining prefill first (batched only)
  QE_PREEMPT_PREFILL 1 enables shortest-first interleaving and exposes the same bounded queue
  QE_DEFAULT_MAX_TOKENS  when the request gives none (default 4096)
  QE_AUTO_SEED      1 (default): a sampled request without "seed" gets a seed derived from the request; 0: random
  QE_DRAFTS         MTP drafts per step when the request gives none (default 4, the measured
                    configuration; with 1 the confidence gate of the draft chain never applies)
  QE_SLOTS          sequences decoded together (default 4 here, the measured configuration; the bare
                    engine's own default is 1). Must be the same on both ranks: the worker's
                    entrypoint applies the same default, and the ranks compare it at start-up.
  QE_PIPE_BYTES     size asked for the pipe to the engine (off by default: the kernel's 64 KiB; 1048576 is the usual
                    unprivileged maximum). Refused: half the size is tried, and so on; the size in use is logged
  QE_ANNOUNCE_MS    1..100: tell the engine about a request before tokenising it, so that an idle engine waits up
                    to that long for the rest of a burst (off by default; needs an engine that knows it)
  QE_COMMON_START   N tokens, 1024 or more: when a prompt begins like an earlier one for more than N tokens that no state kept by the
                    engine covers (the instructions and tools of a group of agents), that beginning is read once as a request
                    of its own, and every prompt that has it goes on from there. Same answers (off by default)
  QE_TOKEN_LOG      file that receives the token ids of every finished prompt and answer, one JSON line each (off by
                    default; bench only: it holds the text of the users)
  QE_HTTP_TRACE     1: one line REQ per request, with the times of its way to the engine and back (off by default; bench only)
  QE_GC_FREEZE      1: Python's full collections leave alone what was loaded at start, tokenizer included (on by default)
  QE_STANDBY        1: the engine waits, without weights, until POST /switch tells it to load (spec/switch.md; off by default).
                    A request that comes while it does not serve is refused with HTTP 503: exacta_switch.py holds them
  QE_STANDBY_LOAD_S longest load before the engine is killed (default 300)
  plus the engine's own variables (QE_WORLD, QE_RANK, QE_CTRL_HOST, QE_CTRL_PORT, QE_MAX_CONTEXT, ...)

Request parameters that would change the output and that Exacta does not implement are refused with
HTTP 400 instead of being ignored. A request may still send them with their neutral value (in brackets):
  repetition_penalty [1], presence_penalty [0], frequency_penalty [0], min_p [0], logit_bias [none or {}],
  logprobs [false], top_logprobs [0], n [1], best_of [1], response_format [none or {"type": "text"}],
  echo [false], suffix [none], min_tokens [0], ignore_eos [false], stop_token_ids [none or empty],
  use_beam_search [false], tool_choice [none or "auto"],
  guided_json / guided_regex / guided_choice / guided_grammar / structured_outputs [none]
Non-standard request fields: "qengine": {"drafts": K} (MTP drafts per step, 1..7) and
"return_token_ids": true (non-streaming replies then carry "prompt_token_ids" and "token_ids" in the
choice; after a stop string, "token_ids" and completion_tokens cover only the tokens whose text lies entirely
before it). Other unknown fields are ignored.

Sampling: temperature, top_k, top_p and seed are honoured; defaults come from the checkpoint's
generation_config.json, as in vLLM. temperature 0 is greedy decoding, bit-identical to the BF16 model's
greedy sequence (the engine's own BF16 arithmetic). Speculative decoding (MTP drafts) does not change
the output. Greedy outputs are identical with and without drafts. A sampled token is drawn from the
model's filtered distribution with a random number that depends only on (seed, position), and a draft is
accepted when it equals that token: sampled outputs follow the model's distribution exactly, and for a
given prompt, sampling parameters and seed the output is the same whatever the number of drafts
("qengine": {"drafts": K}, QE_DRAFTS, the adaptive schedule), the number of concurrent requests and the
draft head. Exception: QE_SAMPLED_DRAFTS=1 (off by default) draws the drafts from the draft head's
distribution; the output still follows the model's distribution, but a seed then no longer fixes it
across schedules.

Without "seed" in a sampled request (temperature > 0), QE_AUTO_SEED=1 (default) derives the seed from the
request itself: sha256 of the prompt token ids and of the effective temperature, top_p, top_k, max_tokens and
stop, first 63 bits. The same request therefore returns the same output, and two different requests get
different seeds. Only the seed is chosen this way: the sampling rule and the distribution of the tokens are
unchanged. QE_AUTO_SEED=0: a random seed, as before. An explicit "seed" always wins. Every reply carries the
seed used in "qengine": {"seed": N, "seed_source": "request" | "auto" | "random"} (non-streaming replies and
every streamed chunk): sending that seed back replays the output.

Sampler limits:
  - top_k above 1024 is silently treated as 1024.
  - top_p < 1 without top_k (top_k 0 or absent): only the 1024 most probable tokens are candidates. The
    nucleus is cut where their cumulated probability, relative to the whole vocabulary, reaches top_p; if
    1024 tokens do not reach it, the nucleus is truncated to those 1024.
  - with top_k and top_p together, top_p is applied to the distribution renormalised after top_k.
  - logits tied at the top_k boundary: exactly top_k tokens are kept, the lowest token ids among the
    tied ones first (no extra token is admitted for a tie).
  - temperature 0 with top_k / top_p set is plain greedy decoding.
"""
import os

# Populate the environment before reading configuration or spawning the native engine.
for _key, _value in tuple(os.environ.items()):
    if _key.startswith("EXA_"):
        os.environ.setdefault("QE_" + _key[4:], _value)

import array
import bisect
import collections
import gc
import hashlib
import importlib.util
import json
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import fcntl
except ImportError:  # not on Linux: the pipe keeps its size
    fcntl = None

from transformers import AutoTokenizer

MODEL_DIR = os.environ["QE_MODEL_DIR"]
SERVED = os.environ.get("QE_SERVED_NAME") or os.path.basename(MODEL_DIR.rstrip("/"))
API_KEY = os.environ.get("QE_API_KEY", "")
MAX_QUEUE = int(os.environ.get("QE_MAX_QUEUE", "64"))
DEFAULT_MAX = int(os.environ.get("QE_DEFAULT_MAX_TOKENS", "4096"))
DRAFTS = int(os.environ.get("QE_DRAFTS", "4"))
SLOTS_DEFAULT = "4"
STALL_S = float(os.environ.get("QE_STALL_SECONDS", "600"))  # no engine output for this long: restart
FINGERPRINT = "qengine-bf16"
TOKEN_LOG = os.environ.get("QE_TOKEN_LOG", "")
PAST_END = os.environ.get("QE_PAST_END", "0") == "1"  # bench only, read by the engine too: "ignore_eos": true is accepted
TRACE = os.environ.get("QE_HTTP_TRACE", "0") == "1"
STANDBY = os.environ.get("QE_STANDBY", "0") == "1"
if os.environ.get("QE_STANDBY", "0") not in ("0", "1"):
    sys.exit("QE_STANDBY must be 0 or 1")
LOAD_S = float(STANDBY and os.environ.get("QE_STANDBY_LOAD_S") or 300)
LEAVE_S = float(STANDBY and os.environ.get("QE_STANDBY_LEAVE_S") or 60)  # an engine told to end is killed after this long
AUTO_SEED = os.environ.get("QE_AUTO_SEED", "1") != "0"  # sampled request without "seed": seed derived from the request
COMMON_START = os.environ.get("QE_COMMON_START") or "0"
if not COMMON_START.isdecimal() or 0 < int(COMMON_START) < 1024:
    sys.exit("QE_COMMON_START must be 0, or 1024 tokens or more")


def auto_seed(prompt_ids, temp, top_p, top_k, max_new, stops):
    """Seed of a sampled request that gives none: the first 63 bits of sha256 over the prompt token ids and the
    effective sampling parameters (temperature, top_p, top_k, max_tokens, stop). The same request then gives the
    same output; any change of prompt or parameters gives another seed."""
    key = json.dumps({"prompt": list(prompt_ids), "temperature": repr(float(temp)), "top_p": repr(float(top_p)),
                      "top_k": int(top_k), "max_tokens": int(max_new), "stop": list(stops)},
                     sort_keys=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def log(*a):
    # One write per line: print() writes each word apart, and a line of another thread could fall in the middle.
    sys.stderr.write(" ".join([time.strftime("%Y-%m-%d %H:%M:%S"), "Exacta", *map(str, a)]) + "\n")
    sys.stderr.flush()


class Way:
    """QE_HTTP_TRACE=1: the times of one request, microseconds of CLOCK_MONOTONIC, the clock of t_read_us in the engine's ADMIT lines. The n-th
    `pipe` of a log is the n-th GEN that the engine reads. One line at the end of the request, nothing is written before.
    sent: header X-Sent-Us, the clock of a client on this machine. conn: connection accepted. recv: body read. ids: prompt tokenised.
    turn: its place among the waiters came. pipe: GEN line written. tok: first tokens taken by its thread. text: first words sent to the client."""
    NAMES = ("sent", "conn", "recv", "ids", "turn", "pipe", "tok", "text", "end")
    here = threading.local()  # one thread serves one connection

    @staticmethod
    def start(**at):
        Way.here.at = at

    @staticmethod
    def mark(name):
        at = getattr(Way.here, "at", None)
        if at is not None:
            at.setdefault(name, time.monotonic_ns() // 1000)

    @staticmethod
    def close(rid):
        at, Way.here.at = getattr(Way.here, "at", None), None
        if at and "pipe" in at:
            log("REQ", rid, *(f"{n}={at[n]}" for n in Way.NAMES if n in at))

    @staticmethod
    def watch():
        """Whatever holds the whole process is written too: each full collection of Python, and each time a thread that sleeps 5 ms wakes 50 ms late.
        faults: pages read back from the disk meanwhile. swapped: KiB of this process that are on the disk now."""
        t = [0, 0]

        def faults():
            with open("/proc/self/stat") as f:
                return int(f.read().rsplit(")", 1)[1].split()[9])

        def swapped():
            with open("/proc/self/status") as f:
                return next((x.split()[1] for x in f if x.startswith("VmSwap:")), "?")

        def collected(phase, info):
            if phase == "start":
                t[:] = time.monotonic_ns(), faults() if info["generation"] == 2 else 0
            elif info["generation"] == 2:
                full.append((t[0] // 1000, (time.monotonic_ns() - t[0]) // 1000, faults() - t[1]))

        def beat():
            last, was = time.monotonic_ns(), faults()
            log(f"WATCH faults={was} swapped={swapped()} frozen={gc.get_freeze_count()}")
            while True:
                time.sleep(.005)
                now = time.monotonic_ns()
                if now - last > 55_000_000:
                    f = faults()
                    log(f"HELD from={last // 1000} us={(now - last) // 1000} faults={f - was} swapped={swapped()}")
                    was = f
                while full:
                    log("COLLECTED from=%d us=%d faults=%d" % full.pop(0))
                last = time.monotonic_ns()

        full = []
        gc.callbacks.append(collected)
        threading.Thread(target=beat, daemon=True).start()


# tokenization_qwen4.py imports xgrammar inside init_xgrammar() (grammar-constrained decoding, which
# Exacta does not use). transformers scans every import statement of remote code and refuses to load
# it when a module is missing, and xgrammar would pull in torch (+5 GB). Tolerate that one module only.
import transformers.dynamic_module_utils as _dmu

_check_imports = _dmu.check_imports


def _check_imports_optional(filename):
    try:
        return _check_imports(filename)
    except ImportError as e:
        missing = str(e).split("environment:", 1)[-1].split(". Run", 1)[0].replace(",", " ").split()
        if missing == ["xgrammar"]:
            return _dmu.get_relative_imports(filename)
        raise


_dmu.check_imports = _check_imports_optional
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
gen_cfg = {}
try:
    gen_cfg = json.load(open(os.path.join(MODEL_DIR, "generation_config.json")))
except OSError:
    pass
eos = gen_cfg.get("eos_token_id", tok.eos_token_id)
DEF_TEMP = float(gen_cfg.get("temperature", 1.0)) if gen_cfg.get("do_sample", True) else 0.0
DEF_TOPK = int(gen_cfg.get("top_k", 0) or 0)
DEF_TOPP = float(gen_cfg.get("top_p", 1.0) or 1.0)
STOP_IDS = set(eos if isinstance(eos, list) else [eos])
THINK_END = "</think>"

# The checkpoint ships its own output parser (reasoning, content, tool calls).
_enc_path = os.path.join(MODEL_DIR, "encoding_qwen4.py")
parse_ids = None
if os.path.exists(_enc_path):
    _spec = importlib.util.spec_from_file_location("encoding_qwen4", _enc_path)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["encoding_qwen4"] = _mod  # its @dataclass definitions look the module up there
    _spec.loader.exec_module(_mod)
    parse_ids = getattr(_mod, "parse_assistant_response_ids", None)


def _single_id(t):
    v = tok.convert_tokens_to_ids(t)
    return v if isinstance(v, int) and v != tok.unk_token_id else None


THINK_O_ID, THINK_C_ID, IM_START_ID = _single_id("<think>"), _single_id(THINK_END), _single_id("<|im_start|>")


# ------------------------------------------------------------------------------------------------
# Engine process
# ------------------------------------------------------------------------------------------------
def size_pipe(fd, want):
    """Gives the pipe `fd` at least `want` bytes, or the largest smaller power of two that is allowed. Never fails:
    a pipe that stays small only delays requests. Returns its real size, None where it cannot be read."""
    get, put = getattr(fcntl, "F_GETPIPE_SZ", None), getattr(fcntl, "F_SETPIPE_SZ", None)
    if get is None or put is None:
        log("engine pipe: size unknown on this system")
        return None
    try:
        size = first = fcntl.fcntl(fd, get)
        refused = ""
        ask = want
        while ask > size:
            try:
                size = fcntl.fcntl(fd, put, ask)
                break
            except OSError as e:
                refused = f", {ask} refused ({e.strerror})"
                ask //= 2
        size = fcntl.fcntl(fd, get)
    except OSError as e:
        log("engine pipe: size unknown:", e.strerror)
        return None
    log(f"engine pipe: {size} bytes (default {first}, asked {want or 'nothing'}{refused})")
    return size


class ClientGone(ConnectionResetError):
    """The client closed its connection before its answer was complete."""


class Interrupted(Exception):
    """The engine ended this answer before its end, and neither the client nor this server had asked for it."""


INTERRUPTED = "the server is stopping: this answer was interrupted before its end"
TELL_S = 5.0  # once the engine has exited, time left to tell the clients
GONE_S = 0.5  # how often a client that is owed an answer is looked at


class Pipe:
    """The lock of the engine's input, and since when it is held: a line that the engine does not read keeps it for ever."""

    def __init__(self):
        self.lock, self.since = threading.Lock(), None

    def acquire(self, blocking=True, timeout=-1):
        if not self.lock.acquire(blocking, timeout):
            return False
        self.since = time.monotonic()
        return True

    def release(self):
        self.since = None
        self.lock.release()

    __enter__ = acquire

    def __exit__(self, *_):
        self.release()


class Starts:
    """QE_COMMON_START. The engine keeps one state of a prompt, at the last multiple of 1,024 below its last token: right for the next turn of that
    conversation, useless to another one that has the same instructions and tools before its own words. So the part they share is sent first, as a
    request of its own for one token that nobody gets: its state is kept where it ends, and all that begin so go on from there. A state has the bits
    of a reading from the start: whatever is supposed here, no answer changes. What the engine still holds is only supposed (it drops the oldest
    states): the cached tokens that it reports with every answer correct that. A group that comes back all at once would be read whole before the
    first of these answers: so the server follows the engine's table as well as it can, and a beginning that is no longer in it is asked for again.
    Where the engine still had it, that costs the few tokens behind it."""
    UNIT, REST, MOST = 1024, 129, 1 << 16  # REST: tokens sent behind the last multiple, enough to join a pass; MOST: beginnings remembered
    TAIL = 8   # last tokens of a prompt that the next turn of its conversation may write otherwise (the marks of an answer that begins)
    AHEAD = 4  # units that a prompt must save to ask although it only goes on from an earlier one, too long to have left a state
    TRIES, PAUSE = 3, 600  # after so many beginnings in a row that did not serve even the prompt behind them, none for so many seconds

    def __init__(self, least, longest, room=0):
        self.least, self.longest = -(-least // self.UNIT), longest // self.UNIT  # in units: worth a request of its own, and the longest state kept
        self.room = room  # states that the engine keeps (0: not known, the table is not followed)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):  # a new engine holds nothing
        with self.lock:
            # digest of the first 1,024 k + 1 tokens of a prompt: whether the engine holds that state, what the last prompt that ended there had
            # behind it (bytes, digest), until another one goes further, the number of the last prompt that has said something of that state, and
            # whether it was read for a group
            self.held = collections.OrderedDict()
            self.table = collections.OrderedDict()  # the states that the engine should have, the last used at the end. What falls out of it is only taken for gone if it was read for a group
            self.number = self.missed = 0
            self.until = 0.0  # nothing is asked for before this time

    def keys(self, ids):
        """A digest for each multiple of 1,024 below the last token, and the tokens. The engine finds a state by the tokens before it and the next one."""
        try:
            b = array.array("i", ids).tobytes()
        except (OverflowError, TypeError):  # not tokens: the engine says so
            return [], b""
        h, at, out = hashlib.blake2b(digest_size=16), 0, []
        for end in range(4 * (self.UNIT + 1), len(b) + 1, 4 * self.UNIT):
            h.update(memoryview(b)[at:end])
            out.append(h.digest())
            at = end
        return out, b

    def use(self, d):
        """The engine uses or keeps this state: it is the last one that it would drop."""
        if self.room:
            self.table[d] = None
            self.table.move_to_end(d)
            while len(self.table) > self.room:
                d = self.table.popitem(last=False)[0]
                x = self.held.get(d)
                if x and x[3]:  # it was read for a group: gone, whatever an answer to an earlier prompt says later
                    self.held[d] = False, x[1], self.number, True

    def own(self, b, k, size=None):
        """What a prompt has behind its multiple k, all but its last tokens, or no more than `size` bytes."""
        at = 4 * (self.UNIT * k + 1)
        size = max(0, len(b) - 4 * self.TAIL - at) if size is None else size
        return size, hashlib.blake2b(memoryview(b)[at:at + size], digest_size=16).digest()

    def first(self, keys, b, crowded=False):
        """Called as a prompt is written: how many of its tokens must go before it as a request of their own (0: none), the state it should start
        from, and its number. A prompt that only goes on from an earlier one asks for nothing: that one has left its state. If it was too long to
        leave one, the turns to come would all be read again from far behind: the longest state is asked for, once. Not when requests wait for
        a place: there are then more conversations than states, and it would be dropped before the next turn."""
        with self.lock:
            self.number += 1
            now = [self.held.get(d) for d in keys]
            has = max((k for k, x in enumerate(now[:self.longest], 1) if x and x[0]), default=0)
            seen = max((k for k, x in enumerate(now, 1) if x), default=0)  # by an earlier prompt, whether held or not
            common = min(seen, self.longest)
            ask = group = has + self.least <= common < len(keys) and time.monotonic() >= self.until
            if ask and now[seen - 1][1] and self.own(b, seen, now[seen - 1][1][0]) == now[seen - 1][1]:
                ask, group = has + self.AHEAD <= common and not crowded, False  # the end of a prompt that left its state is held: this one was too long
            for k, d in enumerate(keys, 1):
                held, _, by, shared = self.held.pop(d, (False, None, 0, False))
                if ask and k == common or k == len(keys) <= self.longest:
                    held, by = True, self.number
                self.held[d] = held, self.own(b, k) if k == len(keys) else None, by, shared or group and k == common
            if has:
                self.use(keys[has - 1])
                if has < len(keys) <= self.longest and not now[has - 1][3]:
                    self.table.pop(keys[has - 1], None)  # a conversation has outgrown it: a full table drops it first
            if ask:
                self.use(keys[common - 1])
            if 0 < len(keys) <= self.longest:
                self.use(keys[-1])
            while len(self.held) > self.MOST:
                self.held.popitem(last=False)
            return (common * self.UNIT + self.REST, common, self.number) if ask else (0, has, self.number)

    def told(self, keys, plan, cached):
        """The prompt has been read: the engine had found `cached` of its tokens. A longer state that it should have started from is gone; its own is
        kept. Answers end in any order: what a later prompt has said of a state stays. True: the last ones asked for were not there, there is a pause."""
        asked, start, number = plan
        with self.lock:
            if asked:
                self.missed = self.missed + 1 if cached < start * self.UNIT else 0
            pause = self.missed == self.TRIES
            if pause:
                self.missed, self.until = 0, time.monotonic() + self.PAUSE
            for k, d in enumerate(keys, 1):
                if d in self.held:
                    held, own, by, shared = self.held[d]
                    if by <= number and (k == cached // self.UNIT or k == len(keys) <= self.longest):
                        held, by = True, number
                        if shared and k == cached // self.UNIT and d not in self.table:
                            self.use(d)
                    elif by <= number and cached // self.UNIT < k <= start:
                        held, by = False, number
                        self.table.pop(d, None)
                    self.held[d] = held, own, by, shared
            return pause


class Engine:
    def __init__(self):
        exe = os.environ.get("QE_ENGINE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "exacta")
        if not os.path.exists(exe):
            legacy = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qengine")
            exe = shutil.which("exacta") or (legacy if os.path.isfile(legacy) else shutil.which("qengine")) or exe
        self.env = dict(os.environ)
        self.env.setdefault("QE_SLOTS", SLOTS_DEFAULT)
        self.exe = exe
        # QE_STANDBY=1 only (spec/switch.md). Every period is served by a new engine process: `boot` names it.
        self.gate = threading.Condition()
        self.state, self.boot, self.error, self.running, self.failed = "starting", "", None, 0, 0
        self.condemned = None  # process killed by _late: a READY it had already written must not count
        self._spawn()
        self.announces = False                # the engine's READY line says it waits for announced requests
        self.notes = collections.deque()      # SOON and GONE lines to write, before any later GEN
        self.announced = set()                # announced ids whose GEN line is not written yet
        self.max_context = 0
        self.slots = 1                        # sequences the engine decodes together (QE_SLOTS)
        self.ready = threading.Event()
        self.wlock = Pipe()                   # engine stdin
        self.heard = 0.0                      # last line from the engine
        self.srpt = self.behind = False  # said with READY; a library of the engine may write a line of its own before it
        self.ticket = 0                       # FIFO order among waiters
        self.started = 0                      # tickets already handed to the engine
        self.active = 0                       # generations running in the engine
        self.turn = threading.Condition()
        self.waiting = 0                      # places taken among MAX_QUEUE: requests running or queued (Handler._free)
        self.untold = 0                       # requests admitted whose client has not had its last bytes yet
        self.waiting_lock = threading.Lock()
        self.quit = set()                     # tickets whose client left before their turn
        self.queues = {}                      # request id -> list of events + condition
        self.stopping = False                 # the engine that serves has exited, or stop() was called: nothing more is accepted
        self.asked = False                    # stop() was called: a normal exit
        self.starts = None                    # QE_COMMON_START, once the engine has said what it holds
        threading.Thread(target=self._life if STANDBY else self._reader, daemon=True).start()
        threading.Thread(target=self._guard, daemon=True).start()

    def _spawn(self):
        self.p = subprocess.Popen([self.exe, "serve", MODEL_DIR], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, env=self.env)
        try:
            want = min(max(int(os.environ.get("QE_PIPE_BYTES") or 0), 0), 1 << 20)
        except ValueError:
            want = 0
        self.pipe_size = size_pipe(self.p.stdin.fileno(), want)
        self.boot = uuid.uuid4().hex[:16]

    def _set(self, state, error=None):
        with self.gate:
            if state == "active" and self.p is self.condemned:
                return
            log("state:", state, error or "")
            self.state = state
            self.error = error or self.error
            self.gate.notify_all()

    def _life(self):
        """One engine after the other. An engine that ends while it does not serve is replaced here, whatever its exit code;
        one that ends while it serves takes the front with it (_reader), and the supervisor starts both again."""
        while True:
            self._reader()
            code, was = self.p.wait(), self.state
            if self.asked:
                os._exit(0)
            asked = was == "leaving" and code == 0
            self.failed = 0 if asked else self.failed + 1
            self._set("starting", None if asked else f"the engine ended while {was}, exit code {code}")
            self.p.stdout.close()
            if self.failed:
                time.sleep(min(2 ** (self.failed - 1), 30))
            self.ready.clear()
            self.announces = False
            self.notes.clear()
            self.announced.clear()
            with self.gate:  # `boot` and the state change together for whoever looks
                try:
                    self._spawn()
                except OSError as e:
                    log("the engine cannot be started again:", e)
                    os._exit(1)  # to the supervisor
            if self.asked:  # stop() has seen the engine of before
                self.p.kill()
                os._exit(0)

    def enter(self):
        """Admits a request before anything is done for it: from here on a release waits for leave()."""
        with self.gate:
            if self.state != "active":
                return False
            self.running += 1
            return True

    def leave(self):
        with self.gate:
            self.running -= 1
            self.gate.notify_all()

    def order(self, do, boot):
        """POST /switch. False when the order is not for this engine in this state."""
        with self.gate:
            if boot != self.boot or self.state != {"load": "standby", "release": "active"}.get(do):
                return False
            self.state = "loading" if do == "load" else "leaving"
            if do == "load":
                self.error = None
            p = self.p
        log("state:", self.state)
        threading.Thread(target=self._load if do == "load" else self._release, args=(p,), daemon=True).start()
        return True

    def _late(self, p, state, seconds, why):
        """Kills the engine p if it is still in `state` after that long."""
        with self.gate:
            if self.gate.wait_for(lambda: self.p is not p or self.state != state, seconds):
                return
            self.error, self.condemned = why, p
            p.kill()
        log(why)

    def _load(self, p):
        try:
            p.stdin.write("LOAD\n")
            p.stdin.flush()
        except OSError:
            return  # it has just ended: _life says so
        self._late(p, "loading", LOAD_S + 5, f"not ready {LOAD_S:.0f} s after the order to load: killed")

    def _release(self, p):
        with self.gate:
            self.gate.wait_for(lambda: self.running == 0)
        with self.wlock:
            try:
                p.stdin.close()  # the engine and its other rank end, the system takes everything back
            except OSError:
                pass
        self._late(p, "leaving", LEAVE_S, f"still there {LEAVE_S:.0f} s after the order to leave: killed")

    def _guard(self):
        """A request larger than the pipe holds its writer, and all the others behind it, until the engine reads it. None of them waits for an
        answer yet, so next_event looks at nothing: the same limit is held here, from the start of that line or the last word of the engine."""
        while True:
            time.sleep(max(.05, min(STALL_S / 4, 5)))
            since = self.wlock.since
            if since is not None and time.monotonic() - max(since, self.heard) > STALL_S:
                log(f"engine silent for {STALL_S:.0f} s, and a request could not be written to it: exiting for a restart")
                self.p.kill()
                os._exit(1)

    def _reader(self):
        for line in self.p.stdout:
            self.heard = time.monotonic()
            parts = line.split()
            if not parts:
                continue
            kind = parts[0]
            if kind == "STANDBY":
                self.failed = 0
                self._set("standby")
                continue
            if kind == "READY":
                self.max_context = int(parts[1])
                self.slots = int(parts[2]) if len(parts) > 2 else 1
                self.announces = "SOON" in parts[3:]
                self.srpt = (self.slots > 1 and (os.getenv("QE_SRPT") == "1"
                                                 or os.getenv("QE_PREEMPT_PREFILL") == "1")
                             and os.getenv("QE_SAMPLED_DRAFTS", "0") == "0")
                self.behind = self.srpt
                off = [n for n in ("QE_PREFIX_CACHE", "QE_PREFIX_ENTRIES") if os.getenv(n, "").strip() == "0"]
                if int(COMMON_START) and not off and len(parts) > 2:  # else one request at a time, without kept states
                    kept = int(os.getenv("QE_PREFIX_LEN") or (8192 if os.getenv("QE_DEFAULTS") == "0" else 14336))  # as the engine
                    room = os.getenv("QE_PREFIX_ENTRIES", "").strip()
                    self.starts = Starts(int(COMMON_START), kept, int(room) if room.isdecimal() else 32)  # as the engine
                    self.behind = True  # a prompt also waits for the beginning that goes before it
                self.progress = time.monotonic()
                self.ready.set()
                log(f"engine ready, context {self.max_context} tokens, {self.slots} sequence(s) at a time")
                if STANDBY:
                    self._set("active")
                continue
            if kind == "PONG":
                continue
            rid = parts[1] if len(parts) > 1 else "-"
            if self.behind and kind in ("TOK", "END"):  # also for a common start, which nobody waits for
                self.progress = time.monotonic()
            q = self.queues.get(rid)
            if q is None:
                continue
            with q["cv"]:
                q["events"].append(parts)
                q["cv"].notify()
        if STANDBY and self.state != "active" and not self.running:  # requests cut in the middle: as below
            log("engine exited, code", self.p.wait())
            return
        self.stopping = True
        for q in list(self.queues.values()):
            with q["cv"]:
                q["events"].append(["GONE"])
                q["cv"].notify()
        with self.turn:
            self.turn.notify_all()
        log("engine exited, code", self.p.wait())
        end = time.monotonic() + TELL_S
        while self.untold and time.monotonic() < end:
            time.sleep(.01)
        os._exit(0 if self.asked else 1)  # the supervisor restarts the whole service

    def stop(self):
        """End of input: the engine cancels what runs and exits, then _reader ends this process."""
        self.stopping = self.asked = True
        with self.turn:
            self.turn.notify_all()
        with self.gate:
            p, serves = self.p, self.ready.is_set()
        if not serves:
            p.terminate()  # still loading, or without weights: it may read its input only once the model is loaded
        if not self.wlock.acquire(timeout=TELL_S):  # held by a line that the engine does not read
            log("the engine does not read its input: killed")
            p.kill()
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        finally:
            self.wlock.release()

    def cancel(self, rid):
        try:
            self.send(f"CANCEL {rid}")
        except (OSError, ValueError):
            pass  # the engine is gone: its last event is on its way

    def send(self, line, before=None):
        """before(): asked once the pipe is ours; what it returns, if anything, is written first."""
        with self.wlock:
            self._write_notes()
            lead = before and before()
            if lead:
                self.p.stdin.write(lead + "\n")
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
            if TRACE and line.startswith("GEN "):
                Way.mark("pipe")  # under the lock: the order of these times is that of the lines
        self._flush_notes()

    def _write_notes(self):  # wlock held
        while self.notes:
            self.p.stdin.write(self.notes.popleft() + "\n")

    def _flush_notes(self):
        """Writes the pending notes unless another thread holds the pipe: that thread then writes them, before its
        own line or right after it. A request is thus never held back by the prompt of another one."""
        while self.notes and self.wlock.acquire(blocking=False):
            try:
                self._write_notes()
                self.p.stdin.flush()
            except (OSError, ValueError):  # the engine is gone, or its input already closed: generate() says so
                return
            finally:
                self.wlock.release()

    def announce(self):
        """Tells the engine that a request was received and will be sent. Returns the id its GEN line must carry."""
        rid = uuid.uuid4().hex[:16]
        self.announced.add(rid)
        self.notes.append("SOON " + rid)
        self._flush_notes()
        return rid

    def withdraw(self, rid):
        """End of an announced request. If its GEN line was never written, the engine stops waiting for it."""
        if rid in self.announced:
            self.announced.discard(rid)
            self.notes.append("GONE " + rid)
            self._flush_notes()

    def _skip(self):  # turn held
        while self.started in self.quit:
            self.quit.discard(self.started)
            self.started += 1
        self.turn.notify_all()

    def generate(self, prompt_ids, max_new, drafts=DRAFTS, sampling=(0.0, 0, 1.0, 0), rid=None, gone=None):
        """Yields lists of new token ids; finally returns (reason, n_generated, prefill_ms, decode_ms, cached prompt tokens).
        gone(): asked every half second, in the queue and while the engine works; true ends the generation (ClientGone)."""
        # Let the engine see the bounded backlog. Only the engine assigns decode slots.
        limit = MAX_QUEUE if self.srpt else self.slots
        with self.turn:
            my = self.ticket
            self.ticket += 1
            waited = False
            while True:
                if self.stopping:
                    self.quit.add(my)
                    self._skip()
                    raise Interrupted
                if waited and gone and gone():
                    self.quit.add(my)
                    self._skip()
                    raise ClientGone
                if self.started == my and self.active < limit:
                    break
                self.turn.wait(GONE_S if gone else None)
                waited = True
            self.started += 1
            self._skip()
            self.active += 1
            self.turn.notify_all()
        if TRACE:
            Way.mark("turn")
        rid = rid or uuid.uuid4().hex[:16]
        q = {"cv": threading.Condition(), "events": []}
        self.queues[rid] = q
        cancelled = finished = False
        looked = time.monotonic()
        starts, plan = self.starts, (0, 0, 0)
        keys, tokens = starts.keys(prompt_ids) if starts else (None, b"")

        def common():
            nonlocal plan
            plan = starts.first(keys, tokens, self.waiting > self.slots)
            if plan[0]:
                log(f"common start: {plan[1] * starts.UNIT} tokens are read once for the prompts that begin with them")
                return f"GEN start-{rid} 1 {drafts} 0 0 1 0 {plan[0]} " + " ".join(map(str, prompt_ids[:plan[0]]))

        def next_event(watch=None):
            nonlocal looked
            # A peer that died in the middle of an exchange leaves the engine blocked forever: give up
            # and let the supervisor restart both ranks.
            with q["cv"]:
                deadline = time.monotonic() + STALL_S
                while True:
                    if watch and time.monotonic() - looked >= GONE_S:  # also when tokens never stop coming
                        looked = time.monotonic()
                        if watch():
                            raise ClientGone
                    if q["events"]:
                        break
                    if self.behind and not received:
                        # Time behind other generations is not an engine stall.
                        deadline = max(deadline, self.progress + STALL_S)
                    left = deadline - time.monotonic()
                    if left <= 0:
                        log(f"engine silent for {STALL_S:.0f} s during a generation: exiting for a restart")
                        self.p.kill()
                        os._exit(1)
                    q["cv"].wait(min(left, GONE_S) if watch else left)
                return q["events"].pop(0)
        received = False
        try:
            temp, top_k, top_p, seed = sampling
            try:
                if self.stopping:
                    raise OSError
                self.send(f"GEN {rid} {max_new} {drafts} {temp:.6g} {top_k} {top_p:.6g} {seed} {len(prompt_ids)} "
                          + " ".join(map(str, prompt_ids)), common if keys else None)
            except (OSError, ValueError):  # the engine is gone, or its input already closed
                finished = True
                raise Interrupted from None
            self.announced.discard(rid)
            while True:
                ev = next_event(gone)
                received = True
                if TRACE and ev[0] == "TOK":
                    Way.mark("tok")
                if ev[0] == "TOK":
                    stop = yield [int(x) for x in ev[2:]]
                    if stop and not cancelled:
                        cancelled = True
                        self.cancel(rid)
                elif ev[0] == "GONE":
                    finished = True
                    raise Interrupted
                elif ev[0] == "END":
                    finished = True
                    if ev[2] == "cancel" and not cancelled:
                        raise Interrupted
                    if keys and len(ev) > 7 and int(ev[3]) and starts.told(keys, plan, int(ev[7])):  # no token: cancelled before it was read
                        log(f"common start: the engine did not have the last three of them, none is asked for during {starts.PAUSE} s (QE_PREFIX_LEN, QE_PREFIX_ENTRIES)")
                    return ev[2], int(ev[3]), float(ev[5]), float(ev[6]), int(ev[7]) if len(ev) > 7 else 0
                elif ev[0] == "ERR":
                    finished = True
                    raise ValueError(" ".join(ev[2:]))
        finally:
            if not finished:  # client gone or error on our side: stop the engine and wait for it to finish
                if not cancelled:
                    self.cancel(rid)
                while next_event()[0] not in ("END", "ERR", "GONE"):
                    pass
            if TRACE:
                Way.mark("end")
                Way.close(rid)
            self.queues.pop(rid, None)
            with self.turn:
                self.active -= 1
                self.turn.notify_all()


engine = Engine()


# ------------------------------------------------------------------------------------------------
# Incremental detokenisation and stop handling
# ------------------------------------------------------------------------------------------------
class Detok:
    """Text of the generated ids, emitted only once complete (no partial UTF-8 sequences)."""

    def __init__(self):
        self.ids = []
        self.prefix = 0   # start of the window decoded for context
        self.read = 0     # ids already emitted as text

    def add(self, new):
        self.ids.extend(new)
        prev = tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        full = tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if full.endswith("�"):
            return ""
        delta = full[len(prev):]
        self.prefix, self.read = self.read, len(self.ids)
        return delta


TOKEN_LOCK = threading.Lock()


def log_tokens(prompt_ids, ids, sampling):
    """Bench only (QE_TOKEN_LOG): what tools/rejeu/ngram_rejeu.py reads. A failure to write never touches the reply."""
    try:
        line = json.dumps({"t": round(time.time(), 3), "seed": sampling[3], "prompt_ids": list(prompt_ids), "ids": list(ids)})
        with TOKEN_LOCK, open(TOKEN_LOG, "a") as f:
            f.write(line + "\n")
    except OSError as e:
        log("token log:", e.strerror)


def run(prompt_ids, max_new, stops, on_text, drafts=DRAFTS, sampling=(0.0, 0, 1.0, 0), rid=None, past_end=False, gone=None):
    """Generates; calls on_text(delta) as text arrives. Returns (text, finish_reason, n_tokens, timing).
    past_end: end tokens are kept in the text and do not stop the answer (QE_PAST_END)."""
    stop_ids = () if past_end else STOP_IDS
    max_new = min(max_new, engine.max_context - len(prompt_ids) - 16)
    if max_new < 1:
        raise ValueError(f"prompt of {len(prompt_ids)} tokens leaves no room in the {engine.max_context}-token context")
    d = Detok()
    gen_ids = []
    ends = []         # len(text) after each token of gen_ids
    text = ""
    sent = 0          # characters already passed to on_text
    hold = max((len(s) for s in stops), default=0)
    finish = None
    cut_by_string = False  # a stop string ended the text: the token ids then go beyond it
    n = 0
    g = engine.generate(prompt_ids, max_new, drafts, sampling, rid, gone)
    stop = None
    try:
        new = g.send(None)
        while True:
            cut = False
            if finish is not None:
                # Tokens of a step the engine ran after the stop, before its cancel took effect: not part of
                # the answer (they used to be appended when the cancel arrived one step late).
                new = g.send(False)
                continue
            for t in new:
                n += 1
                if t in stop_ids:
                    finish = "stop"
                    cut = True
                    break
                gen_ids.append(t)
                before = len(text)
                text += d.add([t])
                ends.append(len(text))
                # Looked for after each token: the engine gives several at a time, the end of the answer may be among them,
                # and what is answered must not depend on how they are grouped.
                at = [i for i in (text.find(s, max(0, before - len(s) + 1)) for s in stops) if i >= 0]
                if at:
                    text = text[:min(at)]
                    # token ids (return_token_ids) and the token count: only the tokens whose text lies
                    # entirely before the stop string, not the first part of a character that belongs to it
                    n = bisect.bisect_left(ends, len(text))
                    n += ends[n] == len(text) > 0
                    del gen_ids[n:], ends[n:]
                    finish = "stop"
                    cut = cut_by_string = True
                    break
            safe = len(text) if cut else max(sent, len(text) - hold)
            if safe > sent:
                on_text(text[sent:safe])
                sent = safe
            new = g.send(cut)
    except StopIteration as e:
        reason, gen, pre, dec, cached = e.value
        if finish is None:
            finish = "length" if reason == "length" else "stop"
        if len(text) > sent:
            on_text(text[sent:])
        if TOKEN_LOG:
            log_tokens(prompt_ids, gen_ids, sampling)
        return text, finish, n, {"prefill_ms": pre, "decode_ms": dec, "engine_tokens": gen, "ids": gen_ids,
                                 "stop_string": cut_by_string, "cached_tokens": cached}
    finally:
        g.close()  # if we leave early (client gone), the engine is cancelled and drained before the next request


def tag_begun(text, tag=THINK_END):
    """Length of the longest end of `text` that is the beginning of `tag`: all that must be held back until more text comes."""
    return next((k for k in range(min(len(tag) - 1, len(text)), 0, -1) if text.endswith(tag[:k])), 0)


def _think_prefill(prompt_ids):
    """Ids of the assistant body already in the prompt: the chat template opens thinking ("<think>\n") in the
    generation prompt, and the checkpoint's parser expects the body from its start."""
    if THINK_O_ID is None or not prompt_ids:
        return []
    k = len(prompt_ids) - 1
    while k >= 0 and prompt_ids[k] != THINK_O_ID:
        if prompt_ids[k] in (THINK_C_ID, IM_START_ID):
            return []
        k -= 1
    return list(prompt_ids[k:]) if k >= 0 else []


def assistant_message(text, ids, prompt_ids):
    """OpenAI assistant message from the generated text: reasoning, content and tool calls."""
    if parse_ids is not None and ids is not None:
        try:
            r = parse_ids(_think_prefill(prompt_ids) + list(ids), tok)
            if r.get("reasoning_content"):
                r["reasoning_content"] = r["reasoning_content"].strip("\n")
            if r.get("content"):
                r["content"] = r["content"].lstrip("\n")
            msg = {"role": "assistant", "content": r.get("content") or ("" if r.get("tool_calls") else r.get("content"))}
            if r.get("reasoning_content"):
                msg["reasoning_content"] = r["reasoning_content"]
            if r.get("tool_calls"):
                calls = []
                for i, c in enumerate(r["tool_calls"]):
                    f = c.get("function", c)
                    args = f.get("arguments", {})
                    calls.append({"id": c.get("id") or f"call_{uuid.uuid4().hex[:24]}", "type": "function", "index": i,
                                  "function": {"name": f.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
                msg["tool_calls"] = calls
            return msg
        except Exception as e:  # unparseable output: return it as plain content
            log("output parser:", repr(e))
    if THINK_END in text:
        r, c = text.split(THINK_END, 1)
        return {"role": "assistant", "content": c.lstrip("\n"), "reasoning_content": r.replace("<think>", "").strip("\n")}
    return {"role": "assistant", "content": text}


# ------------------------------------------------------------------------------------------------
# Parameters Exacta does not implement: refused unless they carry their neutral value
# ------------------------------------------------------------------------------------------------
def _is_num(v, neutral):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == neutral


# name -> (test "the value changes nothing", what a client may send instead)
UNSUPPORTED = {
    "repetition_penalty": (lambda v: _is_num(v, 1.0), "1"),
    "presence_penalty": (lambda v: _is_num(v, 0.0), "0"),
    "frequency_penalty": (lambda v: _is_num(v, 0.0), "0"),
    "min_p": (lambda v: _is_num(v, 0.0), "0"),
    "logit_bias": (lambda v: v == {}, "an empty object"),
    "logprobs": (lambda v: v is False, "false"),
    "top_logprobs": (lambda v: _is_num(v, 0), "0"),
    "n": (lambda v: _is_num(v, 1), "1"),
    "best_of": (lambda v: _is_num(v, 1), "1"),
    "response_format": (lambda v: isinstance(v, dict) and v.get("type") == "text" and len(v) == 1, '{"type": "text"}'),
    "echo": (lambda v: v is False, "false"),
    "suffix": (lambda v: v == "", "nothing"),
    "min_tokens": (lambda v: _is_num(v, 0), "0"),
    "ignore_eos": (lambda v: v is False or (PAST_END and v is True), "false"),
    "stop_token_ids": (lambda v: v == [], "an empty list"),
    "use_beam_search": (lambda v: v is False, "false"),
    "tool_choice": (lambda v: v == "auto", '"auto"'),
    "guided_json": (lambda v: False, "nothing"),
    "guided_regex": (lambda v: False, "nothing"),
    "guided_choice": (lambda v: False, "nothing"),
    "guided_grammar": (lambda v: False, "nothing"),
    "structured_outputs": (lambda v: False, "nothing"),
}


def unsupported_params(body):
    """Message naming the request parameters that would be ignored, or None."""
    bad = []
    for name, (neutral, hint) in UNSUPPORTED.items():
        v = body.get(name)
        if v is None:
            continue
        try:
            ok = neutral(v)
        except Exception:
            ok = False
        if not ok:
            bad.append(f"{name} (omit it or send {hint})")
    if not bad:
        return None
    return "not supported by Exacta, and not ignored silently: " + ", ".join(bad)


# ------------------------------------------------------------------------------------------------
# HTTP
# ------------------------------------------------------------------------------------------------
TOKENISING = threading.Lock()  # used with QE_ANNOUNCE_MS only


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    connected = 0
    placed = False  # this request holds one of the MAX_QUEUE places

    def setup(self):
        if TRACE:
            self.connected = self.server.accepted.pop(self.client_address, 0)
        super().setup()

    def log_message(self, fmt, *a):
        if STANDBY and self.command == "GET" and self.path == "/switch":
            return  # asked several times a second
        log(self.address_string(), fmt % a)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, code, msg, typ="invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

    def _auth(self):
        if not API_KEY:
            return True
        if self.headers.get("Authorization", "") == "Bearer " + API_KEY:
            return True
        self._err(401, "invalid API key", "authentication_error")
        return False

    def do_GET(self):
        if self.path == "/health":
            ok = engine.ready.is_set() and engine.p.poll() is None and not engine.stopping
            state = "ok" if ok else "stopping" if engine.stopping else engine.state if STANDBY else "loading"
            return self._json(200 if ok else 503, {"status": state, "waiting": engine.waiting})
        if not self._auth():
            return
        if STANDBY and self.path == "/switch":
            with engine.gate:
                return self._json(200, {"contract": 1, "model": SERVED, "state": engine.state, "boot": engine.boot, "running": engine.running,
                                        "error": engine.error, "slots": engine.slots, "queue_max": MAX_QUEUE, "max_model_len": engine.max_context})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": SERVED, "object": "model", "owned_by": "qengine",
                                                                 "max_model_len": engine.max_context}]})
        self._err(404, "not found")

    def do_POST(self):
        if not self._auth():
            return
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}"
        except ValueError:
            return self._err(400, "invalid JSON")
        if TRACE:
            sent = self.headers.get("X-Sent-Us", "")
            Way.start(**({"sent": int(sent)} if sent.isdecimal() else {}), conn=self.connected)
            Way.mark("recv")
        if STANDBY:
            if self.path == "/switch":
                try:
                    body = json.loads(raw)
                    ok = engine.order(body["do"], body["boot"])
                except (ValueError, KeyError, TypeError):
                    return self._err(400, 'expected {"do": "load" or "release", "boot": id}')
                return self._json(202 if ok else 409, {"state": engine.state, "boot": engine.boot})
            if not engine.enter():
                return self._err(503, f"model not loaded ({engine.state})", "unavailable")
            try:
                return self._serve(raw)
            finally:
                engine.leave()
        self._serve(raw)

    def _serve(self, raw):
        # The whole request is here: announce it before the slow part (JSON, template, tokeniser).
        if not (engine.announces and self.path in ("/v1/chat/completions", "/v1/completions")):
            return self._post(raw, None)
        rid = engine.announce()
        try:
            self._post(raw, rid)
        finally:
            engine.withdraw(rid)  # refused, failed or dropped before its GEN line; nothing to do otherwise

    def _arrivals_first(self):
        """Lets the connections that already wait be accepted and announced, for 20 ms at most. All this Python shares
        one interpreter lock: without this, the requests of a burst are accepted and tokenised one after the other,
        and each one is announced only when its own turn comes."""
        end = time.monotonic() + .02
        while select.select([self.server.socket], [], [], 0)[0] and time.monotonic() < end:
            time.sleep(.0003)

    def _prompt_ids(self, body, chat):
        if chat:
            kwargs = dict(body.get("chat_template_kwargs") or {})
            ids = tok.apply_chat_template(body["messages"], tools=body.get("tools"), add_generation_prompt=True,
                                          tokenize=True, **kwargs)
            return ids["input_ids"] if isinstance(ids, dict) else ids
        p = body["prompt"]
        return p if isinstance(p, list) and all(isinstance(x, int) for x in p) else tok.encode(p, add_special_tokens=False)

    def _post(self, raw, rid):
        try:
            body = json.loads(raw)
        except ValueError:
            return self._err(400, "invalid JSON")
        if engine.stopping:
            return self._err(503, INTERRUPTED, "unavailable")
        if not engine.ready.is_set():
            return self._err(503, "model loading", "unavailable")
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self._err(404, "not found")
        if not isinstance(body, dict):
            return self._err(400, "the request body must be a JSON object")
        # Single model: both "qengine" and "exacta" (and existing client aliases) resolve to SERVED.
        msg = unsupported_params(body)
        if msg:
            return self._err(400, msg)
        try:
            if rid:
                with TOKENISING:  # announced requests take turns, so that new connections are still accepted meanwhile
                    self._arrivals_first()
                    ids = self._prompt_ids(body, chat)
            else:
                ids = self._prompt_ids(body, chat)
        except (KeyError, TypeError, ValueError) as e:
            return self._err(400, f"bad request: {e}")
        if TRACE:
            Way.mark("ids")
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or not all(isinstance(x, str) for x in stops):
            return self._err(400, "stop must be a string or a list of strings")
        stream = bool(body.get("stream"))
        if not isinstance(body.get("stream_options") or {}, dict):  # read once the answer has begun: too late to refuse it there
            return self._err(400, "stream_options must be an object")
        try:
            max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX)
            drafts = int((body.get("qengine") or {}).get("drafts", DRAFTS))  # MTP drafts per step (1..7); output unchanged
        except (AttributeError, OverflowError, TypeError, ValueError):
            return self._err(400, "max_tokens, max_completion_tokens and qengine.drafts must be numbers")
        if not 1 <= drafts <= 7:
            return self._err(400, "qengine.drafts must be 1..7")
        body["_drafts"] = drafts
        try:
            temp = float(body["temperature"]) if body.get("temperature") is not None else DEF_TEMP
            top_p = float(body["top_p"]) if body.get("top_p") is not None else DEF_TOPP
            top_k = int(body["top_k"]) if body.get("top_k") is not None else DEF_TOPK
            if body.get("seed") is not None:
                seed, seed_src = int(body["seed"]), "request"
            elif AUTO_SEED:
                seed, seed_src = auto_seed(ids, temp, top_p, top_k if top_k > 0 else 0, max_new, stops), "auto"
            else:
                seed, seed_src = int.from_bytes(os.urandom(6), "little"), "random"
        except (OverflowError, TypeError, ValueError):
            return self._err(400, "bad sampling parameters")
        if not 0 <= temp < float("inf") or not 0 < top_p <= 1 or not 0 <= seed < 1 << 64:
            return self._err(400, "bad sampling parameters")
        body["_seed"] = {"seed": seed, "seed_source": seed_src}
        body["_sampling"] = (temp, top_k if top_k > 0 else 0, top_p, seed)
        with engine.waiting_lock:
            self.placed = engine.waiting < MAX_QUEUE
            engine.waiting += self.placed
            engine.untold += self.placed
        if not self.placed:  # said without the lock: the others give their place back meanwhile
            return self._err(503, "server busy", "unavailable")
        try:
            self._complete(chat, ids, max_new, stops, stream, body, rid)
        finally:
            self._free()
            with engine.waiting_lock:
                engine.untold -= 1

    def _free(self):
        """Gives the place among MAX_QUEUE back, once."""
        if self.placed:
            self.placed = False
            with engine.waiting_lock:
                engine.waiting -= 1

    def _run(self, *a):
        """run(), then the place is free: the engine is done with this request, and its client has not been told yet that the answer ends.
        Given back after the last bytes, the place could still be taken when this client's next request came: 503, though nobody waited."""
        try:
            return run(*a)
        finally:
            self._free()

    def _gone(self):
        """The client has closed its end, whatever it sent before that: nobody will read the answer. Never waits."""
        try:
            p = select.poll()
            p.register(self.connection, select.POLLRDHUP)
            return bool(p.poll(0))
        except (OSError, ValueError):
            return True

    def _complete(self, chat, ids, max_new, stops, stream, body, rid=None):
        cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        if not stream:
            try:
                text, finish, n, timing = self._run(ids, max_new, stops, lambda _: None, body["_drafts"], body["_sampling"], rid, bool(body.get("ignore_eos")), self._gone)
            except ValueError as e:
                return self._err(400, str(e))
            except Interrupted:
                return self._err(503, INTERRUPTED, "unavailable")
            except ClientGone:
                self.close_connection = True
                return log("client went away")
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
            usage["prompt_tokens_details"] = {"cached_tokens": timing.pop("cached_tokens")}
            ids_out = timing.pop("ids")
            cut_by_string = timing.pop("stop_string")
            if chat:
                # After a stop string the text is cut but the ids are not: parse the text, not the ids.
                msg = assistant_message(text, None if cut_by_string else ids_out, ids)
                if msg.get("tool_calls") and finish == "stop":
                    finish = "tool_calls"
                choice = {"index": 0, "message": msg, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": text, "finish_reason": finish}
            if body.get("return_token_ids"):  # exact ids (data collection for draft-head training)
                choice["prompt_token_ids"] = list(ids)
                choice["token_ids"] = list(ids_out)
            return self._json(200, {"id": cid, "object": obj, "created": created, "model": SERVED,
                                    "system_fingerprint": FINGERPRINT, "choices": [choice], "usage": usage, "timing": timing,
                                    "qengine": body["_seed"]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        state = {"seen_end": False, "buf": ""}

        def send(data):
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
            self.wfile.flush()

        def chunk(delta=None, text=None, finish=None, usage=None):
            c = {"id": cid, "object": obj + ".chunk", "created": created, "model": SERVED, "system_fingerprint": FINGERPRINT,
                 "qengine": body["_seed"]}
            if chat:
                c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
            else:
                c["choices"] = [{"index": 0, "text": text or "", "finish_reason": finish}]
            if usage:
                c["usage"] = usage
            send(c)
            if TRACE and (text or delta and (delta.get("content") or delta.get("reasoning_content"))):
                Way.mark("text")

        # chat: text before </think> streams as reasoning_content (thinking opened by the template or the model)
        state["opened"] = chat and tok.decode(ids[-4:]).rstrip().endswith("<think>")
        state["start"] = True
        tools = chat and bool(body.get("tools"))

        def on_text(delta):
            if not chat:
                return chunk(text=delta)
            if tools:
                return  # tool calls are parsed from the whole output, sent at the end
            if state["start"]:
                state["start"] = False
                if delta.lstrip().startswith("<think>"):
                    state["opened"] = True
                    delta = delta.lstrip()[len("<think>"):]
            if not state["opened"] or state["seen_end"]:
                return chunk(delta={"content": delta})
            state["buf"] += delta
            if THINK_END in state["buf"]:
                r, c = state["buf"].split(THINK_END, 1)
                state["seen_end"] = True
                if r:
                    chunk(delta={"reasoning_content": r})
                if c.lstrip("\n"):
                    chunk(delta={"content": c.lstrip("\n")})
                state["buf"] = ""
            else:
                cut = len(state["buf"]) - tag_begun(state["buf"])
                if cut:
                    chunk(delta={"reasoning_content": state["buf"][:cut]})
                    state["buf"] = state["buf"][cut:]

        try:
            if chat:
                chunk(delta={"role": "assistant", "content": ""})
            text, finish, n, timing = self._run(ids, max_new, stops, on_text, body["_drafts"], body["_sampling"], rid, bool(body.get("ignore_eos")), self._gone)
            if tools:
                msg = assistant_message(text, None if timing.get("stop_string") else timing["ids"], ids)
                if msg.get("reasoning_content"):
                    chunk(delta={"reasoning_content": msg["reasoning_content"]})
                if msg.get("content"):
                    chunk(delta={"content": msg["content"]})
                if msg.get("tool_calls"):
                    chunk(delta={"tool_calls": msg["tool_calls"]})
                    if finish == "stop":
                        finish = "tool_calls"
            elif state["buf"]:
                chunk(delta={"reasoning_content" if not state["seen_end"] else "content": state["buf"]})
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
            usage["prompt_tokens_details"] = {"cached_tokens": timing.pop("cached_tokens")}
            so = body.get("stream_options") or {}
            chunk(finish=finish, usage=usage if so.get("include_usage") else None)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except ValueError as e:
            send({"error": {"message": str(e), "type": "invalid_request_error"}})
        except Interrupted:
            # Neither finish_reason nor [DONE]: what was streamed must not pass for a finished answer.
            try:
                send({"error": {"message": INTERRUPTED, "type": "unavailable", "code": 503}})
            except OSError:
                log("client went away")
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")


class TracedServer(ThreadingHTTPServer):
    accepted = {}

    def get_request(self):
        r = super().get_request()
        self.accepted[r[1]] = time.monotonic_ns() // 1000
        return r


def main():
    host = os.environ.get("QE_HOST", "127.0.0.1")
    port = int(os.environ.get("QE_PORT", "8000"))
    # listen backlog: the default (5) resets connections when tens of clients connect at once (many-stream serving)
    ThreadingHTTPServer.request_queue_size = int(os.environ.get("QE_HTTP_BACKLOG", "256"))
    if os.environ.get("QE_GC_FREEZE", "1") == "1":
        # A full collection holds every thread while it reads again all the objects of the start, about 70,000: they are never freed anyway.
        gc.collect()
        gc.freeze()
    srv = (TracedServer if TRACE else ThreadingHTTPServer)((host, port), Handler)
    if TRACE:
        Way.watch()
    srv.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=engine.stop, daemon=True).start())
    log(f"listening on {host}:{port}, model {SERVED}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
