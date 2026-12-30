#!/usr/bin/env python3
"""Shipped exactness check: 24 greedy and 24 seeded generations must equal the recorded references.

  reference_test.py --url http://127.0.0.1:8010 [--model qengine] [--key KEY] [--streams 1,4] [--out report.json]
                    [--pass-short 0] [--record FOLDER]

For each of the 24 prompts of bench/prompts.py (PROMPTS), with thinking disabled:
  greedy   temperature 0, 400 tokens
  seeded   temperature 0.6, top_k 20, top_p 0.95, seed 4242 + prompt index, 300 tokens
The token ids returned by the server ("return_token_ids") must equal the recorded ones, token for token, both one request at a time and with --streams requests in flight (each stream a
different prompt). The references hold whatever the number of drafts and of concurrent requests: that is the claim this
test checks on your machines. Prompt token ids are compared too, so a different tokenizer or chat template is reported
as such, not as an engine fault.

Two sets of references, because 23 of the 24 prompts have 64 tokens or fewer and v0.2.2 gives these other words:
  tests/references/pass_short/*_24.json   the server as installed since v0.2.2 (QE_PASS_SHORT=64)
  tests/references/*_24.json              v0.1.0 to v0.2.1, and any version started with QE_PASS_SHORT=0: use --pass-short 0
The prompt of 76 tokens is the same in both, and this is checked. --record FOLDER writes the answers of a server, asked one at a
time, in FOLDER, and compares the other passes with them: for a setting that has no reference here. It proves less.

Exit status: 0 when every generation matches, 1 otherwise. Also prints the aggregate decode rate of
each pass (tokens / wall time, prefill included), as a quick speed indication.
Duration: about 3 to 4 minutes per pass on two DGX Spark.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
from common import post  # noqa: E402
from prompts import PROMPTS  # noqa: E402


def request(mode, i):
    b = {"messages": [{"role": "user", "content": PROMPTS[i]}], "return_token_ids": True,
         "chat_template_kwargs": {"enable_thinking": False}}
    if mode == "greedy":
        b.update(max_tokens=400, temperature=0, seed=0)
    else:
        b.update(max_tokens=300, temperature=0.6, top_k=20, top_p=0.95, seed=4242 + i)
    return b


def run_pass(a, mode, streams, ref, keep=None):
    url = a.url.rstrip("/") + "/v1/chat/completions"

    def one(i):
        body = request(mode, i)
        body["model"] = a.model
        c = post(url, body, a.key)["choices"][0]
        if "token_ids" not in c:
            sys.exit("the server returned no token ids (\"return_token_ids\"): is this qengine v0.1.0 or later?")
        return {"prompt_ids": c["prompt_token_ids"], "ids": c["token_ids"]}

    t0 = time.time()
    with cf.ThreadPoolExecutor(streams) as ex:
        res = list(ex.map(one, range(len(PROMPTS))))
    wall = time.time() - t0
    if keep is not None:
        keep.extend(res)
        ref = ref or res
    same, diffs = 0, []
    for i, (x, y) in enumerate(zip(res, ref)):
        if x["prompt_ids"] != y["prompt_ids"]:
            diffs.append(f"{i}:prompt-differs")
        elif x["ids"] == y["ids"]:
            same += 1
        else:
            k = next((k for k in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][k] != y["ids"][k]), "length")
            diffs.append(f"{i}@{k}")
    tok = sum(len(x["ids"]) for x in res)
    return {"mode": mode, "streams": streams, "same": same, "total": len(ref), "tokens": tok,
            "ref_tokens": sum(len(y["ids"]) for y in ref), "wall_s": round(wall, 1),
            "aggregate_tok_s": round(tok / wall, 1), "differ": diffs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qengine")
    ap.add_argument("--key", default=os.environ.get("QE_API_KEY"))
    ap.add_argument("--streams", default="1,4", help="concurrency of each pass (default: 1 then 4)")
    ap.add_argument("--modes", default="greedy,seeded")
    ap.add_argument("--out")
    ap.add_argument("--pass-short", type=int, default=64, help="0: the server runs with QE_PASS_SHORT=0, or is older than v0.2.2")
    ap.add_argument("--record", help="write the answers there as new references instead of reading any")
    a = ap.parse_args()
    old = os.path.join(HERE, "references")
    refs = os.path.join(old, "pass_short") if a.pass_short else old
    if not a.record and not os.path.isfile(os.path.join(refs, "greedy_24.json")):
        sys.exit(f"no references in {refs}: --record FOLDER makes some from a server")
    # warm-up (the first requests after a start are slow; see README, known limits)
    post(a.url.rstrip("/") + "/v1/chat/completions", dict(request("greedy", 0), model=a.model, max_tokens=8), a.key)
    report, ok = [], True
    for mode in a.modes.split(","):
        before = json.load(open(os.path.join(old, f"{mode}_24.json")))
        ref = [] if a.record else json.load(open(os.path.join(refs, f"{mode}_24.json")))["rows"]
        for s in ([1] if a.record else []) + [int(x) for x in a.streams.split(",")]:
            new = [] if a.record and not ref else None
            r = run_pass(a, mode, s, ref, new)
            if new:
                ref = new
                os.makedirs(a.record, exist_ok=True)
                with open(os.path.join(a.record, f"{mode}_24.json"), "w") as f:
                    json.dump({"what": before["what"], "request": before["request"], "recorded": time.strftime("%Y-%m-%d"), "rows": new}, f)
                report.append(r)
                print(f"{mode:6s} recorded in {a.record}, one at a time: {r['tokens']} tokens, {r['wall_s']} s", flush=True)
                continue
            report.append(r)
            ok &= r["same"] == r["total"]
            print(f"{mode:6s} streams {s}: identical to reference {r['same']}/{r['total']} | {r['tokens']} tokens "
                  f"(reference {r['ref_tokens']}) | {r['wall_s']} s | {r['aggregate_tok_s']} tok/s aggregate"
                  f" | differ: {' '.join(r['differ']) or '-'}", flush=True)
        # a prompt of more than 64 tokens has the same words in both sets
        long = [i for i, y in enumerate(before["rows"]) if len(y["prompt_ids"]) > 64]
        bad = [i for i in long if ref[i] != before["rows"][i]]
        ok &= not bad and bool(long)
        print(f"{mode:6s} prompts of more than 64 tokens: {len(long) - len(bad)}/{len(long)} the same as in the references of before", flush=True)
    if a.out:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "passes": report, "ok": ok}, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
