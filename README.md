# Exacta

Formerly **qengine**: renamed with v0.2.1, same project, same repository.

An inference engine for one model on one kind of machine: **Qwen4-35B-A3B in strict BF16 on two NVIDIA
DGX Spark (GB10)** joined by their ConnectX-7 port. Written from scratch in C++/CUDA (no PyTorch, no vLLM
in the serving path), it splits every layer across the two machines (tensor parallelism 2 over RoCE
RDMA), and serves an OpenAI-compatible HTTP API.

- **Strict BF16.** Every word is chosen with the checkpoint's BF16 weights, used as they are, with no quantisation.
  Low-precision copies of the LM head (4 bits for the drafts) are kept beside them as helpers. They decide no word: one
  proposes drafts, which the BF16 model verifies; the others set aside the tokens that an error bound proves unable to be
  chosen, and the BF16 head computes those that are left. While loading,
  they are repacked into a lossless 12-bit form ("x12": sign and mantissa in one byte, a 4-bit exponent
  code, the rare weights outside the exponent window kept verbatim), which cuts the memory traffic of a
  decode step by a quarter while the GPU computes with exactly the checkpoint's values.
- **Exact speculative decoding.** A small draft head (MTP) proposes up to 7 tokens per step and the full
  model verifies them. Drafting never changes the output: greedy outputs are identical with any number of
  drafts and any load, and a sampled output is fixed by its seed whatever the drafts and the load. The
  published speeds use **mtp2**, a draft head we retrained for this engine (downloaded by the installer from
  Hugging Face, [noxalis/qengine-mtp2](https://huggingface.co/noxalis/qengine-mtp2)). Optional prompt-lookup
  drafts (`NGRAM=1`) copy continuations from earlier text: faster on answers that repeat the prompt (code
  edits), off by default; same verification, same outputs.
- **Many conversations.** 32 places as installed (up to 64), several prompts read in one pass, long conversations continued from a kept state.
- **Reproducible by default.** A sampled request without a seed gets one derived from the request
  (`QE_AUTO_SEED=1`), so the same request gives the same answer; the seed used is returned.

**What still says `qengine`, on purpose, so that nothing breaks for those who use it:** the model name served by default (`"model": "qengine"`; `"exacta"` works too), the field `"qengine"` of the API and two labels of its answers (`owned_by`, `system_fingerprint`),
the repository of the draft head on Hugging Face (`noxalis/qengine-mtp2`, which the installer downloads), the variable `QENGINE_NO_GRAPHS`, and what v0.1.x left on a machine: the image `qengine:runtime`, the unit
`qengine-head`, the file `qengine.conf`. The files, the binary, the container and the image are named `exacta` since v0.2.0, and the `QE_*` variables do not change. Older entries of the changelog, results of
that time and some comments in the sources keep the old name.

Status: v0.2.2, 30/12/2026 (first public release v0.1.0 on 14/12/2026). Measured on one pair of machines by the author; not yet reproduced
by a third party. Every figure below carries its conditions.

## Results against vLLM (28 and 29 December 2026, same machines, one engine at a time)

**As the package installs it, Exacta gives more tokens per second than vLLM with 1, 8 and 32 conversations, and fewer with 64. Set to 64 places,
Exacta and vLLM are level with 64 conversations. The first word comes later than with vLLM in every test of it below.** Three rounds in turn on 28 December, same texts, vLLM with 64 places in both settings; the marked rows also use two later sessions of vLLM:

- *FP8 caches*: with an NVFP4 copy of the head for its drafts. It holds its caches in fewer bits than Exacta, whose caches are not quantised. (Exacta also drafts with a low-precision copy of the head, in 4 bits.) In the three rounds it
  was faster than the other setting, or level, on every line that has both, except 32 conversations with long answers (0.5 % less).
- *Equal precision*: the same, with BF16 caches. The drafts of vLLM use an NVFP4 copy of the head; it only proposes: by construction the BF16 head
  checks every token (not measured here).

**The rows marked (1), (2) and (3): other settings of vLLM.** In the three rounds both settings of vLLM ran with `--disable-flashinfer-autotune`. The [vLLM page for this model](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
says to remove it "for the best prefill speed", that is to read prompts faster, and advises other options. So we measured vLLM again, alone, with the same texts, in the evening of 28 December
and in the morning of 29 December. By a rule written before that measure, the column with FP8 caches takes, at each load, the best of the settings of vLLM that have two runs, as soon as it gains 1 % on the setting of the three rounds,
even where that gain is not separated from the noise between runs. That favours vLLM: no single setting gave all of these numbers. Where none gains 1 %, the number of the three rounds stays: 8 conversations and 64 long answers.
Compared with the three rounds alone, six loads of eight change against FP8 caches, all eight at equal precision. No row goes from ahead to behind, or the other way; one goes from ahead to level (4).

- (1) *Without the option*, two runs: faster by 1 % or more on: first word of one conversation 1.3 %, burst of 16 prompts 1.7 %, burst of 32 prompts 3.0 %, burst of 64 prompts 2.1 %, 32 long answers 1.2 %. Separated from the noise between runs: burst of 32 prompts.
- (2) *Without the option, drafts drawn at random*, two runs: faster by 1 % or more on: 1 conversation 1.2 %, burst of 16 prompts 1.3 %, burst of 32 prompts 2.1 %, burst of 64 prompts 2.2 %, 32 long answers 2.3 %; slower by 1 % or more on: first word of one conversation 1.8 %. Separated from the noise between runs: 1 conversation, burst of 64 prompts and 32 long answers.
- *3 drafts, with graphs for prompts up to 8,192 tokens*, one run: slower at all eight loads, by 3.4 to 8.0 %, than the better of the setting of the three rounds and (1). By the rule it was not played again.
- *`--use-replayssm`*: refused by our image of vLLM as long as drafts are on: "GDN ReplaySSM does not support speculative decoding yet". Not tried without drafts.
- NVFP4 caches, which the page advises first, were not tried: the page asks for another image of vLLM than ours.
- **Exacta was not played again.** In the marked rows the gap joins two sessions: the gap of the three rounds, corrected by the gap between the two settings of vLLM. So it is not exactly
  the ratio of the two numbers shown: they are up to 1.5 points apart. The setting of the three rounds, played again, gave what it had given (inside their range, widened by 1 %).
- (3) *Equal precision*, measured again in the morning of 29 December without the option, two runs, with 1 and 8 conversations too. At the five loads that the three rounds have too, vLLM is better than it was there, and the new number takes the place of the old one. The two columns of vLLM come from different sessions: they are not to be compared with each other.
- (4) **With 64 places and 64 conversations we write level, not ahead**, though the rule says ahead by 2.6 %, against the setting of the three rounds. Against drafts drawn at random it is 1.8 % more
  [calculated the same way], not separated from the noise between runs: too little to be called a lead. At equal precision these drafts were not measured; we write level there too.

As installed, 32 places of 32,768 tokens:

| Load | Exacta, 32 places | vLLM, FP8 caches | vLLM, equal precision | Exacta against FP8 caches | at equal precision |
|---|---|---|---|---|---|
| 1 conversation, tokens/s | 113.8 | 74.3 (2) | 74.5 (3) | **ahead**, 52.7 % more | **ahead**, 52.4 % more |
| 1 conversation, first word | 0.166 s | 0.141 s (1) | 0.140 s (3) | **behind**, the wait is 19 % longer | **behind**, the wait is 18 % longer |
| 8 conversations, tokens/s in all | 296.2 | 227.8 | 232.1 (3) | **ahead**, 30.0 % more | **ahead**, 29.0 % more |
| 32 conversations, long answers, tokens/s in all | 523.6 | 488.4 (2) | 482.5 (3) | **ahead**, 7.4 % more | **ahead**, 9.2 % more |
| 64 conversations, long answers, tokens/s in all | 520.0 | 656.8 | 659.7 (3) | **behind**, 20.8 % less | **behind**, 21.0 % less |
| Burst of 16 prompts, last first word | 3.85 s | 3.39 s (1) | 3.42 s (3) | **behind**, the wait is 13 % longer | **behind**, the wait is 14 % longer |
| Burst of 32 prompts, last first word | 7.66 s | 6.71 s (1) | 6.86 s (3) | **behind**, the wait is 15 % longer | **behind**, the wait is 12 % longer |
| Burst of 64 prompts, last first word | 20.52 s | 13.59 s (2) | 13.87 s (3) | **behind**, the wait is 50 % longer | **behind**, the wait is 47 % longer |
| *not judged:* 32 conversations, short questions, median first word | 1.1 s | 0.5 s | 0.5 s | later | later |
| *not judged:* 64 conversations, short questions, median first word | 11 s | 0.7 s | 0.8 s | later | later |

With 64 conversations, 32 of them wait for a place. Set to 64 places of 14,336 tokens:

| Load | Exacta, 64 places | vLLM, FP8 caches | vLLM, equal precision | Exacta against FP8 caches | at equal precision |
|---|---|---|---|---|---|
| 32 conversations, long answers, tokens/s in all | 534.3 | 488.4 (2) | 482.5 (3) | **ahead**, 9.6 % more | **ahead**, 11.4 % more |
| 64 conversations, long answers, tokens/s in all | 673.7 | 656.8 | 659.7 (3) | level (4), 2.6 % more | level (4), 2.3 % more |
| Burst of 16 prompts, last first word | 3.78 s | 3.39 s (1) | 3.42 s (3) | **behind**, the wait is 11 % longer | **behind**, the wait is 12 % longer |
| Burst of 32 prompts, last first word | 7.60 s | 6.71 s (1) | 6.86 s (3) | **behind**, the wait is 14 % longer | **behind**, the wait is 11 % longer |
| Burst of 64 prompts, last first word | 15.46 s | 13.59 s (2) | 13.87 s (3) | **behind**, the wait is 13 % longer | **behind**, the wait is 11 % longer |
| *not judged:* 32 conversations, short questions, median first word | 1.2 s | 0.5 s | 0.5 s | later | later |
| *not judged:* 64 conversations, short questions, median first word | 1.7 s | 0.7 s | 0.8 s | later | later |

**What 64 places cost: 14,336 tokens at most for a conversation, prompt and answer together, instead of 32,768.** It is not the package as it comes; it is the
choice "many agents" of `package/exacta.conf.example`. Memory with all the settings of 0.2.0, under 64 prompts of 14,256 tokens together: 5,713 MB available on
the first machine and 4,595 MB on the second at the worst moment. Under that load the last first word comes after about three minutes.

Measured without `QE_BURST_QUIET_MS=10`, `QE_PREFIX_LEN=14336` and `QE_SNAP_ONE=1`, which came after. All conditions and limits: [CHANGELOG.md](CHANGELOG.md), "Measured against vLLM".

## Older results (v0.1.0, 14 December 2026)

By kind of text, with 4 places. Not measured again with v0.2.0.

Qwen4-35B-A3B BF16, 2 DGX Spark, tensor parallel 2 for both engines, same prompts, sampling parameters and
seeds, thinking disabled, measured client-side over the streaming API. vLLM "tuned" is the vLLM
configuration we tuned the most (MTP speculation with 2 tokens, NVFP4 draft head, FP8 KV cache, our GEMM patches;
see [`bench/README.md`](bench/README.md) and [`baselines/vllm/`](baselines/vllm)). Full data, scripts,
excluded runs and their reasons: [`results/2026-12-14-bench/`](results/2026-12-14-bench) (report in French,
tables in [`tables.md`](results/2026-12-14-bench/tables.md)). Here vLLM always ran with `--disable-flashinfer-autotune` (see above); these loads were not
measured without it.

**Single stream, decode tokens/s** (median of 3 runs, [min-max]):

| Case | Exacta | vLLM tuned (FP8 KV) | vLLM, BF16 KV | Exacta / vLLM tuned |
|---|---|---|---|---|
| Code, T=0, 1000 tokens | 130.8 [130.1-131.3] | 83.5 [83.2-83.6] | 80.9 | 1.57x |
| Code, T=0.6, 1000 tokens | 123.8 [116.2-129.3] | 81.5 [80.2-81.6] | 80.3 | 1.52x |
| French prose, T=0, 1000 tokens | 91.7 [91.1-92.3] | 60.6 [59.8-61.1] | 61.4 | 1.51x |
| English prose, T=0, 1000 tokens | 88.5 [88.1-89.0] | 63.2 [62.8-63.5] | 61.6 | 1.40x |
| English prose, T=0.6, 1000 tokens | 82.9 [80.7-86.5] | 62.2 [60.6-62.5] | 60.1 | 1.33x |

Across the 12 single-stream cases (3 kinds of text, 500 and 1000 tokens, T=0 and 0.6): **1.28x to 1.57x**.

**Concurrency** (16 distinct prompts, 400 tokens, total tokens/s): 1.50x at 1 request, 1.38x at 2,
1.20-1.21x at 4 (177 against 146 tok/s at T=0), 1.21-1.23x at 8 (both engines serve 4 at a time).

**Reproducibility.** With fixed seeds, Exacta reproduced three multi-agent coding projects identically
(every answer byte for byte, 3 pairs of runs out of 3). vLLM did not reproduce its outputs with the same
seeds once several requests ran together (0 identical answers out of 32).

**End-to-end projects** (4 agents writing and testing code at once, then integration; median wall time
of 3 runs, all runs successful on both engines): Eval Arena 76.7 s against 121.5 s, RAG Pocket 133.8 s
against 144.1 s, **MCP Forge: vLLM faster**, 104.3 s against 119.9 s.

## Honest limits

- **The first word comes later than with vLLM** in every test of it: one conversation, and bursts of 16, 32 and 64 prompts.
- **We do not claim to have found the best setting of vLLM.** NVFP4 caches, which its page advises first, were not tried: our
  leads in tokens per second may be smaller, and our delay on the first word larger, than written here.
- **64 conversations as installed: slower than vLLM.** The package has 32 places; the other requests wait. With `SLOTS=64` and `MAX_CONTEXT=14336`
  Exacta and vLLM are level in tokens per second, for conversations of 14,336 tokens at most; the first word still comes later.
- **One conversation alone is about 1.9 % slower than with v0.1.4** when measured, about 0.9 % with the last setting [calculated]. The first word comes about
  14 ms later [calculated], and a prompt sent again word for word starts after 0.18 to 0.30 s instead of 0.06 s.
- **Memory.** 32 places leave 4.7 to 4.9 GB available on the fuller machine at the worst moment, in two tests (32 prompts of 28,000 tokens). Nothing else may run on
  the machines. `SLOTS=4` gives the old number of places back.
- **Cold start.** Count about three minutes from the checkpoint. With v0.2.0 and its last candidates, the starts on our machines took from 120 s (64 places of 16,384
  tokens) to 206 s (32 places of 32,768 tokens, the settings of the package). With the optional image of the weights: 20 to 34 s ("Fast start").
- **Power** (v0.1.0). At comparable GPU utilisation (88-92 %), Exacta draws ~55 W per GB10 against ~34 W for vLLM (nvidia-smi averages): it gets its
  speed by keeping the GPU busier.
- **Scope.** 32 sequences at a time as installed (the sources allow 64), 32768 tokens of context per sequence as configured (the model allows more; nothing
  above 32768 was measured), text only, GB10 (`sm_121a`) only, exactly two machines. The single-node mode (`QE_WORLD=1`) exists but is not packaged or tested.
- Conversations that grow were compared with Exacta itself, not with vLLM. Quality on long contexts is not measured.

## Requirements

| | |
|---|---|
| Machines | 2 NVIDIA DGX Spark (GB10, 128 GB unified memory each; the engine uses both GPUs entirely) |
| Link | one direct ConnectX-7 QSFP cable between them, RoCE, an IPv4 address on each end of that link (published setup: 200 Gb/s, MTU 9000) |
| OS / driver | DGX OS (Ubuntu 24.04); tested with NVIDIA driver 580.178.04 |
| CUDA | CUDA toolkit 13.0 (`nvcc` V13.0.88 tested; it must accept `-arch=sm_121a`) on both nodes |
| Packages | both nodes: `libibverbs-dev`, `g++`, `rsync`, `python3-venv`, `taskset` (util-linux), `pgrep` (procps), `ip` (iproute2). Head also: `python3-pip`, `git`, `curl`, `ssh` and `scp` (openssh-client), `ping` (iputils-ping), Docker with the NVIDIA runtime and the buildx plugin. Worker also: an SSH server. Only for [`deploy/`](deploy): `make`, the Docker Compose plugin |
| Access | key-based SSH from the head to the worker (`ssh -o BatchMode=yes` must work) |
| Disk | about 114 GB (106 GiB) per node for the checkpoint, 2 GB for the draft head and the build; `install.sh` wants 120 GiB (129 GB) free before it downloads the checkpoint (`MODEL_MIN_FREE_GB`) |
| Network | Hugging Face (checkpoint and draft head) and PyPI (NCCL wheel, `huggingface_hub`), unless you provide the files; `nvcr.io`, the Ubuntu archive and PyPI for the runtime image |

## Quickstart

On the head node:

```bash
git clone https://github.com/NoxalisLab/exacta && cd exacta
cp package/exacta.conf.example package/exacta.conf && $EDITOR package/exacta.conf   # replace every CHANGE_ME
package/install.sh       # checks, model + mtp2 download and verification, copy to the worker, build on both nodes
package/start.sh         # starts both ranks; returns when GET /health answers (about 3 minutes: load + warm-up)
python3 tests/reference_test.py --url http://127.0.0.1:8010   # 24 greedy + 24 seeded outputs vs references
```

`QE_DIR` is a folder of its own on each machine, neither this checkout nor one that the two machines share: `install.sh` empties `QE_DIR/src` before it copies the sources there. It checks that first, and refuses.

What `install.sh` does, in order (each step prints `ok` / `FAIL` / `note` lines and can be re-run):

1. `package/fetch.sh`: if `MODEL_DIR` already holds the checkpoint, it is used as is (**already have the
   model? point `MODEL_DIR` at it: nothing is downloaded**); otherwise `Qwen/Qwen4-35B-A3B` is downloaded
   into it (about 106 GiB, resumable). Every file is compared with `MODEL_DIR/SHA256SUMS` if that list is
   there (an earlier run wrote it), else with the hashes that Hugging Face publishes (a small file without one is only
   counted), then recorded in it; the x12 packing is checked lossless on the real weights
   (`tools/verify_model.py x12`, `X12_CHECK=quick|full|off`); the checkpoint is copied to the worker with
   rsync if its copy is missing or differs, and the worker's copy is verified against the same sums (if both
   machines read one shared folder, over NFS for instance, `fetch.sh` sees it and copies nothing); the
   draft head `mtp2.safetensors` is downloaded from `DRAFT_HF_REPO`, checked against `DRAFT_SHA256`, and
   copied to the worker.
2. Checks on both nodes: `nvcc`, GPU compute capability 12.1, libibverbs headers, link interface and
   address, RoCE devices and port state, `/dev/infiniband`, memory, same checkpoint index and same draft
   head on both nodes.
3. NCCL (`nccl.h`, `libnccl.so.2`) from NVIDIA's wheel `nvidia-nccl-cu13==2.31.2` (or out of a Docker
   image, `NCCL_IMAGE`) into `QE_DIR/nccl` on both nodes. NCCL is not redistributed by this repository.
4. The engine is built on the head (`nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda ... -lnccl -libverbs`,
   about a minute; log in `QE_DIR/log/build.log`) and the binary is copied to the worker: both ranks
   must run the very same binary, and two nvcc builds of the same sources are not byte-identical.
   A hash of the sources is compiled in as the build id. `--build-both` builds on each node instead.
5. The head's runtime image (`package/Dockerfile.runtime`: CUDA runtime base, Python HTTP front and its
   pinned libraries; binary, NCCL and model are mounted at run time) unless `QE_IMAGE` already exists.

`install.sh --check` runs only the checks and changes nothing. `install.sh --no-fetch` skips step 1.

## Upgrading from v0.2.0 or v0.2.1

**The answers to short prompts change.** A prompt of 64 tokens or fewer, chat template included, is now read together with the others, with the computation that prompts of 65 to 128 tokens always had:
still BF16, other roundings, so another word may be chosen somewhere ("Read this before you upgrade" in [CHANGELOG.md](CHANGELOG.md)). Prompts of 65 tokens and more keep their words. To keep all the words of
v0.2.1: `EXTRA_ENV="QE_PASS_SHORT=0"` in `package/exacta.conf`.

1. Stop the service: `package/stop.sh`, or `sudo systemctl stop exacta-head`.
2. Bring the same folder to v0.2.2 and keep `package/exacta.conf`: no line of it has to change.
3. **`package/install.sh`: the engine is built again**, the whole command took 11 minutes on 29 December, the check of the checkpoint included. The checkpoint and the draft head are used again. Without it, `start.sh` would go on with the old engine and its old answers.
4. `package/start.sh`. With fast start: it says that the engine is another one and starts from the checkpoint; `package/faststart.sh on` writes the image again.

In another folder: copy `package/exacta.conf`, and with systemd install the unit again, it holds the path. If you run the image of the [`Dockerfile`](Dockerfile) instead of the package, build it again.
To go back: the same steps with v0.2.1 (not tried). From v0.2.0, read also what v0.2.1 changed for requests with `stop` ([CHANGELOG.md](CHANGELOG.md)).

The repository has a new address, <https://github.com/NoxalisLab/exacta>. GitHub sends the old one there, so `git fetch` goes on working in the checkout that you have; to write the new one:
`git remote set-url origin https://github.com/NoxalisLab/exacta.git`. Do not rename the folder of a checkout in use for that: the systemd unit holds its path.

## Upgrading from v0.1.x

1. **Stop the service with the scripts it was started with, before you change the checkout:** `sudo systemctl disable --now qengine-head` if you use the
   unit, else `package/stop.sh`. The `stop.sh` of v0.2.0 leaves alone a container that an earlier version started.
2. Get v0.2.2 and **make a new `package/exacta.conf` from `package/exacta.conf.example`**, with your addresses, devices, paths and `QE_DIR` from `qengine.conf`.
   Do not go on with the old file: it keeps 4 places, and `QE_IMAGE=qengine:runtime` names the old runtime image, which holds the front of v0.1.4.
3. `package/install.sh`, then `package/start.sh`. The checkpoint and the draft head are used again, nothing heavy is downloaded.
4. With systemd, install the new unit `exacta-head` ("Production").

What changes for you: 32 places instead of 4, about 30 GB more memory in use on each machine, 40 settings that the engine takes by itself, other words for prompts of 64 tokens or fewer. Read
"Read this before you upgrade" in [CHANGELOG.md](CHANGELOG.md) first. To go back: `package/stop.sh`, check out v0.1.4, `package/install.sh`. API clients change nothing.

## Production

**systemd** (recommended): [`package/exacta-head.service.in`](package/exacta-head.service.in) is a unit
template for the head (instructions in its header). It starts rank 1 on the worker over SSH and rank 0
with the HTTP front in a container on the head, restarts both when either exits, and does not retry
when the machines are occupied by another engine (`start.sh` exit status 3).

```bash
sed -e "s|@PKG_DIR@|$PWD/package|g" -e "s|@USER@|$USER|g" package/exacta-head.service.in \
  | sudo tee /etc/systemd/system/exacta-head.service
sudo systemctl daemon-reload && sudo systemctl enable --now exacta-head
```

`package/status.sh` shows the containers, processes, `/health`, binary hashes and anything else that
occupies the machines; `package/stop.sh` stops only what `start.sh` started, and says `stopped` once both engines have ended and given their
memory back, so that `start.sh` can follow at once. If one is still ending after 45 s (`STOP_WAIT`), it is named and the exit code is 1: run
`stop.sh` again.

The HTTP front listens on `API_HOST:API_PORT` (default `127.0.0.1:8010`). Keep it on 127.0.0.1 behind a
reverse proxy, or set `API_KEY_FILE` (a file holding one bearer key, `chmod 600`) before binding it to
another address. An alternative container-only path (Docker Compose, binary built inside the image) is
in [`deploy/`](deploy) and [`Dockerfile`](Dockerfile); it is not the configuration that was measured.

## Configuration

`package/exacta.conf` (from [`package/exacta.conf.example`](package/exacta.conf.example), every key
commented there) holds the site values; the scripts turn them into the engine's environment.

| Key | Default | Meaning |
|---|---|---|
| `HEAD_IP`, `WORKER_IP` | required | addresses of the two ends of the direct ConnectX-7 link |
| `WORKER_SSH` | required | `user@host` of the worker as seen from the head |
| `IFNAME`, `IB_HCA` | required | link interface and its RoCE devices (on DGX Spark typically `enp1s0f1np1` and `rocep1s0f1,roceP2p1s0f1`) |
| `RDMA_DEV` | first of `IB_HCA` | RoCE device of the engine's own RDMA exchange |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | required, same | checkpoint directory on each node |
| `HF_MODEL_REPO`, `HF_MODEL_REVISION` | `Qwen/Qwen4-35B-A3B`, `main` | where `fetch.sh` downloads the checkpoint when `MODEL_DIR` is empty |
| `SYNC_MODEL` | 1 | copy and verify the checkpoint on the worker; 0: you provide it (NFS, own copy) |
| `X12_CHECK` | quick | x12 losslessness check at install: quick (2 files), full, off |
| `QE_DIR`, `WORKER_QE_DIR` | required, same | install directory (binary, NCCL, sources, logs, Python venv) |
| `DRAFT_HEAD`, `WORKER_DRAFT_HEAD` | auto | `auto`: `QE_DIR/drafts/mtp2.safetensors`, downloaded; a path; empty: the checkpoint's own MTP head |
| `DRAFT_HF_REPO`, `DRAFT_SHA256` | `noxalis/qengine-mtp2`, published hash | source and expected sha256 of mtp2 |
| `NCCL_IMAGE`, `NCCL_WHEEL` | empty, `nvidia-nccl-cu13==2.31.2` | where NCCL comes from |
| `NVCC` | `/usr/local/cuda/bin/nvcc` | compiler |
| `QE_IMAGE`, `HEAD_CONTAINER` | `exacta:runtime`, `exacta` | head runtime image (built if missing) and container name |
| `CPUS` | `5-9,15-19` | cores both ranks are pinned to (the GB10's Cortex-X925 cores) |
| `API_HOST`, `API_PORT`, `SERVED_NAME`, `API_KEY_FILE` | `127.0.0.1`, 8010, `qengine`, none | HTTP front |
| `CTRL_PORT` | 18600 | TCP control connection between the ranks |
| `SLOTS`, `MAX_CONTEXT`, `DRAFTS`, `BATCH_ROWS` | 32, 32768, 4, 8 | sequences at once (up to 64), context per sequence, drafts per step, rows per shared step. Places and context reserve memory at start, used or not |
| `PREFIX_GATE`, `RDMA`, `MOE_WHOLE` | 2, 1, 1 | draft gate mode, direct RDMA exchange, whole-expert placement |
| `NCCL_QPS`, `NCCL_NET_CHANNELS` | 4, 4 | NCCL queue pairs per connection and channels per peer for the prompt exchanges (NCCL's own defaults: 1, 2) |
| `NGRAM` | 0 | 1: prompt-lookup (n-gram) drafts (`QE_NGRAM`): faster when the answer copies long parts of the prompt, slightly slower otherwise; outputs unchanged |
| `WARMUP` | 1 | 1: one untimed prompt before the service says it is ready; 2: ready first, tried behind; 0: never |
| `IMAGE_DIR`, `IMAGE_MAX_USE` | `QE_DIR/weights`, 85 | fast start: folder of the image of the weights, and how full its disk may become (percent) |
| `EXTRA_ENV` | empty | any other engine variable, `K=V K=V`, applied to both ranks |

Every engine and HTTP-front variable (`QE_*`), with its default and meaning, is documented in
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md). **`serve` takes 40 settings by itself** (list, values of before and what was measured: same
page). A variable that you set wins; `QE_DEFAULTS=0` takes none of them. 39 of them change no word of an answer; `QE_PASS_SHORT` changes those of prompts of 64 tokens or fewer. The most useful variables:

| Variable | Default | Meaning |
|---|---|---|
| `QE_AUTO_SEED` | 1 | sampled request without `seed`: seed derived from the request (same request, same output); 0: random |
| `QE_DRAFTS` | 4 | drafts per step when the request names none (1-7) |
| `QE_DEFAULTS` | 1 | 0: none of the 40 settings |
| `QE_PASS_SHORT` | 64 | prompts of 64 tokens or fewer are read together, up to 64 in one pass: +5.1 % tokens per second with 64 conversations, last first word of 64 short prompts after 1.3 s instead of 3.4. They get other words than up to v0.2.1; 0: the words of before |
| `QE_BURST_MS`, `QE_BURST_QUIET_MS` | 50, 10 | an idle engine waits up to 50 ms for the other requests of a burst, and stops 10 ms after the last one; `QE_BURST_MS=0`: no wait |
| `QE_SERIES_MAX` | 2 | a step of the running answers after two passes of prompts, so that they do not freeze behind long questions; 0: the order of before |
| `QE_PREFIX_LEN` | 14336 | longest kept state of a conversation, in tokens; 8192: the length of before |
| `QE_COMMON_START` | 0 | 1024: when a second agent comes with the same instructions and tools, the engine keeps them (it reads them one more time for that, if that agent's own prompt does not leave them), and those that follow start from there. And a conversation too long to leave a state (15,361 tokens and more) is no longer read whole at every turn (HTTP front; same answers). A beginning is shared when more than that many tokens are the same. With the package: `EXTRA_ENV=QE_COMMON_START=1024` |
| `QE_PROMPT_CACHE` | 0 | 32: whole prompts sent again word for word start in 0.06 s, for 4 GB per machine |
| `QE_WARMUP` | 1 (package: `WARMUP`) | warm-up before READY (the ranks wait for each other, then one untimed prompt of about 3 s; removes the cold-start stall of the first requests); 0 disables |
| `QE_STEP_AHEAD` | 1 | rank 0 sends the next step's control line during the current step |
| `QE_MTP_HOT` | `data/mtp_hot64.txt` | hot vocabulary of the draft head (65.5k token ids): faster drafts, same outputs; 0 disables |
| `QE_NGRAM` | 0 (package: `NGRAM`) | 1: prompt-lookup drafts while one request is active (same verification, same outputs) |
| `QE_GDN_PREP`, `QE_GEMM_F2B` | 1, 1 | faster prompt kernels for the GDN layers and the bf16-output GEMMs (same bits; 0 selects the previous ones) |
| `QE_LOAD_THREADS`, `QE_LOAD_PREFETCH` | 4, 1 | parallel x12 packing and read-ahead at load (same packed bytes) |
| `QE_LAZY_HEAD` | 1 (serve) | exact LM head through a low-precision pre-pass and a proven error bound |
| `QE_SPARSE_SAMPLE`, `QE_TRIM`, `QE_DEPTH_GATE`, `QE_FUSE_MOE` | 1, 1, 1, 3 | sparse sampler, trimmed grids, depth gate, fused MoE kernels (same outputs; 0 turns each off) |
| `QE_MAX_QUEUE`, `QE_DEFAULT_MAX_TOKENS`, `QE_STALL_SECONDS` | 64, 4096, 600 | HTTP front limits |
| `QE_RDMA_TIMEOUT_MS`, `QE_PEER_GRACE_MS` | 5000, 2000 | exit when the peer stops answering, so a supervisor restarts both |

## Fast start (off; you turn it on)

An engine that starts from the checkpoint is ready after 159 to 163 s; from an image of the weights, after 20 to 23 s (the engine alone, 2026-12-25). With the scripts
of the package, in the test of 2026-12-28: 164 to 177 s, and 33 to 34 s from the image. All our starts from the checkpoint: 120 to 206 s ("Honest limits").

```bash
package/stop.sh              # both machines are needed
package/faststart.sh on      # checks, asks, writes the image, checks it, turns it on
package/start.sh             # starts from the image
package/faststart.sh off     # turns it off and deletes the image
```

- **It takes one more file of about 96 GB on the head's disk** (Qwen4-35B-A3B; nothing on the worker), beside the checkpoint, which stays
  necessary. `on` refuses if the disk would then be more than 85 % full (`IMAGE_MAX_USE`), and writes in `QE_DIR/weights` (`IMAGE_DIR`: a folder of
  another disk). Without a terminal to answer, use `on --yes`.
- `on` runs the two ranks three times: they write the image from the checkpoint; they load the checkpoint again and compare every byte on both
  GPUs with it; they start from it with the settings of `exacta.conf` and read the weights back. Only then is it used. Count about 10 minutes
  [calculated: writing and comparison took 8 min 38 s on 2026-12-25, one start comes on top].
- A failure, a machine that disappears or Ctrl-C deletes what was written, and fast start stays off. After a power cut, `faststart.sh off` deletes what is left.
- `off` deletes only the file that `on` wrote and recorded. A file put in its place, or beside it, is left there and named.
- After a new installation of the engine, another draft head, hot vocabulary or `MODEL_DIR`, `start.sh` says so and starts from the checkpoint; `on` writes
  the image again. If the checkpoint itself changed in the same folder, or the image is damaged, both ranks stop with the reason: `faststart.sh off`.
- An image that you manage yourself (`EXTRA_ENV=QE_WEIGHTS_IMAGE=/model/NAME`) still works; `faststart.sh on` then refuses.

## API

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, streaming
(`"stream": true`, SSE) or not.

```bash
curl http://127.0.0.1:8010/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qengine","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8010/v1"` (and `api_key` set to your key, or any
string without one).

| Parameter | Status |
|---|---|
| `messages`, `prompt`, `model`, `stream`, `stream_options.include_usage` | supported |
| `max_tokens`, `max_completion_tokens`, `stop` | supported |
| `temperature`, `top_p`, `top_k`, `seed` | supported; defaults from the checkpoint's `generation_config.json`; `top_k` capped at 1024; `top_p` without `top_k` considers the 1024 most likely tokens |
| `tools` (tool calls parsed with the checkpoint's own parser), `chat_template_kwargs` (passed to the chat template, e.g. `enable_thinking`), `reasoning_content` in replies | supported |
| `"qengine": {"drafts": K}` | extension: drafts per step for this request (1-7) |
| `"return_token_ids": true` | extension: `prompt_token_ids` and `token_ids` in a non-streaming choice |
| reply field `"qengine": {"seed": N, "seed_source": "request" \| "auto" \| "random"}` | extension: send `"seed": N` back to replay a sampled output |
| `"model": "qengine"` or `"exacta"` | both name the model that is served; replies use the configured name |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `min_p`, `logit_bias`, `logprobs`, `top_logprobs`, `n` > 1, `best_of`, `response_format`, `echo`, `suffix`, `min_tokens`, `ignore_eos`, `stop_token_ids`, `use_beam_search`, `tool_choice` other than `auto`, guided / structured outputs | **not supported: refused with HTTP 400**, never silently ignored; their neutral values (penalties 0, `repetition_penalty` 1, `n` 1, ...) are accepted |
| images, audio, video | not supported (text only) |

The front holds `QE_MAX_QUEUE` requests, those that run included, and answers 503 to the next ones; the place of a request is free
before the end of its answer is sent. An answer cut because the server stops or its
engine ends is never returned as a finished one: 503 if nothing was sent, otherwise a last `error` event in
the stream, without `finish_reason` or `[DONE]`. When the engine is frozen and the front has to end it (`QE_STALL_SECONDS`), the
connections close without that event.

## Exactness and reproducibility

"Exact" here means: **drafting, batching and expert placement never change what the engine's own BF16
arithmetic outputs.** It does not mean bit-identical to another implementation (all BF16 engines round
differently).

- **Weights:** x12 is lossless by construction; `tools/verify_model.py x12` re-checks it on your copy of
  the weights, with the decoding rule of the GPU kernels (on the published checkpoint: all 1019 BF16
  matrices, 56.82 G weights, decoded exactly; 0.0221 % of them stored as escapes).
- **Greedy:** a draft is kept only if it equals the model's own first choice, so the output is the same
  with 1 or 7 drafts, alone or among other requests, with mtp2 or with the checkpoint's head.
- **Sampling:** the token at a position is drawn from the model's filtered distribution with that
  position's random number (from the seed), and a draft is accepted when it equals that token: sampled
  outputs follow the model's distribution exactly, and a seed fixes the output whatever the load and the
  draft schedule. `QE_AUTO_SEED=1` gives seedless requests a seed derived from their content.
- **Against other implementations:** teacher-forced on 8 texts (1698 positions) against the Hugging Face
  implementation in FP32, Exacta agrees on the first token at 96.11 %, Hugging Face BF16 at 96.35 %,
  vLLM BF16 cache at 95.76 %, vLLM FP8 cache at 95.52 %: all BF16 computations sit at the same distance
  from FP32 ([`results/2026-12-13-fidelity-fp32.json`](results/2026-12-13-fidelity-fp32.json)).

The guarantee rests on both ranks running the same binary with the same settings: at start-up they
compare the build id, the exchange protocol, every setting that must match, the draft-head file and the
checkpoint's file list, and refuse to serve on any difference.

## Tests

With the service running:

```bash
python3 tests/reference_test.py --url http://127.0.0.1:8010              # shipped references, ~8 min
python3 tests/api_test.py http://127.0.0.1:8010                           # API behaviour, refusals, streaming
python3 tests/server_stop_test.py                                         # cut answers; needs no engine, no GPU
python3 tests/server_words_test.py                                        # streamed reasoning; needs no engine, no GPU
python3 tests/server_start_test.py                                        # shared instructions kept for the next agents; needs no engine, no GPU
python3 tests/server_queue_test.py                                        # a client that goes on at once finds its place free; needs no engine, no GPU
python3 tests/install_dirs_test.py                                        # install.sh never deletes this checkout; needs no engine, no GPU
python3 tests/exactness_test.py run --url http://127.0.0.1:8010 --model qengine --out exactness.json   # 214 prompts, drafts and concurrency
python3 tests/seeded_test.py --url http://127.0.0.1:8010 --model qengine --out seeded.json             # seeds under load
```

`reference_test.py` sends the 24 prompts of `bench/prompts.py` greedily (400 tokens) and with fixed seeds
(T=0.6, top_k 20, top_p 0.95, 300 tokens), one at a time and four at a time, and requires every token id
to equal the recorded ones. Up to v0.2.1 these are [`tests/references/`](tests/references) (recorded on 13 December 2026 and matched by every
release; v0.2.0 also matched the 36 of the 48 it was compared with, with 32 and 64 requests at a time); `--pass-short 0` compares a v0.2.2 started with
`QE_PASS_SHORT=0` with the same. 23 of the 24 prompts have 64 tokens or fewer, so v0.2.2 as installed has its own, `tests/references/pass_short/`. It exits 0 only if all 96 generations match, and prints the aggregate rate of each pass.

## Benchmarks

```bash
python3 bench/speed.py --url http://127.0.0.1:8010 --model qengine --conf package/exacta.conf --out q.json
python3 bench/speed.py --url http://127.0.0.1:8010 --model qengine --only single --limit 3 --max-tokens 500   # 2-minute check
```

Run the same script unchanged against any other OpenAI-compatible engine on the same machines to compare.
[`bench/README.md`](bench/README.md) covers the concurrency sweep, time to first token, multi-turn, the
four-agent build, the fidelity pipeline and the exact vLLM configurations; the scripts of the 14/12
comparison are in [`results/2026-12-14-bench/scripts/`](results/2026-12-14-bench/scripts).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `start.sh` exits 3, "refusing to start: the machines are not free" | another engine (an `exacta` or `qengine` process, a vLLM container, anything matching `BUSY_NAME_RE` / `BUSY_IMAGE_RE`) runs on a node: the BF16 model needs both machines entirely. Stop it first |
| Both ranks log `handshake mismatch: <item>: rank 0 has ..., rank 1 has ...` then `FATAL: the two ranks do not match ... refusing to start` | the two ranks do not run the same binary, settings, draft head or checkpoint file list. The message names the item: rerun `install.sh` (same sources on both nodes), put engine variables in `EXTRA_ENV` (applied to both ranks), check `DRAFT_HEAD` |
| `both ranks fall back to the NCCL exchange; whole-expert placement (QE_MOE_WHOLE) is off` in the logs | the direct RDMA exchange could not be set up or failed its start-up self-test on one node (device name, GID, `/dev/infiniband`, memlock limit): both ranks then use NCCL for the exchanges. The service works, slower, and whole-expert placement is off. Check `RDMA_DEV` (`ls /sys/class/infiniband`), the port state (`ibv_devinfo`), and that `QE_RDMA_GID` is not set to a wrong index |
| `stop.sh`: "this start.sh did not start it: left alone" | the container was started by hand or by a version before v0.2.0: stop it with that version's `stop.sh`, or `docker stop NAME` |
| After an upgrade, 4 places only, or the front of v0.1.4 | the old `qengine.conf` is in use: see "Upgrading from v0.1.x" |
| `the setting of 0.2.2 is not possible here` in the logs | one of the 40 settings cannot work with another option of the site: it was given up, the others are taken |
| `install.sh --build-both`: "the two builds differ" | expected with nvcc: run `install.sh` without `--build-both` (the head's binary is copied to the worker) |
| A rank exits during serving with a peer timeout | the other rank died or the link dropped; the survivor exits within `QE_RDMA_TIMEOUT_MS` so that systemd restarts both |
| The first requests after a start are very slow | `QE_WARMUP=0` was set (cold start, see limits): leave the warm-up on, or send a short request first |
| HTTP 400 "not supported by Exacta, and not ignored silently" | the request uses a parameter from the unsupported list; omit it or send its neutral value |
| HTTP 503 | `QE_MAX_QUEUE` requests already run or wait (`server busy`), the model is still loading, or the server is stopping (`the server is stopping: ...`): send the request again |
| A stream ends with an `error` event of code 503, without `finish_reason` or `[DONE]` | the server stopped, or its engine ended, before the end of this answer: the text received is incomplete, send the request again |
| `fetch.sh`: checksum FAIL | a file of the checkpoint is corrupt or incomplete: delete it and rerun (downloads resume) |
| Logs | head: `docker logs exacta` (container `HEAD_CONTAINER`); worker: `WORKER_QE_DIR/log/worker.log` |

## Repository layout

| Path | Content |
|---|---|
| `src/` | the engine: `engine.cu` (single translation unit: loading, tensor-parallel split, forward pass, CUDA graphs, modes `serve`, `score`, `dump`, `generate`, `bench`), the settings of v0.2.2 (`defaults.hpp`), kernels (`kernels.cuh`, `blocks.cuh`, `gemm_x12.cuh`, `fuse1.cuh`), sampling (`sampling.cuh`, `sparse14.cuh`, `depth14.cuh`), serving loop (`serve.cuh`), RDMA exchange (`rdma.cuh`, `whole.cuh`), start-up handshake and watchdog |
| `server/` | OpenAI-compatible HTTP front (`exacta_server.py`, starts rank 0 as a child process); `exacta_switch.py`, one address for several models (not packaged) |
| `package/` | configuration template, `install.sh`, `fetch.sh`, `start.sh`, `stop.sh`, `status.sh`, `faststart.sh`, runtime image, systemd unit |
| `tools/` | `verify_model.py` (checkpoint sha256 verification and x12 losslessness check), `mtp_hot_corpus.py` and `mtp_hot_list.py` (how `data/mtp_hot64.txt` was built) |
| `data/` | `mtp_hot64.txt`: the draft head's hot vocabulary, one token id per line |
| `tests/` | `reference_test.py` and its references, `api_test.py`, `server_stop_test.py`, `server_words_test.py`, `server_start_test.py` and `server_queue_test.py` (cut answers, streamed reasoning, shared instructions, limit of the queue; no GPU, no model, Linux), `install_dirs_test.py` (`install.sh` with false machines), `exactness_test.py`, `seeded_test.py`, `sampler_test.py`, `test_sparse.cu` |
| `bench/` | speed benchmark, four-agent build, output captures, fidelity pipeline, distribution tests |
| `results/` | the 14/12 benchmark (raw data, summaries, scripts) and the 13/12 fidelity measurement |
| `baselines/vllm/` | how the vLLM baseline was launched (launcher, configuration template, patches) |
| `training/mtp2/` | how the mtp2 draft head was trained (data collection, generation, training script) |
| `hf/mtp2/` | model card of the draft head on Hugging Face |
| `spec/` | reference semantics of each block of the model, with every BF16 rounding point |
| `deploy/`, `Dockerfile`, `Makefile` | container-only build and Compose deployment; developer build |
| `docs/` | full configuration reference, development log (history) |

## Licence and acknowledgements

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Qwen4-35B-A3B is a model by the Qwen team
(Alibaba Cloud) under Apache-2.0; it is not part of this repository and its licence applies to your copy.
The mtp2 draft head is derived from it and published under the same licence.

The sparse sampler, the trimmed state-kernel grids, the draft depth gate and the fused MoE kernels
(`src/sparse14.cuh`, `src/depth14.cuh`, `src/fuse1.cuh`, the `QE_TRIM` path) are patches by Codex
(OpenAI's coding agent), reviewed, measured and integrated by the author.
