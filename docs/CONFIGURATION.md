# Configuration reference

All variables below are read from the environment. With the package (`package/`), set the site values in
`package/exacta.conf` (see `package/exacta.conf.example`): the scripts turn them into the variables of
the first table and pass them to both ranks; put any other engine variable in `EXTRA_ENV` (space-separated
`K=V`, applied to both ranks). Rank 0's node also runs the HTTP front, which reads the `(front)` variables.

The defaults of the bare engine are not the measured configuration (1 slot, a 262144-token context, the
checkpoint's own draft head): the package always sets the first block explicitly, and `serve` takes the
settings of the second block by itself. The two ranks compare
every setting that must match at start-up (`src/handshake.cuh`) and refuse to serve on a difference.

Set by the package:

| Variable | Default in the sources | Package | Meaning |
|---|---|---|---|
| `QE_WORLD` | 1 | 2 | number of machines |
| `QE_RANK` | 0 | 0 head, 1 worker | which half of the split this process holds |
| `QE_CTRL_HOST` | none (rank 0 listens on every address; rank 1 requires it) | `HEAD_IP` | control connection between the ranks |
| `QE_CTRL_PORT` | 18600 | `CTRL_PORT` | its TCP port |
| `QE_SLOTS` | 1 (maximum 64; 8 up to 0.1.4) | 32 | sequences decoded together; each has its own caches |
| `QE_MAX_CONTEXT` | 262144 (rounded up to a multiple of 1024) | 32768 | context capacity per sequence, in tokens |
| `QE_BATCH_ROWS` | 8 | 8 | rows (tokens being verified) per shared step when several sequences run |
| `QE_MTP_WEIGHTS` | unset: the checkpoint's head | `DRAFT_HEAD` | safetensors file of the draft head |
| `QE_MTP_HOT` | `data/mtp_hot64.txt` next to the binary, when present | copied by `install.sh` | hot vocabulary of the draft head: it computes only the logits of the listed token ids (one id per line; the shipped list holds the 65,536 most frequent ids of a public corpus plus every special token, built by `tools/mtp_hot_corpus.py` and `tools/mtp_hot_list.py`), every other draft logit is -inf. Drafts only: the target and its sampling are unchanged, so outputs are identical; acceptance and speed change. `0`: off; a path: another list. The list's hash is part of the handshake |
| `NCCL_IB_QPS_PER_CONNECTION`, `NCCL_NCHANNELS_PER_NET_PEER` | NCCL's (1, 2) | 4, 4 (`NCCL_QPS`, `NCCL_NET_CHANNELS`) | NCCL transport of the prompt exchanges (send/receive of fp32 partial sums, the same sums whatever the values): 4/4 cut the exchange of an 1800-token prompt from 140 to 118 ms |
| `QE_PREFIX_GATE` | 2 | 2 | 0: fixed draft count. 1: a greedy 4-draft chain stops when the head's own confidence falls under 0.4. 2: one active sequence drafts as long as the expected gain is positive |
| `QE_RDMA` | 1 | 1 | direct RDMA exchange between the ranks; 0: NCCL send/receive |
| `QE_RDMA_DEV` | first device of `NCCL_IB_HCA`, else `rocep1s0f1` | `RDMA_DEV` | RoCE device of that exchange (may differ between the nodes) |
| `QE_MOE_WHOLE` | 1 | 1 | steps of 2 to `QE_WHOLE_MAX` rows: each routed expert is computed by one rank (needs `QE_RDMA=1`) |
| `QE_WHOLE_MAX` | 8 | 8 | largest step (5 to 64 rows) on the whole-expert path; larger steps use per-token group placement. Above 16 rows the shared expert runs as plain GEMVs; 17 to 32 rows checked in serving, 33 to 64 not yet (v0.1.3: 5) |
| `QE_WARMUP` | 1 | 1 (`WARMUP`) | before READY: both ranks synchronise, then run one untimed prompt (a full chunk and a tail) and reset the slot. Without it the first requests after a start waited 45-70 s for rank 1 to finish setting up. Outputs unchanged; 0 turns it off. 2: READY first, then two shorter prompts (263 and 2,055 tokens, not the full chunk) only while nobody asks. New: measured so far with the image of the weights only, not from the checkpoint |
| `QE_NGRAM` | 0 | 0 (`NGRAM`) | 1: prompt-lookup (n-gram) drafts while one sequence is active. After the draft head's first pass of a step, the longest suffix of the sequence (prompt and generated tokens) that occurred earlier gives a candidate continuation, the tokens that followed its most recent occurrence; it replaces the head's chain when its first token is the head's own first draft and its expected gain is higher. Ordinary drafts under the same verification: outputs are unchanged, only speed changes. Faster when the answer copies long parts of the prompt (code edits: +21 % at T=0, +26 % at T=0.6 in our measurements), about 0.5-1.4 % slower on other requests, hence off by default. Part of the handshake |
| `QE_DRAFTS` (front) | 4 | 4 (`DRAFTS`) | drafts per step when a request names none (1 to 7) |
| `QE_MODEL_DIR` (front) | required | `/model` | checkpoint directory |
| `QE_ENGINE` (front) | `exacta` beside the front, then `PATH` | `/se/exacta` | engine binary |
| `QE_HOST`, `QE_PORT` (front) | 127.0.0.1, 8000 | `API_HOST`, `API_PORT` | HTTP address |
| `QE_SERVED_NAME` (front) | name of the model directory | `SERVED_NAME` | model id in the API |
| `QE_API_KEY` (front) | empty: no authentication | from `API_KEY_FILE` | bearer key |

Other variables of the HTTP front: `QE_MAX_QUEUE` (64; requests running or waiting before HTTP 503),
`QE_DEFAULT_MAX_TOKENS` (4096), `QE_STALL_SECONDS` (600; no engine output for this long during a
request that is written or waits for its answer: the front exits so that the supervisor restarts both
ranks), `QE_AUTO_SEED` (1: a sampled
request without `seed` gets a seed derived from the request, sha256 of the prompt token ids and of the
effective temperature, top_p, top_k, max_tokens and stop, so the same request gives the same output;
only the seed is chosen this way, the sampling rule and the distribution are unchanged; 0: a random
seed; an explicit `seed` always wins; the seed used is returned in `"qengine": {"seed", "seed_source"}`),
`QE_HTTP_BACKLOG` (256; connections that may wait to be accepted), `QE_GC_FREEZE` (1: Python's full collections leave
alone what the front loaded at start; 0: as before), `QE_HTTP_TRACE` (0; 1 writes the times of each request, for benches).

`QE_COMMON_START` (0: off; 1024 or more, rounded up to a multiple of 1,024: when a prompt begins like an earlier one for more than that many tokens that no kept state covers, the
beginning they share is read one more time, as a request of its own for one token (not if the prompt itself leaves the state of it), and all that begin so go on from its state; the length kept is a multiple of 1,024, `QE_PREFIX_LEN` at most. A prompt that is
longer than that by 1,025 tokens or more leaves no state: the second turn of its conversation asks for the longest one, if that saves it 4,096 tokens and no request waits for a place. The states of beginnings are dropped as the others are, the
oldest first. It needs the kept states, `QE_PREFIX_CACHE` and `QE_PREFIX_ENTRIES` not 0. After three beginnings in a row that the engine
no longer had, none is asked for during 600 s. The front logs `common start: N tokens` each time, and `cached_tokens` counts them, also for the prompt that asked).

Every variable can also be written `EXA_*` instead of `QE_*` when it goes through the package or the front; a `QE_*` value that is there wins, even
empty. The bare binary reads `QE_*` only.

## Settings that `serve` takes by itself (since v0.2.0)

With Qwen4-35B-A3B on two machines, two places or more and prompts read in v14 (`QE_V15` off), `exacta serve` starts with the 40 values below.
A variable that is present in the environment wins, even empty. **`QE_DEFAULTS=0` takes none of them**: the engine is then the one of the other
tables of this page, whose "Default" columns give the value without these settings. Another model, one machine or one place: none is taken, and the
starting prices stay those of the sources. A value that cannot work with the other options of the site is given up and said at start
(`the setting of 0.2.2 is not possible here`). None changes a word of an answer, but `QE_PASS_SHORT` (new in 0.2.2): it changes the answers to prompts of 64 tokens or fewer.

| Variable | Value in 0.2.2 | Before | What it does, what was measured |
|---|---|---|---|
| `QE_LAZY_WIDE`, `QE_ROUTER_SPLIT`, `QE_MTP_HEAD1`, `QE_PF_STRIPES`, `QE_PLE_TILES`, `QE_PLE_HALF`, `QE_MTP_HALF`, `QE_PF_SEGS`, `QE_PF_TOPK2`, `QE_PACK_SHORT_ROWS`, `QE_RX_SPLIT` | 1; 512 for `QE_PACK_SHORT_ROWS` | 0; 160 | faster bursts and long answers; measured together, never one by one |
| `QE_ROW_COST` | `16:82.5,32:94.7,48:250,64:119,96:142,112:160,128:166,144:201,192:230` | `32:94.7,64:119,96:153,128:192,192:286` | used by `QE_ROW_POLICY=9`; starting prices only, the engine then learns its own |
| `QE_RDMA_RAILS`, `QE_RDMA_RAILS_MIN` | 2, 64 | 1, 64 | the two functions of the network card carry one packet together: 4.35 ms less per step with 64 conversations and 64 places. A machine with one function of the card keeps one and says it |
| `QE_SERIES_MAX`, `QE_SERIES_SPLIT`, `QE_DECIDE_END` | 2, 1, 2 | 0, 0, 0 | answers no longer freeze behind long questions, for 2 % more total time with 32 agents. Taken together or not at all: one of them in the environment, or `QE_JOIN_END`, `QE_SRPT`, `QE_PREEMPT_PREFILL`, and the group is the site's |
| `QE_COMMON_PASS`, `QE_PASS_POUR`, `QE_PASS_JOIN_SHORT` | 1 | 0 | several prompts are read in one pass, the end of a long one with the next ones. To read each prompt in its own pass, set both `QE_COMMON_PASS=0` and `QE_PASS_POUR=0`: the first alone changes nothing, `QE_PASS_POUR=1` turns the common pass on again |
| `QE_PASS_SHORT` | 64 | 0 (up to 0.2.1) | **Changes words.** Whole prompts of 1 to 64 tokens, chat template included, are computed as prompts of 65 to 128 tokens are, so that up to 64 of them share one pass. The answer does not depend on the neighbours nor on the number given here (1 to 64): alone or in a group, the same words, but other words than up to 0.2.1. Prompts of 65 tokens and more, and the next turns read from a kept state, keep their words. Measured: 64 conversations +5.1 % tokens per second, last first word of 64 short prompts 3.36 -> 1.28 s, 32 conversations +3.9 %, a short prompt alone 151 -> 145 ms; no gain on bursts of longer prompts. Quality on 1,400 prompts, against the same model in FP32: mean distance +0.1 % [-1.7 ; +2.0], same first choice 96.14 % of the time (96.25 % before). 0: the words of 0.2.1. It needs `QE_COMMON_PASS`: given up when `QE_COMMON_PASS=0 QE_PASS_POUR=0` |
| `QE_SEL_FILTER`, `QE_ROW_PAD`, `QE_GDN_DEFER`, `QE_HC_PARTS`, `QE_MOE_PLAN` | 1, 32, 4, 1, 2 | 0 | shorter steps when many answers run together, same bits |
| `QE_PF_HC_TAIL`, `QE_PF_EPI`, `QE_PF_REC_FILL`, `QE_PF_FOLD_ALL` | 2, 1, 1, 1 | 0 | shorter passes of prompts, same bits |
| `QE_PF_ATT_AHEAD`, `QE_PF_ATT_PART`, `QE_PF_HEAVY`, `QE_PF_HEAVY_MIN` | 1, 2, 1, 1024 | 0 | faster attention while prompts are read, same bits |
| `QE_BURST_MS` | 50 | 20 (v0.1.4: no wait at all) | an idle engine waits up to this long after a first request for the others of a burst: see the next line for the end of that wait |
| `QE_BURST_QUIET_MS` | 10 | 0 | that wait also ends 10 ms after the last request read. First word of a short prompt alone 148 -> 108 ms, no loss on bursts of 16, 32 and 64. A lone request still starts about 14 ms later than with v0.1.4 [calculated: 54 ms measured without this setting, less 40] |
| `QE_PREFIX_REPL` | 1 | 1 | a new prompt may replace the oldest kept state |
| `QE_PROMPT_CACHE` | 0 | 32 | The same prompt sent again word for word starts in 0.18 to 0.30 s instead of 0.06 s; 4 GB per machine are free |
| `QE_PREFIX_LEN` | 14336 | 8192 | The longest state kept of a prompt (32 states, `QE_PREFIX_ENTRIES`). A conversation longer than this goes on from its last kept state and reads the rest again at each turn. Conversations growing to 30,000 tokens: whole load -28.3 % of the time with 32 agents, -24.3 % with 8, -15.8 % with one. Price: with 32 agents all under 8,192 tokens, median first word 6.3 % later (14.9 % later in one round, 1.7 % sooner in the other) |
| `QE_SNAP_ONE` | 1 | 0 | one full recurrent state kept for each place, not seven for the first eight: 1,440 MiB less on each machine from 8 places on, same launches. It pays for a part of the longer states; 4.7 GB available at the worst moment with both |

`QE_ROW_FEW=4` (0: the rule of before) is a default of the sources, not of this list. `QE_WARMUP` is a setting of the package (`WARMUP=1` in
`exacta.conf`), not of this list: `QE_DEFAULTS=0` does not change it.

## Other engine variables

Other engine variables (put them in `EXTRA_ENV`; they apply to both ranks):

| Variable | Default | Meaning |
|---|---|---|
| `QE_BURST_QUIET_MS` | 0 | 1 to 50: the wait of `QE_BURST_MS` also ends this many ms after the last request read, so a lone request waits less while a burst that goes on arriving keeps the whole wait. Changes no word. 10 in the settings of 0.2.0 above |
| `QE_NCCL_ID` | unset | file through which rank 0 hands the NCCL id to rank 1; unset: over the control connection |
| `QE_GATE_CONT`, `QE_GATE_KEEP`, `QE_GATE_KMAX` | 0.4, 0.25, 7 | gate mode 2: continue drafting while the chain's confidence is at least CONT, do not verify a draft under KEEP, at most KMAX drafts |
| `QE_NGRAM_MIN`, `QE_NGRAM_MAXM`, `QE_NGRAM_WIN` | 3, 16, 16384 | with `QE_NGRAM=1`: shortest and longest suffix looked up, and how many of the last tokens are searched |
| `QE_NGRAM_K`, `QE_NGRAM_COST` | 7, `16.5,2.15,1.04` | with `QE_NGRAM=1`: longest n-gram continuation, and the step cost model in ms (fixed part, per draft row, per chained head pass) from which its length is chosen with the request's measured n-gram acceptance |
| `QE_GATE_SAMPLED` | 0 | 1: gate mode 2 also for sampled requests (measured slower) |
| `QE_ADAPTIVE` | 1 | choose the draft count per step from the measured acceptance |
| `QE_KCOST` | `19.5,4.6` | cost model of a step in ms (fixed part, per draft row) used by that choice |
| `QE_SAMPLED_DRAFTS` | 0 | 1: draw drafts from the head's distribution instead of its first choice (no gain measured) |
| `QE_RDMA_GID` | automatic (the IPv4-mapped entry) | GID index of the RoCE port (first function; always automatic on the second one) |
| `QE_RDMA_DEV2` | from `NCCL_IB_HCA` | second function of the card, used with `QE_RDMA_RAILS=2` only (may differ between the nodes) |
| `QE_RDMA_BLOCKS` | 8 | GPU blocks of the RDMA exchange kernel |
| `QE_RDMA_CPU` | unset | pin the RDMA proxy thread to this core |
| `QE_RDMA_TIMEOUT_MS` | 5000 | an exchange not answered by the peer for this long: exit with an error (0: wait for ever) |
| `QE_PEER_GRACE_MS` | 2000 | the peer closed the control connection: exit after this long |
| `QE_RDMA_SELFTEST_FAIL`, `QE_RDMA_FAULT_SEQ` | unset | fault injection: that rank fails its RDMA self-test / that exchange is announced with a wrong format |
| `QE_EXCHANGE` | 1 | 0: NCCL all-reduce instead of send/receive for two ranks |
| `QE_PREFILL_CHUNK` | 8192 | prompt tokens per step through the tensor-core path; 8 or less: decode kernels |
| `QE_LOAD_THREADS` | 4 | host threads packing each matrix to x12 at load (rows split in contiguous ranges; the same bytes as one thread, checked with `QE_LOAD_SUM=1`, which prints a checksum of the packed weights). Load only, per rank (1 to 16) |
| `QE_LOAD_PREFETCH` | 1 | a helper thread reads the next two layers' tensors into the page cache while the current one is packed (overlaps disk or NFS reads with packing). Reads only, per rank; 0: off |
| `QE_PROMPT_CACHE`, `QE_PROMPT_CACHE_LEN` | 32, 6144 | prompts whose end state is kept, and their maximum length; reused only by a request with exactly the same prompt tokens |
| `QE_PREFIX_CACHE` | 1 | prompt-cache entries also keep the state at a prompt's last block boundary (a multiple of 1,024 tokens, or of `QE_PREFILL_CHUNK` if it is smaller); a later prompt starting with the same tokens (next turn of a conversation) restores it and prefills only the rest, with the chunk boundaries of a prefill from 0 (bit-identical state) |
| `QE_PREFIX_CHECK` | 0 | test only: 1 = every prefix-cache start is also prefilled from 0 in a free slot (all chunk outputs computed) and the two states, first token, drafts and last logits are compared bit for bit, exit on any difference; 2 = also every other prompt longer than a chunk |
| `QE_EARLY_TOKEN` | 1 | the first token is sent as soon as it is chosen, before the last chunk's MTP rows and the first drafts |
| `QE_PROMPT_SKIP` | 1 | prompt chunks before the last skip the final mixer, the LM head row and the MTP head's outputs (never read; the MTP attention cache is still written) |
| `QE_SHARE_PROMPT` | 1 | a prompt equal to the one just computed starts from it |
| `QE_GEMM_ROWS` | 16 | prompt chunks above this many rows use tensor-core GEMM for the dense matrices |
| `QE_GEMV_ROWS` | 64 | prompt chunks above this many rows use the grouped expert GEMM |
| `QE_PROMPT_PARITY_ROWS`, `QE_PARITY_ROWS` | 6, off | row counts from which experts are placed by parity, for prompts and for decode steps |
| `QE_PROMPT_OWN` | 0 | 1: prompt experts given to the GPUs by load |
| `QE_BALANCE` | 1 | per-step balancing of expert groups between the ranks |
| `QE_FUSE_UP`, `QE_FUSE_NORM`, `QE_HC_W`, `QE_HC_FINISH`, `QE_SPLIT_ATTN`, `QE_PDL` | 1 | kernel variants, same bits; 0 selects the previous kernel of each (`QE_HC_FINISH=0`: prompt chunks round the HC up projection to bf16 before the mix, as before) |
| `QE_GDN_PREP`, `QE_GEMM_F2B` | 1 | prompt-chunk kernels, same bits: `QE_GDN_PREP` runs the GDN causal conv in 16-token tiles, prepares the normalised q/k and the alpha/beta gates once per row and fuses the two loops of the recurrence (same expressions, same order of operations); `QE_GEMM_F2B` makes the bf16-output prompt GEMMs add each row's x12 escapes and round to bf16 in one pass. Decode steps keep their kernels. 0 selects the previous kernels |
| `QE_PDL_LINES` | unset | restrict programmatic dependent launch to source-line ranges (diagnosis) |
| `QE_LAZY_HEAD` | 1 in `serve`, 0 in the other modes | exact LM head through a low-precision pre-pass and an anchored threshold shared by the ranks: only the tokens a selection can keep get exact logits, the same bits as the full head (4 then 6 bits; `4` / `6`: both passes at that width) |
| `QE_LAZY_MAXROWS` | 8 | the lazy head serves target steps of at most this many rows; larger steps (several streams) take the full head. Speed only |
| `QE_LAZY_KMAX` | 63 | a larger `top_k`, and top-p without top-k, use the full head for that row |
| `QE_LAZY_CHECK` | 0 | 1: also computes the full head and stops the engine at the first difference (test) |
| `QE_LAZY_STATS`, `QE_LAZY_AB` | off | survivor statistics; per-request on/off schedule of the lazy head (tests) |
| `QE_LAZY_WIDE` | 0 | 1: decode steps of `QE_LAZY_WIDE_MIN` (64) to 192 rows, two ranks, `top_k` 1 to 32 or greedy: a low-precision copy of the head discards the tokens proven unable to be selected, the others get their BF16 logit in the usual order. Same bits. 2: also computes the full head apart and stops at the first difference (test). Same value on both ranks. Measured with the other settings of 0.2.0 only. |
| `QE_LAZY_WIDE_CAP`, `QE_LAZY_WIDE_FAULT`, `QE_LAZY_WIDE_DUMP` | 16384, 0, off | tokens kept per row and rank, beyond which the step takes the full head; faults that mode 2 must catch (1: bound too small, 2: one wrong bit, 3: threshold too high, needs `top_k` above 1); file receiving 768 rows of activations for a separate bench |
| `QE_STEP_AHEAD` | 1 | rank 0 sends the next step's control line while the current step computes (rank 1 no longer starts each step 0.45 ms late); admissions and cancels take effect one step later; outputs unchanged. Read by rank 0 only |
| `QE_SPARSE_SAMPLE` | 1 | solo sampled rows served by the lazy head draw from the exact survivors only (32 score/id pairs per rank) instead of the whole vocabulary; same draws. 2: also run the full sampler and exit on any difference (test). 0: off |
| `QE_TRIM` | 1 | a step of one non-prompt segment launches the GDN/PLE state kernels with one grid row instead of the maximum, and with whole experts the shared SiLU activation and the BF16 pack share one launch. Same arithmetic per element. 0: off |
| `QE_DEPTH_GATE` | 1 | solo sampled requests with 4 drafts draft further only while the draft head's top-1/top-2 logit gap is at least `QE_DEPTH_THR` (2: a draw-aware threshold). Speed only: the verified tokens are unchanged. 0: off |
| `QE_DEPTH_THR` | 2.5 | threshold of `QE_DEPTH_GATE=1` on the draft head's top-1/top-2 logit gap. Speed only; must match on both ranks (handshake) |
| `QE_FUSE_MOE` | 3 | whole-expert MoE path (steps of 2-5 rows): 1 fuses router top-k with placement and the expert up projection with its activation; 2 also computes the shared expert's projection in the same launch; 3 also computes the shared expert's activation and down projection in the routed down-projection launch. Every element is computed by the same expression in the same order. 0: unfused kernels |
| `QE_FUSE_CHECK` | 0 | 1: the unfused kernels also run on shadow buffers and every fused result is compared bit for bit; exit on any difference (test) |
| `QE_MOE_STATS` | 0 | diagnostics: counts the distinct experts per layer used by steps of 2-5 rows and prints the averages at exit (rank 0). Outputs unchanged |
| `QE_SPARSE_BATCH` | 1 | shared steps whose rows are all sampled under one selection rule draw from the exact survivors (32 per rank exchanged) instead of gathering the full vocabulary, as a single sampled sequence already did; same tokens (`QE_SPARSE_SAMPLE=2` compares every such row with the full sampler) |
| `QE_ALLOC` | 2 | drafts of a step shared by several sequences: 2 = per-sequence confidence gate (`QE_BGATE_CONT` 0.8, `QE_BGATE_KEEP` 0.65) within `QE_ALLOC_ROWS` (16) rows; 1 = cost-model allocation (`QE_STEP_COST`, `QE_CHAIN_COST`); 0 = as before. Speed only |
| `QE_BALANCE_ROWS`, `QE_HC_FUSE_ROWS` | 16 | steps of up to this many rows use the expert-group balancing / the fused HC kernel (same bits) |
| `QE_MOE_ILV` | 1 | decode steps of more than 16 rows on the compact whole-expert path (never a prompt): neighbouring GPU blocks of one expert launch work on different experts, so that long experts no longer finish alone. Same bits. 0: previous layout; 2: computes both layouts, compares them and stops at the first difference (test, slow); 3: experiment, needs `QE_SIMT_MOE=11`. Measured on 16 to 64 streams: +1.5 to +5.5 % served throughput, +2.9 % on a cold server (code, 64 streams), nothing at one stream |
| `QE_SEL_FILTER` | 0 | 1: the 32 best logits of each sampled row of a wide step come from a threshold and a short list instead of block sorts (`QE_SEL_TWICE=1`: threshold over the whole row). Same bits. 2: also runs the sorts and stops at the first difference (test; the row policy then keeps its starting costs, and speed means nothing). Measured with the other settings of 0.2.0 only. |
| `QE_ROUTER_SPLIT` | 0 | 1: decode steps above 16 rows run the router top-k on one GPU block per row, then the expert placement. Same bits. 2: compares with the fused kernel and stops at the first difference (test, same remark). Measured with the other settings of 0.2.0 only. |
| `QE_ROUTER_SPLIT_FAULT` | 0 | test of that check, with `QE_ROUTER_SPLIT=2` only: 1 changes the last bit of one weight, 2 lists one pair twice and loses another, 3 leaves out the last row, 4 does not launch the comparison; the engine must stop with code 3 and `QE_ROUTER_SPLIT=2 FAILED`. Code 4: the fault was never applied, or was not seen. Start only |
| `QE_PF_STRIPES` | 1 with `QE_V15=1`, else 0 | 1: in a prompt pass of two full blocks or more, the shared expert of these blocks is computed in one launch per product instead of one per block (needs the default `QE_PROMPT_OVERLAP` and `QE_HC_ROWS`, and `QE_PF_SHARED_OWN` not 0; not with `QE_PF_EPI=2`, nor in a layer that `QE_PF_HEAVY` takes). Same words. Kept with `QE_PLE_TILES`: together 1.3 % less time on the GPU for prompts read alone in v15. With `QE_V15_DUMP` the default is 0, and 1 is refused. 2: runs both and stops at the first difference (test, start only) |
| `QE_PLE_TILES` | 1 with `QE_V15=1`, else 0 | 1: the PLE convolution of a prompt in tiles of 128 rows. Same words. With `QE_PF_S_PIPE` or `QE_PF_LATE_WAIT` above 0 the default is 0, and 1 is refused. 2: runs both and stops at the first difference (test, start only) |
| `QE_PF_TOPK2` | 1 with `QE_V15=1` and `QE_V15_INDEX=0`, else 0 | 1: prompt blocks of 256 rows and more choose their 512 groups with one warp per row instead of one GPU block per row. Same groups in the same places. Timed in v15 only (2.6 to 2.9 ms less per block that sorts), so it is off in v14 without the settings of 0.2.0. 1 has no effect with `QE_V15_INDEX=1`. 2: runs both and stops at the first difference (test, start only) |
| `QE_PACK_SHORT_ROWS` | 160 | rows of one launch of whole prompts of 17 to 64 tokens that wait together (`QE_PACK_SHORT`), 160 to 512; those of 65 to 128 tokens take the larger of 256 and this value; up to 16 tokens the limit stays 64. Same words: every member keeps the plan of the first one. `QE_PACK_SHORT=2` reads every member again alone and stops at the first difference with code 1; at the end `QE_PACK_SHORT_ROWS_CHECK` counts the members of launches wider than the default allows, code 3 if there were none, and the line `QE_PACK_SHORT_ROWS=` gives them for each of the two groups of lengths: both must have been compared if their limit was raised at any time (above 160 rows for the first, above 256 for the second), else code 3 (17 to 32 and 33 to 64 tokens, never in the same launch, are counted together: send a burst of each). Same value on both ranks. Measured with the other settings of 0.2.0 only. |
| `QE_PACK_SHORT_FAULT` | 0 | test of that check, with `QE_PACK_SHORT=2` only: 1 gives the launches above 160 rows (prompts of 17 to 64 tokens) the plan of 128 rows, 2 gives those above 256 rows (65 to 128 tokens, `QE_PACK_SHORT_ROWS` above 256) the plan of 40: other kernels for the experts; the engine must stop with code 1 and a line `PACK_SHORT FAILED` where `words` is not 0. Code 4: never applied, or not seen. Start only |
| `QE_RX_SPLIT` | 0 | 1: with `QE_RDMA`, a sum of prompt rows larger than one packet (experts above 160 rows, attention and recurrence above 320) goes as several packets of the direct exchange instead of NCCL. Same words. Not in the passes that compute and exchange at the same time (`QE_PROMPT_OVERLAP`, 2,048 rows and more). These sums then fall under `QE_RDMA_TIMEOUT_MS`. Without the direct exchange it changes nothing, and the start says so. Same value on both ranks. Measured with the other settings of 0.2.0 only. |
| `QE_RDMA_RAILS` | 1 | 2: a packet of the direct exchange of at least `QE_RDMA_RAILS_MIN` KiB crosses on both PCIe functions of the network card, half on each. Same words: only the transport changes, no kernel does. Second function: `QE_RDMA_DEV2`, else the first entry of `NCCL_IB_HCA` that is not the first function. Missing, not connected, or not carrying the data of the self-test: both ranks keep one function and say `QE_RDMA_RAILS HAS NO EFFECT`. Lost in service: both ranks stop, as for the first one. Same value on both ranks. May change, and alternate from one step to the next, in a running server started with 2 (`QE_HOT_OPTIONS`). `exacta comm X X` then also times one exchange on one and on two functions. Measured with the other settings of 0.2.0 only. in this form |
| `QE_RDMA_RAILS_MIN` | 64 | KiB from which a packet is split, 16 to 2560 |
| `QE_RDMA_RAILS_CHECK` | 0 | 1, with `QE_RDMA_RAILS=2`: the sender adds a digest of every split packet; right after each exchange a second kernel reads both slots again and compares the result and the digest (test, slow, start only, not with `QE_GRAPH_RX=1` nor `QE_FUSE_AB`). The flag is raised as without the check. A difference stops the engine with code 3; code 3 too when nothing was compared, or not every split exchange. `exacta comm` then checks the words and times nothing |
| `QE_RDMA_RAILS_FAULT` | 0 | test, start only. With the check: 1 the end of the second half is not sent, 2 the flag does not wait for the second half, 5 to 7 one bit of a result is changed before the check (a sum, rows of the peer, an exchange drained late); the engine must stop with code 3 and `QE_RDMA_RAILS_CHECK FAILED` (the other rank may stop on `QE_RDMA_TIMEOUT_MS`). Code 4: never applied, or not seen. Without it: 3 the self-test refuses two functions, the engine then serves on one (code 4 if there was no second function to refuse, or no direct exchange left); 4 the second queue pair is lost at the first exchange in service, both ranks must stop |
| `QE_PF_SEGS` | 0 | 1: the convolution and the recurrence of a prompt pass are launched for the sequences of the pass, not for every slot. Same words. 2: also reads on the device that the lines left out are empty, and stops with code 3 if not (test, start only). `QE_PF_SEGS_FAULT=1`, with 2: one sequence too few. Measured with the other settings of 0.2.0 only. |
| `QE_MTP_KV` | 1; 0 with `QE_V15=1` | 1: while a prompt is read, the pieces of more than 64 tokens (and of more than `QE_GEMM_ROWS`) that only fill the caches of the draft layer compute the columns those caches keep, and no others (640 of 5,248 on two machines). Same bits; measured in v14 only, so it stays off with `QE_V15=1` until its words are compared there. 2: also runs the whole projection and stops at the first difference (test, start only) |
| `QE_MTP_KV_FAULT` | 0 | test of that check, with `QE_MTP_KV=2` only: 1 takes the split of the sums that the reduced matrix would choose alone, 2 copies a wrong row; code 3 when it is seen, code 4 when it changed nothing or was not seen (1 changes nothing on pieces where both splits are the same). Start only |
| `QE_ROW_FEW` | 4 in v14, 0 in v15 | 1 to 15: with that many running requests or fewer, the number of drafts is decided row by row and goes up to four; 0: the rule of before, which compares steps of 16 rows only, so that one or two requests always get one draft each. Same answers, only the speed changes. Measured in v14, 4 against 0, with 1 to 4 requests: code +13.5 %, reasoning +16.4 %, French and English prose +1 to +10 %. Off by itself with another `QE_ROW_POLICY`, or a `QE_SAT_MTP` other than 3 |
| `QE_ROW_REPEAT` | 0 | 1: in the steps decided by `QE_ROW_FEW` (needed, above 0), the text itself also gives drafts: what followed the longest earlier copy of the last tokens (3 to 32, within 65,536), up to seven drafts for a request, instead of those of the draft head or after them. Their chance is measured for each request, at every step. Same answers, only the speed changes; meant for edits of files and agents. Seven drafts need one of the first eight slots, four elsewhere; with `QE_SLOT_KEEP=1`, add `QE_SAT_SNAP=7` (about 150 MB with 64 slots) to have seven everywhere. Measured in v14 with 1 to 4 requests: edits of files +29.5 %, agents +1.3 % where +2 % was asked, texts that do not repeat -0.6 %. So it stays off |
| `QE_MTP_HEAD1` | 0 | 1: the draft logits of a step come from one launch for all its rows, instead of one per eight rows. Same bits. 2: compares every logit with the old head and stops at the first difference (test, start only) |
| `QE_MTP_HEAD1_FAULT` | 0 | test of that check, with `QE_MTP_HEAD1=2` only: 1 changes the last bit of one logit, 2 leaves out the last block, 3 does not launch the comparison; code 3 and `QE_MTP_HEAD1=2 FAILED`. Code 4 as above. Start only |
| `QE_GDN_DEFER` | 0 | 2, 3 or 4: a decode step writes the recurrent states of a slot to memory every that many steps only; in between, the updates stay as records that the next steps replay. Same bits. Needs `QE_GDN_REPLAY=1` and snapshot space for every slot (`QE_SAT_MTP` above 0), refused at start otherwise. Same value on both ranks. 4 in the settings of 0.2.0 above: 2.9 % more tokens per second with 64 conversations |
| `QE_GDN_DEFER_CHECK`, `QE_GDN_DEFER_FAULT` | 0, 0 | 1: the kernel of the option off also runs on its own states after every recurrence; outputs, written states and the last state of every sequence are compared and counted, exit 3 at the first difference (test, slow, one more copy of the states, reserved at the first decode step; the row policy then keeps its starting costs, and speed means nothing). FAULT 1 to 4 damages one record, one write or one read, once: the check must stop. At a normal end the exit code is that of the four option checks, see `QE_WAVES_CHECK`. |
| `QE_HC_PARTS` | 0 | 1: each HC mixer of a target decode step runs its down projection in 1 to 4 parts by rows, and one up projection for all rows. Same bits. The number of parts comes from a table by row count. Works with `QE_HC_DECODE`, `QE_ROW_PAD` and step alternation; refused with `QE_SIMT_HC=1`, `QE_HC_PAIR` other than 4, `QE_FUSE_UP=0`, `QE_FOLD16` without 3, `QE_ROWBLOCK_R` other than 4. Prompts and draft passes are not changed. 1 in the settings of 0.2.0 above: 0.7 % more tokens per second with 64 conversations, all of it on reasoning |
| `QE_HC_PARTS_TABLE` | computed | `measure`: time 1 to 4 parts and today's kernels at start-up, for every multiple of 16 rows. `32:2,64:2`: use these part counts, today's kernels for the row counts not named |
| `QE_HC_PARTS_CHECK` | 0 | 1: compare every cut mixer with older kernels, stop with code 3 if a word differs or was not compared (test; the row policy then keeps its starting costs, and speed means nothing). 2, 3 and 4 inject an error that must stop the engine. At a normal end the exit code is that of the four option checks, see `QE_WAVES_CHECK`. |
| `QE_MOE_PLAN` | 0 | replaces the launches of `QE_MOE_ILV=1` (decode steps of more than 16 rows, compact whole-expert path) with a number of expert groups and a launch order chosen by row count, heaviest groups first. Same bits. 1: gate/up and down with 64 groups by tiers of 16 from 56 rows, 16 groups from 160 rows; 2: gate/up 64 by tiers of 16 and down 16, from 56 rows; 3: read from `QE_MOE_PLAN_TABLE`. Below the first row count of a plan: production launches. Needs the default MoE options, two ranks, and the compact path at the row counts of the plan (`QE_WHOLE_MAX`, `QE_WHOLE_GAP`, `QE_FUSE_GAP`, `QE_PARITY_ROWS`), else the engine refuses to start; not with `QE_FUSE_AB`, nor with `QE_FUSE_MOE=0` in any variant of a hot request. Without RDMA the engine starts and says that the plan is inactive. Compatible with `QE_ROUTER_SPLIT`, `QE_ROW_PAD` and the step alternation (`ALT:QE_MOE_PLAN=2`). 2 in the settings of 0.2.0 above: 1.0 % more tokens per second with 64 conversations, all of it on reasoning |
| `QE_MOE_PLAN_TABLE` | unset | plan 3: `ROWS:GROUPS/TIER,GROUPS/TIER;...` (gate/up, then down), `ROWS` from 17 and growing, `TIER` ≤ `GROUPS` ≤ 128. Example: `56:64/16,16/16;160:128/32,16/16`. Read at start only |
| `QE_MOE_PLAN_CHECK` | 0 | 1: each planned launch is compared, pair by pair, with the serial production launch; the engine stops with code 3 at the first difference, or if a pass that has a plan did not run it, or at a normal end if nothing was compared (see `QE_WAVES_CHECK`); it does not start without RDMA. An engine stopped by a signal proves nothing by its exit code: look for `check ok` on both ranks (test, slow). Start only |
| `QE_MOE_PLAN_FAULT` | 0 | test of that check: 1 drops one block of work of the gate/up launches, 2 of the down launches; the engine must stop with code 3. Start only |
| `QE_WAVES` | 0 | launches cut again so that their blocks fill whole rounds of the GPU. Sum of a shape 0 to 3 (up projection of the shared expert in decode steps), 4 (prompt attention in batches of whole blocks) and 8 (prompt HC down projection in 48 blocks). Same bits. The shape can change on a request and alternate; 4 and 8 change on a request only, since prompts always run the first variant. Refused: 1 to 3 with `QE_SIMT` or `QE_ROW_PAD_CHECK`, 4 without `QE_PF_ATTN3` and `QE_ATT6`, 8 without `QE_PF_HC2`. Not measured in the engine yet |
| `QE_WAVES_ROWS`, `QE_WAVES_PV` | 32-256, 5 | row counts where the shape applies, for example `32-64,128`; resident blocks per processor (1 to 6) assumed for the attention batches. Start only |
| `QE_WAVES_CHECK`, `QE_WAVES_FAULT` | 0, 0 | 1: every word of the new launches is compared with today's launch, exit 3 at the first difference; `check ok` must be read on both ranks (test; the row policy then keeps its starting costs, and speed means nothing). FAULT 1 to 4 removes work, the check must stop the engine; 4 needs a row count that leaves rows to today's launch, 100 for example. A difference in a prompt part (4, 8) also ends with code 3 and `WAVES=... check FAILED`; it can come from the warm-up prompt, before `READY`. Start only. **Normal end of a run with one of the four option checks** (`QE_GDN_DEFER_CHECK`, `QE_HC_PARTS_CHECK`, `QE_MOE_PLAN_CHECK`, `QE_WAVES_CHECK`): one line `QE_..._CHECK end: ok` per check and code 0; `FAILED: nothing compared` or `never ran: PART` and code 3; with an injected fault, `FAULT N VOID` (never applied) or `FAULT N NOT SEEN` and code 4, never 0. An engine stopped by a signal gives no verdict |
| `QE_HEAD_COUNT`, `QE_HEAD_COUNT_MIN`, `QE_HEAD_COUNT_WIDEN` | 0, 64, 2 | N: every N-th sampled step of at least MIN rows also counts the logits a certified low-precision head filter would keep, with the bound as is and WIDEN times larger. Counts only, serves nothing; same value on both ranks. Counted steps are slower: they are left out of the row policy's learning, and speed must not be read while this is on |
| `QE_GRAPH_RX` | 0 | 1: a step of 2 to 5 rows runs as one CUDA graph with its RDMA exchanges inside |
| `QE_COUPLED_DRAFTS` | 0 | Gumbel-coupled drafts (experiment; with it a seed no longer fixes the output across schedules) |
| `QE_STEP_STATS`, `QE_ROWSTAT`, `QE_DRAFT_STATS` | off | step timing, step cost by rows, per-request draft statistics |
| `QE_PREFETCH_MB` | 0 | weight prefetch (no gain measured) |
| `QENGINE_NO_GRAPHS` | unset | set: no CUDA graphs |
| `QE_SCORE_CHUNK` | 8 in `score`, 512 in `dump` | positions per step of the offline modes |
| `QE_PROF`, `QE_PROF_ROWS`, `QE_SEGTIME`, `QE_AUX_LAYERS`, `QE_ATT_EXACT`, `QE_GEMM_BENCH`, `QE_BENCH_T` | off | profiling and measurement switches |
| `QE_NO_COMM` | unset | timing experiment: skips the exchanges and gives wrong results. Never set it |

The sources read more variables, for tests and measurements only; they are described where they are read. Comments of the sources that name
`docs/METHODES.md`, `docs/TETE-LARGE-BORNE.md`, `docs/etudes/` or a test such as `dcVt` point to the author's working notes, which are not published.

`QE_ROLE`, `QE_CPUS`, `QE_IMAGE`, `QE_MODEL_DIR_HOST` are read by the container-only path in `deploy/`
(Compose), `QE_OFFLINE_ENV` by `bench/offline_tp2.sh`; several models that take turns on the machines
(`deploy/compose.switch.yml`, `QE_STANDBY`): [`spec/switch.md`](../spec/switch.md), in French.

