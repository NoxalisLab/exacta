# Changelog

## v0.2.2 (2026-12-30)

### Read this before you upgrade

- **The answers to prompts of 64 tokens or fewer change** (chat template included, so questions of one or two sentences). They are still computed in BF16, without quantisation, but as prompts of 65 to 128 tokens always were, and not with
  computations of their own: other roundings, so another word may be chosen somewhere. The same request still gives the same answer, alone or among others. Prompts of 65 tokens and more, and the later turns of a conversation read from a kept
  state, keep the words of v0.2.1. On 210 short prompts, 111 of the answers of 24 tokens were not the same as before; on 92 longer ones, none [measured, 27 December].
  Why: these prompts could not share a pass, so 64 of them were read in 8 groups, one after the other. **`EXTRA_ENV="QE_PASS_SHORT=0"` gives all the words of v0.2.1 back.**
- **The engine changes: run `package/install.sh` again** (README, "Upgrading from v0.2.0 or v0.2.1").

### Faster

- **Short prompts are read together: `QE_PASS_SHORT=64`, on by default.** Measured on 27 December, three rounds, one engine whose option is changed while it runs:

  | | v0.2.1 | v0.2.2 |
  |---|---:|---:|
  | 64 conversations with short prompts, whole load | reference | **+5.1 % tokens per second** (4.9 to 5.4) |
  | 64 short prompts at once, last first word | 3.36 s | **1.28 s** |
  | 32 conversations, whole load | reference | +3.9 % |
  | 8 running answers while 56 short prompts arrive, longest silence | 2.52 s | 1.08 s |
  | A short prompt alone, first word | 151 ms | 145 ms |
  | Bursts of prompts of more than 64 tokens | reference | the same (0.0 to +0.1 %) |

  The price: once the prompts are read, 0.4 to 0.6 % fewer tokens per second with 32 and 64 conversations (other words, so other drafts).
  Quality, on 1,400 prompts, with a limit written before the test (at most 5 % further from the same model in FP32 on average): +0.1 % [-1.7 ; +2.0]; the first choice is that of FP32 96.14 % of the time, 96.25 % before, 94.98 % for
  Transformers in BF16. These figures come from our development engine, before this version was put together.

### Repaired

- **`install.sh` deleted the sources of the checkout when `QE_DIR` was the checkout itself.** It empties `QE_DIR/src` before it copies the sources there: with one folder for both, the 89 files of `src/` were gone and the
  installation stopped (`git checkout -- src` brings back what was committed). It now looks first, whatever the path or the link that leads there, and refuses before anything is written; `install.sh --check` says it too.
  A `QE_DIR` that both machines share (NFS) failed in the middle with a message about NCCL: it is refused with the reason. There since v0.1.x. (`tests/install_dirs_test.py`)
- **`QE_COMMON_START`: a beginning just read for several agents could be dropped before it had served them**, when the table of kept states is full. A full table first gives up a state that a single conversation has outgrown, and a new
  beginning looks like one until a second agent has gone on from it. It now keeps its rank, the oldest first, like the beginnings that several conversations extend. Only which state is kept changes, never a word of an answer; nothing changes without
  `QE_COMMON_START`.
- **`QE_COMMON_START`: a group that came back all at once could read its beginning again, each agent on its own.** The front takes for granted that the engine still keeps a beginning until an answer says otherwise. When
  the table of kept states had been filled by others in the meantime, a whole group was sent before the first of these answers. It now follows which of the states kept (`QE_PREFIX_ENTRIES`) were used last, and a beginning that should
  be gone is asked for again. Where the engine still had it, that costs the 129 tokens read behind it. Same answers; nothing changes without `QE_COMMON_START`. (`tests/server_start_test.py`)
- **A request with `max_tokens`, `max_completion_tokens`, `qengine.drafts`, `top_k` or `stop` of a wrong kind (a text where a number is needed) got no answer at all**: its connection was closed. It now gets an error 400 that says so. The same for a `stream_options` that is not an object, whose connection was closed once the answer had begun, and a `temperature` that is
  not a finite number is refused by the front. The service went
  on in both cases. (`tests/server_words_test.py`)
- **With 64 clients at once, a request could be refused with 503 `server busy` though nobody waited.** The front takes 64 requests at a time (`QE_MAX_QUEUE`), and gave a place back just after it had sent the end of an answer. A client that asks its
  next question as soon as it has read that end could arrive before: 1 or 2 questions of 218 in a trial with 64 clients on a PC, without a GPU. The place is now given back when the engine is done with the request, before the end of the answer is sent. The limit is the same, 64
  requests at most, and no word of an answer changes. There since v0.1.x. (`tests/server_queue_test.py`)
- **The engine's own line protocol (`exacta serve`, its standard input).** Not reachable through the HTTP front: it numbers the requests itself and never sends `PING`. Only a program of yours that starts the engine and writes to it is concerned.
  Two requests with the same id at the same time had their tokens mixed under that id: the second is now refused, until the first has ended. `PING` lines sent without a pause could hold a request back for as long as they lasted: at most 1,024 lines are now read before each step.

### Test of this release

On the two machines, on 30 December, before it was published: the files of this release but the documents (`.md`), byte for byte, and but the references of `tests/references/pass_short/`, which this test recorded. Every point passed, every step at the first try.

- **Installations.** v0.2.1 brought to v0.2.2 in the same folder, with the same `exacta.conf`; v0.2.2 in an empty folder, the engine built from nothing. Ready 169 to 174 s after `start.sh`, 35 s from an image of the weights. The image of `deploy/` was built.
- **Words.** 218 questions, each alone, among 8 and among 64. The 141 prompts of 65 tokens and more have the words of v0.2.1; 71 of the 77 shorter ones have others. With `QE_PASS_SHORT=0`, all 218 have the words of v0.2.1, and the 96 recorded answers of 13 December are found again.
- **Memory.** 5,236 and 5,738 MB free at the worst moment of 32 prompts of 28,000 tokens together.

### Not tried with v0.2.2

- **The writing of the image of the weights by the package (`package/faststart.sh on`, one file of about 96 GB)**: the disk of our first machine has no room for a second image. The start above used an image written earlier, compared byte for byte with the checkpoint. The script and the code that writes the image are those of
  v0.2.0, file for file.
- The service started by docker compose (its files were only read), and the systemd unit.
- An upgrade from v0.2.0 or v0.1.x, and going back from v0.2.2 to v0.2.1.
- The download of the checkpoint, and a second machine with its own copy of it.
- `exactness_test.py` and `seeded_test.py`.

### Not said with v0.2.1

- `package/faststart.sh` was not played on the machines for v0.2.1, and its page did not say so. Its file is the one of v0.2.0, for which it passed its own test.

## v0.2.1 (2026-12-29)

The engine is the one of v0.2.0, file for file. Only the HTTP front changes. **The answers are the same**, but for requests with `stop` in which a string was missed: their text now
ends before it, with fewer tokens counted and fewer `token_ids`.

**The project is now called Exacta; it was called qengine.** Same project, same repository, new address: <https://github.com/NoxalisLab/exacta>. GitHub sends the old address there. Nothing changes in what is
installed: the files, the binary, the container and the image are named `exacta` since v0.2.0. The served name `"qengine"` (`"exacta"` works too), the field `"qengine"` of the API, `QENGINE_NO_GRAPHS` and the
draft head's repository `noxalis/qengine-mtp2` keep the old name, so that no client and no installation breaks. The entries below keep the name of their time.

### Repaired

- **A service could stay silent for ever.** When the engine says nothing for `QE_STALL_SECONDS` (600), the front kills it and ends, and the supervisor (the systemd unit of the package) starts both
  ranks again. That limit was only looked at by a request that waits for its answer. A request larger than the pipe to the engine (64 KiB, about 14,000 tokens) is written only as fast as the engine
  reads it: if the engine was alive but no longer read, nobody waited for an answer yet, `/health` said `ok`, and all the others waited behind that one. A stop waited too. The limit now also holds for a
  request that cannot be written, and a stop that finds one in its way kills the engine. There since v0.1.x. (`tests/server_stop_test.py`)
- **A stop string could be missed.** The engine gives several tokens at a time. When a string of `stop` came together with the end of the answer, nobody looked for it: it stayed in the text, with what
  followed it, and its tokens were counted. When two strings came together, the first of the list won, not the first of the text. So the same request could end in two different ways, by the chance of how
  its tokens were grouped. The strings are now looked for after each token. Requests without `stop` are not concerned. There since v0.1.x. (`tests/server_words_test.py`)
  Measured on 29 December with our development engine set as v0.2.0 (693 of its 697 kernels are those of v0.2.0, byte for byte), on 70 questions chosen because most of
  their answers end with such a string, asked alone, 8 and 32 at a time: v0.2.0 left it in 134 answers of 252 (53 %), v0.2.1 in none, and v0.2.0 without drafts in none;
  with v0.2.0, 29 questions of 70 did not always end the same way.
  Also: when a stop string begins with a character made of several tokens, the first of these was counted and given in `token_ids`; no longer.
- `install.sh`, `start.sh` and `exacta.conf.example` said that a start takes about 4-5 minutes. It takes about three (README, "Cold start"). Only these three lines of the package change.

### New, off by default

- **The instructions and tools that agents share are no longer read for each of them: `QE_COMMON_START=1024`.** The engine keeps the state of a prompt where that prompt ends: right for the next turn of the same
  conversation, useless to another agent that only has the same beginning. The first agent reads its prompt as before. When a second one comes, the front sees that its prompt begins like an earlier one: unless that prompt itself leaves the state of what they share, it sends that beginning first, as a
  request of its own for one word that nobody gets, and all those that begin so go on from its state, as long as the engine keeps it. Nothing is asked for when nothing is shared, nor for a
  conversation that only goes on, but for one case: a prompt of 15,361 tokens or more leaves no state at all (the longest one, `QE_PREFIX_LEN`, has 14,336), so a conversation that begins with that many was
  read whole at every turn. Now its second turn asks for the longest state, if that saves it 4,096 tokens and no request waits for a place. What it costs: for each beginning, 129 tokens read twice, a request of one token that the prompt
  behind it waits for, and one of the kept states.
  Measured on 29 December, one run of each, side by side, with the same development engine: 64 agents of 4 turns, 32 places. With the same 7,811 tokens in front of every
  agent the whole load takes 426 s instead of 719 (40.8 % less), with 2,901 tokens 460 s instead of 540 (14.9 % less); 512 answers of 512 are those of v0.2.0. vLLM at its
  usual setting, which finds the common beginning by itself, takes 213 s and 193 s: it stays ahead there. Known limit: when the table of kept states (32) is full, the
  engine can drop a new beginning once, before it has served the first agents that wait for it; it is then read again and stays. The load with 2,901 tokens came second,
  with a full table: the beginning served 32 of its 64 first prompts. The load with 7,811 tokens came first, on an almost empty table, the good case (63 of 64); on a full
  table it would take up to about 10 % longer (calculated, not measured). (`tests/server_start_test.py`)

## v0.2.0 (2026-12-29)

The engine changes for the first time since v0.1.3 (2026-12-15): v0.1.4 only fixed the HTTP front. Same model (Qwen4-35B-A3B), same
BF16 arithmetic, no quantisation, two DGX Spark. **None of the options that are on by default changes a word of an answer.**

### Read this before you upgrade

- **32 places instead of 4** (`SLOTS=32`, `MAX_CONTEXT=32768`; the sources allow 64, v0.1.x allowed 8). With more than 4 requests at once,
  part of any gain over v0.1.4 comes from the places alone. The two parts are given separately below. More places reserve more memory at start,
  on each machine: about 15.5 GB of contexts instead of 1.9 GB (calculated). `SLOTS=4` gives the old number of places back.
- **About 30 GB more memory in use on each machine.** Available while serving: 36 to 38 GB with v0.1.4, 5.9 to 7.2 GB with 0.2.0 before its longer kept states. With 8 places
  on both sides: 33 to 35 GB, then 19 to 21 GB. The machine must be free of anything else; the least seen under 32 prompts of 28,000 tokens is 4.7 GB (with the settings of 0.2.0).
- **The same prompt sent again word for word starts later: 0.18 to 0.30 s instead of 0.06 s.** The memory of whole prompts is off
  (`QE_PROMPT_CACHE=0`, 4 GB per machine); the prefix memory answers from the last block of 1,024 tokens. `QE_PROMPT_CACHE=32` turns it on again.
- **Long conversations are kept up to 14,336 tokens** (`QE_PREFIX_LEN=14336`, 8,192 before): the next turn starts from the kept state and reads only what comes
  after it. Conversations that grow to 30,000 tokens end sooner: whole load -28.3 % of the time with 32 agents, -24.3 % with 8, -15.8 % with one. 296 answers
  out of 296 identical in each run (32 places, two rounds, against the same engine with 8,192).
  **The price:** with 32 agents whose prompts all stay under 8,192 tokens there is nothing to win (whole load 0.4 % longer), and the median first word came
  6.3 % later on average: 14.9 % later in the worst round, 1.7 % sooner in the other, for the same number of tokens read. `QE_PREFIX_LEN=8192` gives the old length back.
  **Memory:** 6,057 MB still available on the first machine and 4,736 MB on the second at the worst moment, for 4,096 asked. `QE_SNAP_ONE=1` pays for a part of
  it: 1,440 MiB of states that nothing read are no longer reserved on each machine.
- **A request that arrives alone starts about 14 ms later** [calculated: 54 ms measured against v0.1.4 before the last change, of which that change
  gives 40 back]. An idle engine now waits for the other requests of a burst, 50 ms at most, and stops waiting 10 ms after the last one
  (`QE_BURST_QUIET_MS=10`); v0.1.4 did not wait. `QE_BURST_MS=0` removes the wait; tried with `QE_ANNOUNCE_MS=50`, it was
  refused: a burst of 16 prompts starts later (median first word +8.7 %), and so do 16 prompts sent 3 ms apart (+3.4 %).
- **One conversation alone is slower than with v0.1.4: -1.7 % tokens per second in one test, -1.9 % in another.** Both were measured with the whole wait of 50 ms;
  without the wait, -0.7 %. With `QE_BURST_QUIET_MS=10`, about -0.9 % [calculated, not measured]. Known cause of what is not the wait:
  settings that help when many answers run together cost 2.4 % (reasoning) to 2.7 % (code) per word when there is a single row; which of them is not known
  yet. 0.2.0 wins most of it back with better drafts (6 to 7 % fewer steps). A repair is being prepared for the next version.
- **With 32 agents a conversation takes about 2 % longer in all, and answers no longer freeze** (see "Answers and long questions").
  `QE_SERIES_MAX=0` gives the old order back.
- **The files are now named `exacta`, the project keeps the name qengine**: `package/exacta.conf`, the binary `exacta`, `server/exacta_server.py`, the container and image
  `exacta`, the unit `exacta-head`. `QE_*` variables, `"model": "qengine"` and the `qengine` key of the API do not change. Make a new `exacta.conf` from the example: with an old
  `qengine.conf` as it is, the service keeps 4 places and the old runtime image, which holds the front of v0.1.4 (README, "Upgrading from v0.1.x").
- `QE_DEFAULTS=0` takes none of the settings that `serve` now chooses by itself (list and values of before: `docs/CONFIGURATION.md`, "Settings that `serve` takes by itself").

### Many conversations

- Up to 64 answers computed together (with `SLOTS=64`; 32 as the package comes), with drafts, and a number of drafts chosen from the measured cost of each width (`QE_ROW_POLICY=9`).
- Corrected starting costs of the widths: +9.3 % on long answers with 64 conversations, 598 then 654 tokens/s with 64 places (the package starts with 32); 5,376 answers out of 5,376
  identical (against the same engine with the old costs).
- Eleven options that share or shorten work while prompts are read and answers written, together: first word of a burst +3.5, +3.4 and
  +3.3 % faster with 16, 32 and 64 requests; long answers +4.5 % with 32 conversations, not separated from noise with 64; 2,496 answers out of 2,496
  identical (64 places, against the development engine of the bench, not against v0.1.4).
- The two functions of the network card carry one packet together (`QE_RDMA_RAILS=2`): 4.35 ms less per step with 64 conversations and 64 places.
  A machine with one function keeps one and says so at start.

### Few conversations

- An idle engine stops waiting for a burst 10 ms after the last request (`QE_BURST_QUIET_MS=10`): first word of a short prompt alone 148 then 108 ms, of
  prompts of 742 to 7,145 tokens 39 to 60 ms sooner. Bursts of 16, 32 and 64: no loss, +0.1 to +1.1 %. Same words (four pairs, 64 places, the
  same development engine without and with it).
- Up to four conversations, drafts are decided row by row (`QE_ROW_FEW=4`): +13.5 % on code and +16.4 % on reasoning with 1 to 4 requests (against
  the development engine without it).

### Answers and long questions

- Several prompts are read in one pass, whole blocks and tails together, and a conversation starts again from the state of its last block of 1,024 tokens.
- After two passes of prompts the engine gives a step to the running answers, even in the middle of a question. With 32 agents: longest silence of an
  answer 56.4 s before, 2.9 s now; first word of the second turn 3.0 then 1.6 s; first word of the first turn 26.7 then 27.4 s; total time +2.0 %.
  The words are the same, but the test's own verdict is that this setting does not hold two limits written before it: total time +2.00 % with 32 agents (limit 1.9 %),
  and with 8 agents the first word of the first turn comes 0.56 s later, +7.57 % (limit 4 %). It is on by default because the owner of the project chose it
  with both numbers in hand, not because the test accepted it. `QE_SERIES_MAX=0` turns it off.

### Service

- The fixes of v0.1.4 are kept: an answer cut by the end of the service is never returned as a finished one, SIGTERM stops cleanly
  (`tests/server_stop_test.py`, 39/39).
- `package/stop.sh` says "stopped" only when both engines have really ended and given their memory back, so `start.sh` can follow at once. The wait
  is bounded (`STOP_WAIT`, 45 s); past it, the engine that still ends is named and the exit code is 1. The same when docker or the worker does not answer.
- `package/stop.sh` stops only what this `start.sh` started: the container and the process that it wrote down. Before, on the worker, it ended every
  engine of the same binary, also one started by hand. **Upgrading: stop the service with the `stop.sh` it was started with, before you replace the package.**
- A client that closes its connection ends its generation within half a second, also while it waits for its turn.
- Streamed reasoning is shown at once: the front held back the last 7 characters of the thinking part, always, in case they began `</think>`. It
  now holds back only an end that does begin it. Same characters, earlier; the first words of a reasoning answer no longer wait for a second or a
  third step (`tests/server_words_test.py`). Measured (832 answers the same, no wave slower by more than 2 %): median first word of the
  reasoning 1.37 to 1.17 s with 32 agents, 2.4-2.5 to 1.7 s with 64 (64 places). **The test refused it**: the limit written before it for 32 agents was 1.1 s,
  and 1.17 s was measured. It is in this version because the owner of the project chose it with that number in hand, not because the test accepted it.
- Python's full collections leave alone what the front loaded at start (`QE_GC_FREEZE=1`). All the answers were once held for
  about 0.7 s: seen on the machines, one full collection of 670 ms holds the whole front. `QE_HTTP_TRACE=1` (bench only, off) writes the times of each request.
- Listen backlog of 256 (`QE_HTTP_BACKLOG`). 0.1.4 kept 5 connections waiting: when tens of clients connected at once, some were reset ("Connection
  reset by peer") and got an error unless they tried again.
- Off, and never turned on by itself: fast start from an image of the weights (`QE_WEIGHTS_IMAGE`), ready after 20 to 34 s instead of 159 to 177 s in the tests that
  compare the two. It
  takes one more file of about 96 GB on the head's disk. `package/faststart.sh on` checks the room, asks, writes it, checks every byte and turns it on;
  `off` deletes it (README, "Fast start").
- **Known weakness, found on 29 December 2026 by reading the code, shortly before this release; v0.1.x has it too.** If the engine freezes without exiting while no answer
  is in progress, and the next request is larger than the pipe between the front and the engine (64 KiB, a prompt of about 14,000 tokens on our texts), the restart after 10
  minutes never comes and the service has to be restarted by hand. No word of an answer is concerned. Repaired in v0.2.1.
- **Known defect, found on 29 December 2026 after this release; v0.1.x has it too.** The engine gives several tokens at a time. If a string of `stop` comes in the same group as
  the end of the answer, nobody looks for it: it stays in the text, with what follows it, and its tokens are counted. If two of them come in the same group, the first of the
  list wins, not the first of the text. Requests without `stop` are not concerned. Repaired in v0.2.1.
- `WARMUP` in `exacta.conf` (`QE_WARMUP`): 1 as before; 2 says ready first and tries the engine out behind, while nobody asks. 2 was tried
  with the image of the weights and its test refused it. From the order to start, the first word came 1.09 to 1.74 s sooner, 1.5 s asked every time;
  one piece of the warm-up held the engine for 908 ms, 800 allowed. A question sent as soon as the engine says ready waits 0.7 to 0.8 s longer than with 1.
- Off by default, documented: change of model without a cold start
  (`QE_STANDBY=1`), the v15 arithmetic for prompts (`QE_V15=1`: BF16 too, but other words than v14).

### Measured against vLLM (2026-12-28 and 2026-12-29)

Corrected on 29 December, after the release: the second runs of vLLM were played that morning.

**As installed, qengine gives more tokens per second than vLLM with 1, 8 and 32 conversations, and fewer with 64. Set to 64 places, qengine and vLLM are level with 64 conversations.
The first word comes later than with vLLM in every test of it below.** This holds against both settings of vLLM below.

Two DGX Spark, each engine alone, three rounds in turn on 28 December, same texts, rules written before the measure; the marked rows also use two later sessions of vLLM. vLLM has 64 places in both settings:

- *FP8 caches*: with an NVFP4 copy of the head for its drafts. It holds its caches in fewer bits than qengine, which has nothing below BF16. In the three rounds it
  was faster than the other setting, or level, on every line that has both, except 32 conversations with long answers (0.5 % less).
- *Equal precision*: the same, with BF16 caches. The drafts of vLLM use an NVFP4 copy of the head; it only proposes: by construction the BF16 head
  checks every token (not measured here).

**The rows marked (1), (2) and (3): other settings of vLLM.** In the three rounds both settings of vLLM ran with `--disable-flashinfer-autotune`. The [vLLM page for this model](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
says to remove it "for the best prefill speed", that is to read prompts faster, and advises other options. So we measured vLLM again, alone, with the same texts, in the evening of 28 December
and in the morning of 29 December. By a rule written before that measure, the column with FP8 caches takes, at each load, the best of the settings of vLLM that have two runs, as soon as it gains 1 % on the setting of the three rounds,
even where that gain is not separated from the noise between runs. That favours vLLM: no single setting gave all of these numbers. Where none gains 1 %, the number of the three rounds stays: 8 conversations and 64 long answers.
Compared with the three rounds alone, six loads of eight change against FP8 caches, all eight at equal precision. No row goes from ahead to behind, or the other way; one goes from ahead to level (4).

| Load, FP8 caches | three rounds | same setting, again | (1) without the option | gap | | (2) without it, drafts drawn at random | gap | |
|---|---|---|---|---|---|---|---|---|
| 1 conversation, first word | 0.142 s | 0.141 s | 0.141 s | +1.3 % | not separated from noise | 0.144 s | -1.8 % | not separated from noise |
| 1 conversation, tokens/s | 73.5 | 73.4 | 74.0 | +0.8 % | level within 2 % | 74.3 | +1.2 % | **faster** |
| 8 conversations, tokens/s in all | 227.8 | 229.9 | 230.9 | +0.5 % | level within 2 % | 231.6 | +0.9 % | level within 2 % |
| Burst of 16 prompts, last first word | 3.48 s | 3.48 s | 3.39 s | +1.7 % | not separated from noise | 3.44 s | +1.3 % | not separated from noise |
| Burst of 32 prompts, last first word | 6.88 s | 6.91 s | 6.71 s | +3.0 % | **faster** | 6.76 s | +2.1 % | not separated from noise |
| Burst of 64 prompts, last first word | 13.95 s | 13.87 s | 13.58 s | +2.1 % | not separated from noise | 13.59 s | +2.2 % | **faster** |
| 32 conversations, long answers, tokens/s in all | 476.5 | 478.2 | 482.4 | +1.2 % | not separated from noise | 488.4 | +2.3 % | **faster** |
| 64 conversations, long answers, tokens/s in all | 656.8 | 656.4 | 651.7 | -0.5 % | not separated from noise | 661.8 | +0.7 % | not separated from noise |

Two runs of each new setting, 4 of the setting of the three rounds played again. Each run is compared with that setting in its own session: two numbers that look equal here can have a gap. +: vLLM is faster than with that setting.
With the numbers of the three rounds alone, the first table below would say: first word of one conversation, behind, the wait is 17 % longer; 1 conversation, ahead, 54.6 % more; burst of 16 prompts, behind, the wait is 11 % longer; burst of 32 prompts, behind, the wait is 11 % longer; burst of 64 prompts, behind, the wait is 47 % longer; 32 long answers, ahead, 9.9 % more.

- (1) *Without the option*, two runs: faster by 1 % or more on: first word of one conversation 1.3 %, burst of 16 prompts 1.7 %, burst of 32 prompts 3.0 %, burst of 64 prompts 2.1 %, 32 long answers 1.2 %. Separated from the noise between runs: burst of 32 prompts.
- (2) *Without the option, drafts drawn at random* (`"draft_sample_method": "probabilistic"`), two runs: faster by 1 % or more on: 1 conversation 1.2 %, burst of 16 prompts 1.3 %, burst of 32 prompts 2.1 %, burst of 64 prompts 2.2 %, 32 long answers 2.3 %; slower by 1 % or more on: first word of one conversation 1.8 %. Separated from the noise between runs: 1 conversation, burst of 64 prompts and 32 long answers.
- *3 drafts, with graphs for prompts up to 8,192 tokens* (`"num_speculative_tokens": 3`, `--compilation-config.max_prefill_cudagraph_capture_tokens=8192`), one run: slower at all eight loads, by 3.4 to 8.0 %, than the better of the setting of the three rounds and (1). By the rule it was not played again.
- *`--use-replayssm`* (with `--mamba-backend=triton`): refused by our image of vLLM as long as drafts are on: "GDN ReplaySSM does not support speculative decoding yet". Not tried without drafts.
- NVFP4 caches, which the page advises first, were not tried: the page asks for another image of vLLM than ours.
- **qengine was not played again.** In the marked rows the gap joins two sessions: the gap of the three rounds, corrected by the gap between the two settings of vLLM. So it is not exactly
  the ratio of the two numbers shown: they are up to 1.5 points apart. The setting of the three rounds, played again, gave what it had given (inside their range, widened by 1 %).
- (3) *Equal precision*, measured again in the morning of 29 December without the option, two runs, with 1 and 8 conversations too. At the five loads that the three rounds have too, vLLM is better than it was there, and the new number takes the place of the old one. The old ones, measured with the option: burst of 16 prompts 3.58 s (qengine behind, the wait is 8 % longer); burst of 32 prompts 7.10 s (qengine behind, the wait is 8 % longer); burst of 64 prompts 14.31 s (qengine behind, the wait is 43 % longer); 32 long answers 478.9 tokens/s (qengine ahead, 9.3 % more); 64 long answers 651.5 tokens/s (qengine behind, 20.2 % less). The two columns of vLLM come from different sessions: they are not to be compared with each other.
- (4) **With 64 places and 64 conversations we write level, not ahead**, though the rule says ahead by 2.6 %, against the setting of the three rounds. Against drafts drawn at random it is 1.8 % more
  [calculated the same way], not separated from the noise between runs: too little to be called a lead. At equal precision these drafts were not measured; we write level there too.

1. *The package as it is installed: 32 places of 32,768 tokens.*

| Load | qengine, 32 places | vLLM, FP8 caches | vLLM, equal precision | qengine against FP8 caches | at equal precision |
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

With 64 conversations, 32 of them wait for a place: that is where the 11 s and the 20.52 s come from.

2. *Set to 64 places of 14,336 tokens* (`SLOTS=64`, `MAX_CONTEXT=14336`).

| Load | qengine, 64 places | vLLM, FP8 caches | vLLM, equal precision | qengine against FP8 caches | at equal precision |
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

- **Measured without `QE_BURST_QUIET_MS=10`, `QE_PREFIX_LEN=14336` and `QE_SNAP_ONE=1`**, which came after. With the first, the first word with one
  conversation would come at about 0.125 s [calculated, not measured]. The prompts of these tests are short (1,300 tokens in the bursts, less in the others) and none goes on from an
  earlier one: they say nothing of conversations that grow.
- 7,632 answers of qengine, all the same as those of the reference (v14, the arithmetic that prompts use by default): 2,640 in the morning, 2,496 in the
  afternoon for each number of places. The answers of vLLM are not compared: another program, other words.
- 64 places of 16,384 tokens were tried first and given up: 3,563 MB were left on the second machine, for 4,096 asked. With 14,336: 5,935 and 5,591 MB,
  before the three settings above.
- vLLM with a draft head in BF16 too was played for one round only: no verdict, no figure here.
- In the three rounds the lines with 1 and 8 conversations were measured in the morning of 28 December, the others in the afternoon. That morning test had the other lines too, as installed
  and against vLLM with FP8 caches, with the same verdicts: 523.3 and 517.9 tokens/s, bursts 3.81, 7.60 and 20.58 s.
- In the afternoon a monitoring connection was open on the first machine: every 8 s it read a small file, during the end of the first run with 64
  places and the whole first run with 32; then another one, every 2 s, during all the runs that followed. Nothing was measured again for it: the rules
  written before do not ask for it, and this was decided before any speed was read.

### Measured against v0.1.4 as published (2026-12-27)

Two DGX Spark, three rounds, each version started by its own `start.sh`, same texts, no environment variable. v0.1.4 and 0.2.0 gave the same words
for 1,392 answers out of 1,392. **0.2.0 was measured before later changes: the front that shows the reasoning at once,
`QE_BURST_QUIET_MS=10`, `QE_PREFIX_LEN=14336` and `QE_SNAP_ONE=1`.** With the second of them a lone first word comes 40 ms sooner than in the first table (measured on the development engine).

1. *Packages as they are, 4 places against 32.* With more than 4 conversations, part of the gap comes from the places, not from the engine.

| Load | v0.1.4 | 0.2.0 | 0.2.0 is |
|---|---|---|---|
| 1 conversation, tokens/s | 115.8 | 113.6 | **1.9 % slower** (1.7 % in another test; cause: "Read this before you upgrade") |
| 1 conversation, median first word | | 54 ms later | **later** |
| 8 conversations, tokens/s in all | 186.9 | 291.7 | 56 % faster |
| 32 conversations, tokens/s in all | 190.4 | 516.0 | 2.7 times as fast |
| 64 conversations, tokens/s in all | 191.0 | 517.4 | 2.7 times as fast |
| Burst of 16 prompts, last first word | 18.7 s | 3.95 s | 4.7 times as fast |
| Burst of 32 prompts, last first word | 39.3 s | 7.60 s | 5.2 times as fast |
| Burst of 64 prompts, last first word | 79.6 s | 20.9 s | 3.8 times as fast |

2. *8 places on both sides, the most v0.1.4 can have.* Only this table says what the engine itself gains.

| Load | v0.1.4 | 0.2.0 | 0.2.0 is |
|---|---|---|---|
| 8 conversations, tokens/s in all | 207.3 | 271.9 | 31 % faster |
| 32 conversations, tokens/s in all | 207.5 | 266.1 | 28 % faster |
| 64 conversations, tokens/s in all | 208.2 | 266.4 | 28 % faster |
| Burst of 16 prompts, last first word | 16.1 s | 6.89 s | 2.3 times as fast |
| Burst of 32 prompts, last first word | 35.4 s | 16.7 s | 2.1 times as fast |
| Burst of 64 prompts, last first word | 73.7 s | 36.8 s | 2.0 times as fast |

- **One conversation is the case where 0.2.0 loses.** In this test the first word waited 50 ms for a burst; the package now waits 10
  (first point of "Read this before you upgrade" about lone requests). On code each token also takes 0.9 % longer
  (8.17 then 8.24 ms); on reasoning it does not. What is known of the cause: "Read this before you upgrade".
- The package starts with 32 places. With 64 conversations, 32 of them wait: 64 give no more tokens per second than 32. With 64 places
  qengine gives more there than with 32 (673.7 against 520.0 tokens/s): second table of "Measured against vLLM". `SLOTS=64` with a smaller `MAX_CONTEXT` is a setting of the site, and
  the numbers of this page measured with 64 places do not describe the package as it comes.
- The front of v0.1.4 reset connections when many arrived together: 137 in 90 waves with 4 places, 189 in 42 waves with 8; 0.2.0 reset none. The client
  used here tried again after 0.1 s and its clock did not stop. Without the time lost, burst of 64: 3.8 times as fast (packages), 2.0 (8 places).

### Test of this release

Two DGX Spark, 2026-12-28. The package was installed by its own `package/install.sh --no-fetch` in a new folder, engine built from these sources
(`sources_sha256` ce9096d1...a579d4977), package configuration (32 places of 32,768 tokens, mtp2).

- 448 answers under load (bursts of 16, 32 and 64 prompts, code and reasoning with 32 and 64 conversations, 32 prompts of about 28,000 tokens), 29 prompts read together or continued
  from a kept state, and 96 answers with 32 and 64 requests at once: all those of the reference (v14). The 96 are compared with the files of `tests/references/`: all 24
  greedy ones and 12 of the 24 seeded ones.
- The 39 settings are taken by both ranks, none given up; the wait for a burst ended early 51 times.
- Memory at the worst moment, under the 32 prompts of 28,000 tokens: 4,887 MB available on the first machine, 5,877 MB on the second.
- The choice "many agents" (64 places of 14,336 tokens), installed and started the same way: 64 answers of 64 in three waves of 64 long prompts, 5,713 and 4,595 MB available
  at the worst moment, 8 answers asked again alone with the same words.
- Ready 173 and 161 s after the start. With 36 requests running or waiting, `docker stop` ended in 3.3 s and `package/stop.sh` in 7.7 s: every client was told (18 got 503,
  18 streams an error event), exit code 0, nothing left on either machine.
- `package/faststart.sh`, `stop.sh` and the refusals of `start.sh` passed a separate test on the machines the same day.
- `tests/server_stop_test.py` and `tests/server_words_test.py`: all checks pass.

**The whole installation, from nothing.** Played on 2026-12-29 on commit 98aa21e5, the one tagged v0.2.0, before it was published: a clone of this repository, an empty
home folder, no account, `install.sh` without option, images built without cache. **Every point passed, every step at the first try.**

- 681 s for `package/install.sh`: sums of the checkpoint (already on the disk), draft head downloaded, NCCL from the wheel, engine built, runtime image from
  `package/Dockerfile.runtime`. Ready 124 s after `package/start.sh`, the checkpoint having just been read in full by its checks (expect about three minutes otherwise), 39 settings of 39 on both ranks.
- `tests/reference_test.py`: 96 answers of 96. `api_test.py`, `server_stop_test.py`, `server_words_test.py`: all checks pass. `package/stop.sh` left nothing running.
- `deploy/`: the image built in 311 s, no library missing; the compose files are read by Docker without error.
- **A first run, on 2026-12-28, was refused by its own rule, on one point**: our two machines read the checkpoint in one folder shared over NFS, `fetch.sh` said so, and the test only knew of two
  copies. The rule, changed before the second run, asks for a proof that the folder is really shared, and that the second machine finds every sum right.
- **Not played:** a second machine with its own copy of the checkpoint (the copy by `rsync` and its check), the download of the checkpoint itself, the service started by
  docker compose, the systemd unit, `exactness_test.py` and `seeded_test.py`.

## v0.1.4 (2026-12-24)

Fix in the HTTP front (`server/qengine_server.py`) only. The engine, its settings, its outputs and its speed
are those of v0.1.3.

- **An answer cut by the end of the service is no longer returned as a finished one.** When the engine ended
  while requests were running, v0.1.3 could return the part already generated with `finish_reason: "stop"`
  (and `[DONE]` in a stream), exactly like a complete answer; in the other cases the connection closed without
  a message. Now a request with nothing sent yet gets HTTP 503 (`"type": "unavailable"`) and can be sent again;
  an open stream ends with an `error` event of code 503, without `finish_reason` or `[DONE]`. The same holds
  for requests still waiting for their turn. Answers ended by the model, by a stop string or by `max_tokens`
  are unchanged.
- SIGTERM (`docker stop`, systemd) now stops the service cleanly: new requests get 503, running ones are told
  as above, the engine exits, exit code 0. While the model is loading, the stop is immediate.
- `/health` answers 503 with `"status": "stopping"` during the stop.
- New `tests/server_stop_test.py`: the real front with a fake engine; no model, no GPU, about 20 seconds.

If you use v0.1.3: only `server/qengine_server.py` changed in what the image runs; run `package/install.sh`
again, or copy that file into your own deployment.

### Test of this release

Two DGX Spark, engine built from these sources (identical to v0.1.3), package configuration (4 slots, 32768 tokens,
mtp2). The front ran in the runtime container; `fetch.sh` and `install.sh` were not run again.

- `tests/server_stop_test.py`: 39/39 checks; the v0.1.3 front fails 24 of them.
- `tests/reference_test.py --streams 1,4`: 96/96 generations identical. `tests/api_test.py`: 15/15.
- `docker stop` with 4 answers running and 2 waiting: the 3 plain requests got 503, the 3 streams ended with
  the error event, all within 0.11 s; the text already received was the exact start of the whole answer; exit
  code 0; both ranks ended after 2.5 s.
- SIGTERM while the model was loading, at two moments: head ended after 1.2 and 2.2 s, worker after 3.3 and 3.9 s.
- Speed, v0.1.3 front then this one (French prose and code, 1 and 4 clients, 2 runs each): -0.1 % to +0.4 %,
  same answers.

## v0.1.3 (2026-12-15)

- Prompt processing of the GDN layers rescheduled (`QE_GDN_PREP`, on by default): the causal conv of a
  prompt chunk runs in 16-token tiles of each channel in parallel, the normalised q/k of each key head and
  the alpha/beta gates of each value head are computed once per row, and the state update of token t and
  the decay of token t+1 run as one loop (two independent fma chains, each in the same order as before).
  Same expressions, same order of operations, so the same bits; decode steps keep their kernels.
- bf16-output prompt GEMMs add each row's x12 escapes and round to bf16 in one pass (`QE_GEMM_F2B`, on by
  default; same bits). `QE_GDN_PREP=0` / `QE_GEMM_F2B=0` select the previous kernels.
- Prompt-lookup (n-gram) drafts, **opt-in** (`NGRAM=1` in `qengine.conf`, engine variable `QE_NGRAM`;
  tuning `QE_NGRAM_MIN`, `QE_NGRAM_MAXM`, `QE_NGRAM_WIN`, `QE_NGRAM_K`, `QE_NGRAM_COST`). While one
  request is active, the longest suffix of the sequence that occurred earlier in the prompt or the output
  gives a candidate continuation; it replaces the draft head's chain when its first token is the head's
  own first draft and its expected gain is higher. These are ordinary drafts under the same verification:
  outputs are unchanged (greedy and seeded), only speed changes. Off by default because it is slightly
  slower on requests that do not copy their prompt (see the measurements). The settings are part of the
  start-up handshake.
- Package: new `NGRAM` setting (0 or 1, default 0), passed to both ranks as `QE_NGRAM`.

### Measurements

Development A/B against v0.1.2 on the same pair of machines, one stream, a fresh server per run, the
builds alternated in both orders (v0.1.2, v0.1.3, v0.1.3 + `QE_NGRAM=1`, the same reversed), medians of
the per-request decode rates (6 prompts of 500 tokens per prose/code category, 4 per edit/quote
category), tok/s:

| Build | FR T=0 | FR T=0.6 | EN T=0 | code T=0.6 | edit T=0 | edit T=0.6 | quote T=0 |
|---|---|---|---|---|---|---|---|
| v0.1.2 | 93.5 | 92.5 | 90.9 | 119.2 | 157.6 | 151.5 | 112.0 |
| v0.1.3 | 93.7 | 92.5 | 91.0 | 119.1 | 157.9 | 151.6 | 112.2 |
| v0.1.3, `NGRAM=1` | 93.7 | 92.1 (-0.4 %) | 91.3 | 119.3 | **192.6 (+22.2 %)** | **191.5 (+26.4 %)** | 111.1 (-0.9 %) |

edit: a 3-7 kB Python file in the prompt and the complete modified file asked back (2200 tokens);
quote: a 7000-character technical section summarised with verbatim quotes (700 tokens). 0 text
mismatches between the three configurations. Decode speed is unchanged by the new prompt kernels; the
n-gram drafts gain on edits and lose up to about 1 % elsewhere (up to 1.4 % in earlier runs), which is why
they are not a default.

First-token latency (same prompts in every run, medians of 6, fresh server, both orders): ~2,030-token
prompts 1.232 s -> 1.215 s (-1.4 %), ~5,410-token prompts 3.566 s -> 3.510 s (-1.6 %).

Exactness: offline prompt-path dumps (11 sequences, 18,165 rows up to 7,637 tokens, chunks of 1024 and
512 tokens): hidden states and top-20 logits bit-identical to v0.1.2. Served, with every internal check
on (`QE_LAZY_CHECK=1 QE_FUSE_CHECK=1 QE_SPARSE_SAMPLE=2`), with `QE_NGRAM=0` and with `QE_NGRAM=1`: 24
greedy + 24 seeded references identical alone and with 4 streams, `tests/reference_test.py --streams
1,4` 96/96, 0 check failures.

The install-test benchmark below is the same command as for the earlier releases (see v0.1.2 for which
numbers compare with which).

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR` (shared with the worker over NFS), `X12_CHECK=quick`,
`DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (175 s); x12 lossless on the quick sample (24 matrices,
  3.84 G weights, 0.0176 % escapes); shared checkpoint detected; **mtp2 downloaded from
  huggingface.co/noxalis/qengine-mtp2**, sha256 verified, copied to the worker.
- `install.sh` (464 s including `fetch.sh`): built on the head in 78 s, binary and `data/mtp_hot64.txt`
  copied, same binary sha256 on both nodes.
- `start.sh`: **ready after 149 s** (v0.1.2: 164 s; the second start below: 170 s). Rank 0 loaded in
  67.5 s, rank 1 in 131.0 s (checkpoint read over NFS); warm-up 2.1 s. Handshake ok (71 settings and
  files, including the hot list and the `QE_NGRAM` settings); hot head loaded on both ranks; RDMA exchange
  up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 107.7 tok/s
  alone, 187.6 with 4 streams; seeded 106.4 and 176.4.
- `tests/api_test.py`: all 15 checks passed.
- `bench/speed.py` (same command as for the earlier releases; median decode tok/s, v0.1.2 in brackets):
  French prose T=0 91.3 (90.7), T=0.6 99.3 (98.5); English prose 91.2 (90.4) / 88.0 (87.7); code
  130.5 (129.5) / 129.2 (128.1); 4 concurrent clients 176.6 (175.4) and 166.5 (165.6) tok/s in total;
  first-token latency median 0.18 / 0.17 s (short prompts). These differences are within the run-to-run
  spread of this benchmark (3 prompts per category).
- Second start with `NGRAM=1` in `qengine.conf`: ready after 170 s, handshake ok on both ranks;
  `tests/reference_test.py` 96/96 identical (greedy 107.1 / 187.0 tok/s, seeded 105.4 / 175.3),
  `tests/api_test.py` 15/15; edit requests (the edit prompts of the A/B above) 191.7 tok/s at T=0 and
  191.0 at T=0.6, French prose T=0 91.9 (4 prompts).

## v0.1.2 (2026-12-15)

- Hot-vocabulary draft head, on by default (`QE_MTP_HOT`): the MTP draft head computes only the logits
  of the 65,569 token ids of `data/mtp_hot64.txt` (the 65,536 most frequent ids of a public corpus plus
  every special token; `tools/mtp_hot_corpus.py` and `tools/mtp_hot_list.py` rebuild it). Drafts only:
  the target and its sampling are unchanged, so outputs are identical; about 0.25 ms less per draft.
  `QE_MTP_HOT=0` turns it off; the list's hash is part of the start-up handshake.
- Faster load: x12 packing on 4 host threads per matrix (`QE_LOAD_THREADS`, same packed bytes) and a
  read-ahead of the next layers (`QE_LOAD_PREFETCH`); the per-layer n-gram (PLE) heads are copied in
  parallel.
- Prompt processing: NCCL transport defaults for the prompt exchanges (`NCCL_QPS=4`,
  `NCCL_NET_CHANNELS=4` in the package), heavy expert lists of the prompt MoE GEMM split in 128-token
  chunks, more independent work per thread in split attention, and the HC mix of prompt chunks without
  the bf16 round trip (`QE_HC_FINISH`). Every change keeps the same bits.
- `Dockerfile`: the image-built target ships `data/mtp_hot64.txt` next to the binary.

### Measurements

Development A/B against v0.1.1 on the same pair of machines, a fresh server per run, the two builds
alternated in both orders, 0 text mismatches between the builds (median decode tok/s): French prose
T=0 93.6 -> 96.5, French prose T=0.6 92.5 -> 95.4, English prose T=0 90.3 -> 93.6, code T=0.6
128.9 -> 133.2; first-token latency of a 1.5k-token prompt 0.87 s (v0.1.1: 0.93 s); time from start to
a ready `/health` about 160 s (v0.1.1: about 259 s). Exactness: 24 greedy + 24 seeded references
identical alone and with 4 streams, with every internal check on (0 failures).

Which numbers are which: the A/B above and the install-test benchmark below use different prompts and
lengths, so their absolute rates differ; compare each with its own column. The install-test benchmark
is always the same command (`bench/speed.py --only single,sweep --limit 3 --max-tokens 1000
--temperatures 0,0.6 --concurrency 1,4 --sweep-requests 8`: 3 prompts per category, 1000 tokens), so
its figures compare across releases. The README's results tables come from the 14/12 comparison with
vLLM (`results/2026-12-14-bench/`), a third protocol.

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR` (shared with the worker over NFS), `X12_CHECK=quick`,
`DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (192 s); x12 lossless on the quick sample; shared
  checkpoint detected; **mtp2 downloaded from huggingface.co/noxalis/qengine-mtp2**, sha256 verified,
  copied to the worker.
- `install.sh`: built on the head in 77 s, binary and `data/mtp_hot64.txt` copied, same binary sha256 on
  both nodes.
- `start.sh`: **ready after 164 s** (v0.1.1: 265 s). Rank 0 loaded in 77.4 s (checkpoint copies 24.9 s,
  x12 packing 15.3 s on 4 threads, PLE heads 13.9 s), rank 1 in 146.1 s (checkpoint read over NFS 86.0 s);
  warm-up 3.1 s. Handshake ok (65 settings and files, including the hot list); hot head loaded on both
  ranks; RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 107.0 tok/s
  alone, 186.9 with 4 streams; seeded 105.4 and 174.5.
- `tests/api_test.py`: all 15 checks passed.
- `bench/speed.py` (same command as for v0.1.0 and v0.1.1; median decode tok/s, v0.1.1 in brackets):
  French prose T=0 90.7 (88.2), T=0.6 98.5 (95.4); English prose 90.4 (88.0) / 87.7 (85.6); code
  129.5 (128.0) / 128.1 (123.9); 4 concurrent clients 175.4 (174.5) and 165.6 (166.2) tok/s in total;
  first-token latency median 0.19 / 0.17 s (short prompts).

## v0.1.1 (2026-12-14)

- MoE fusion level 3 on by default (`QE_FUSE_MOE=3`): the shared expert's activation and down
  projection run in the routed down-projection launch. Bit-exact: every element keeps the same
  expression and order (`QE_FUSE_CHECK=1` compares against the unfused kernels).
- Draft depth gate threshold configurable (`QE_DEPTH_THR`, default 2.5, checked by the handshake);
  `QE_MOE_STATS=1` prints expert-usage statistics.
- Warm-up barrier: the ranks wait for each other with an all-reduce before the warm-up, so the log
  separates the wait for the peer from the warm-up itself; READY timing and outputs unchanged.
- Server: after a stop string, `token_ids` (`return_token_ids`) and `completion_tokens` now cover only
  the tokens whose text lies entirely before the stop string (they used to include the tokens past it).
- Server: replies built from the token ids (non-streaming chat, streaming with tools) left the reasoning in
  `content` when the chat template opened thinking in the prompt; the prompt's `<think>` is now passed to
  the checkpoint's parser, and both paths give the same `reasoning_content` and `content`.
- `tests/api_test.py`: new checks with thinking on (reasoning separated from content, streaming equals
  non-streaming) and for `token_ids` after a stop string.
- The v0.1.0 install-test fixes (`start.sh` SSH hang, stop string in non-streaming chat, build once and
  copy, shared-checkpoint detection) are now also in the development branch this release is built from.

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR`, `X12_CHECK=quick`, `DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (173 s); x12 lossless on the quick sample; shared
  checkpoint detected; **mtp2 downloaded from huggingface.co/noxalis/qengine-mtp2**, sha256 verified,
  copied to the worker.
- Build on the head in 80 s, binary copied, same sha256 on both nodes.
- `start.sh`: ready after 265 s; handshake ok (64 settings and files); RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 106.0 tok/s
  alone, 185.5 with 4 streams; seeded 105.5 and 174.6.
- `tests/api_test.py`: all 15 checks passed, including the new reasoning and `token_ids` checks.
- `bench/speed.py` (3 prompts per category, 1000 tokens, median decode tok/s): French prose 88.2 (T=0) /
  95.4 (T=0.6), English prose 88.0 / 85.6, code 128.0 / 123.9; 4 concurrent clients 174.5 (T=0) and
  166.2 (T=0.6) tok/s in total, first-token latency median 0.19 / 0.17 s. Same as v0.1.0 within noise (same command as the v0.1.0 install test).

The reasoning fix above was found by this test: a first run of the same tree without it passed the
references and the previous api_test (96/96, same speeds) but showed the reasoning in `content`.

## v0.1.0 (2026-12-14)

First public release.

- Engine: Qwen4-35B-A3B in strict BF16 on two DGX Spark (GB10), tensor parallel 2, direct RoCE RDMA
  exchange with NCCL fallback, whole-expert placement for steps of 2-5 rows, lossless 12-bit ("x12")
  weight packing at load time, CUDA graphs, 4 concurrent sequences, 32768-token context as packaged.
- Exact speculative decoding with the MTP head (up to 7 drafts, adaptive draft count and confidence
  gate); greedy outputs and seeded samples independent of drafts, load and draft head.
- Reproducible sampling by default (`QE_AUTO_SEED=1`); the seed used is returned with every reply.
- On by default: step-ahead control lines (`QE_STEP_AHEAD`), exact lazy LM head (`QE_LAZY_HEAD`),
  sparse sampler (`QE_SPARSE_SAMPLE`), trimmed state-kernel grids (`QE_TRIM`), draft depth gate
  (`QE_DEPTH_GATE`) and fused MoE kernels (`QE_FUSE_MOE=2`); each can be turned off with 0, none
  changes an output.
- Start-up warm-up before READY (`QE_WARMUP=1`): about 45-70 s more at start-up, and the first burst of
  requests no longer stalls (first-token latency of the first burst 66.6 s -> 3.2 s median).
- Robustness: start-up handshake of build, settings, draft head and checkpoint between the ranks; peer
  watchdog; per-step consistency check of rank 1 against rank 0; unsupported request parameters refused
  with HTTP 400.
- OpenAI-compatible HTTP front (chat and completions, streaming, tools, `return_token_ids`).
- Packaging: `package/install.sh` (download and sha256 verification of the checkpoint and of the mtp2
  draft head, x12 losslessness check, copy to the worker, build once and copy the binary), `start.sh`,
  `stop.sh`, `status.sh`, systemd unit; Compose alternative in `deploy/`.
- Tests: `tests/reference_test.py` with recorded references (24 greedy + 24 seeded generations),
  `exactness_test.py`, `seeded_test.py`, `sampler_test.py`, `api_test.py`.
- Benchmarks and data of the 14 December 2026 comparison with vLLM (`results/2026-12-14-bench/`).

### Install test of this release

Fresh install from this tree on two DGX Spark (DGX OS, driver 580.178.04, CUDA 13.0.88), local
checkpoint reused through `MODEL_DIR` (no download), `X12_CHECK=quick`, NCCL 2.31.2 from the wheel:

- `fetch.sh`: 54/54 checkpoint files verified against the Hugging Face hashes (190 s); x12 lossless on
  the quick sample, and in a separate full run on all 1019 BF16 matrices (56.82 G weights, 0.0221 %
  escapes, 1467 s on 2 cores); the worker's view of the checkpoint (shared over NFS in this setup)
  detected, nothing copied; mtp2 sha256 verified on both nodes.
- Build on the head in 72 s, binary copied to the worker, same sha256 on both nodes.
- `start.sh`: ready after 281 s (load, then a warm-up of 82.6 s); handshake ok (60 settings and files);
  RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references** (24 greedy and 24
  seeded, each alone and 4 at a time). Aggregate rates: greedy 105.9 tok/s alone, 184.9 with 4
  streams; seeded 105.4 and 174.9.
- `bench/speed.py` (3 prompts per category, 1000 tokens, median decode tok/s): French prose 88.2 (T=0) /
  95.5 (T=0.6), English prose 87.8 / 85.6, code 127.8 / 124.3; 4 concurrent clients 174.3 (T=0) and
  165.9 (T=0.6) tok/s in total, first-token latency median 0.19 s.
- `tests/api_test.py`: all 12 checks pass after the stop-string fix below (re-run with the fixed front:
  ready after 271 s, references again 96/96, api_test "all checks passed").

Fixed during the install test: `start.sh` hung while starting rank 1 (a backgrounded `&&` list kept the
SSH session open); a non-streaming chat reply ignored a stop string (the message was rebuilt from the
token ids, which go past the stop); `install.sh` now builds once and copies the binary (two nvcc builds
of the same sources are not byte-identical); `fetch.sh` detects a checkpoint shared between the nodes.
