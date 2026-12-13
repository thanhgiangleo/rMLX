# Qwen4 multi-agent A/B load driver

`scripts/qwen4_agent_load.py` drives the same saved conversation workload against
two separately configured rMLX runs (for example, plain decode versus Qwen4
DFlash2). It does **not** launch, stop, or reconfigure a server: the caller must
reserve the GPU window and start each arm with the intended settings. The
current HTTP scheduler serializes generations, so this tests contention and
queueing from concurrent agents, not parallel model execution or continuous
batching.

## Workload file

Use JSON with one ordered list of user turns per agent. All agents need the same
number of turns. The driver keeps each agent's user/assistant history private
and carries it to that agent's next turn.

```json
{
  "agents": [
    ["Review this Rust function for correctness: ...", "Now propose regression tests for the bug you found."],
    ["Design a bounded cache for ...", "Identify failure modes and give a validation plan."]
  ]
}
```

The same file and generation options must be used for both arms. `--server-build`
should identify the exact same rMLX binary in both runs; the comparator refuses
build mismatches. `--server-settings` records each arm's distinct treatment
flags for audit. Agent requests
start in synchronized waves at each turn, which deliberately produces a
repeatable burst. This differs from a realistic independent-arrival trace; if
that is needed, extend the protocol rather than interpreting these numbers as
an arrival-rate model.

## Run

With the target server already running and the GPU window reserved:

```sh
PROMPTS=/path/to/your-qwen4-agent-workload.json
python3 scripts/qwen4_agent_load.py "$PROMPTS" \
  --base-url http://127.0.0.1:8081 --model mastery-code \
  --label plain --server-build <binary-revision-or-sha256> \
  --server-settings 'kv=... max_ctx=... speculation=off' \
  --agents 3 --max-tokens 256 --temperature 0 --seed 1234 \
  --out /tmp/qwen4-plain.json

# Restart/reconfigure only under the reserved window, then use identical flags:
PROMPTS=/path/to/your-qwen4-agent-workload.json
python3 scripts/qwen4_agent_load.py "$PROMPTS" \
  --base-url http://127.0.0.1:8081 --model mastery-code \
  --label dflash2 --server-build <same-binary-revision-or-sha256> \
  --server-settings 'kv=... max_ctx=... draft=... block=...' \
  --agents 3 --max-tokens 256 --temperature 0 --seed 1234 \
  --out /tmp/qwen4-dflash2.json
```

Use the same model snapshot, prompts, agent count, turns, token cap, sampling
parameters, queue/admission options, and hardware state. Record the exact server
command/build and decode settings beside both JSON files. Warmup policy should
also be identical; the driver does not issue a hidden warmup request.

## Output and interpretation

The result records request-level TTFT and latency, p50/p95 summaries, prompt and
completion token counts returned by the server, aggregate completion tokens per
wall-second, per-agent summaries, each complete answer and SHA-256, plus the
prompt-file SHA-256. The `/metrics` sampler records `rmlx_process_phys_footprint_bytes`
with its polling interval; a sampled maximum is a **lower bound**, not an exact
peak. Missing usage or memory metrics remain `null`/zero-count rather than
being estimated from characters or wall time.

Compare same-turn answer hashes for exact greedy output equivalence. The paired
comparator refuses different workload/config hashes and incomplete runs, then
reports exact match fraction and relative throughput, latency, and sampled
memory changes while preserving both answer texts for review:

```sh
python3 scripts/qwen4_agent_compare.py /tmp/qwen4-plain.json \
  /tmp/qwen4-dflash2.json --out /tmp/qwen4-ab.json
python3 scripts/qwen4_agent_compare_selftest.py
```

Different hashes are a finding, not an automatic failure: evaluate those
responses on the task's correctness criteria before claiming a quality result.
The comparator does not perform semantic grading. In particular, do not infer
model quality from throughput, token acceptance, or textual similarity alone.

Run the no-network self-test (it uses a fake SSE response and never starts a
server or allocates Metal):

```sh
python3 scripts/qwen4_agent_load_selftest.py
```

The self-test covers SSE parsing, usage extraction, per-agent history retention,
synchronized multi-agent turn scheduling, prompt hashing, and memory metric
capture. It is harness validation only, not an inference benchmark.
