# Basalt → rMLX review for Qwen4

Review date: 2026-12-12. Source: `jesdga95/basalt` `main` at HEAD observed on this date; the repository is actively updated. This is an engineering review, not a performance claim for Apple Silicon.

Review started: 2026-12-12. Source review was Basalt `main` as observed then; the repository is actively updated. This is an engineering review, not a performance claim for Apple Silicon.

## Current status snapshot — 2026-12-29 (supersedes the 2026-12-13 snapshot below)

- **Parity: PASSED, bit-exact** on the real checkpoint (see "Full-checkpoint
  parity gate PASSED", 2026-12-27). Tolerance stayed `atol=0.002`.
- **Serving works end to end** (`rmlx serve`, load ≈ 11 s) but **rMLX does not
  beat omlx**: see "Serving benchmark vs omlx" at the end. Verdict: **keep
  production on omlx**; rMLX Qwen4 stays experimental.
- The 2026-12-13 table below is kept only as history; its "no full-checkpoint
  parity / not served" rows are obsolete.

## Status snapshot — 2026-12-13 (historical)

**Read this snapshot and the latest dated verification entries as authoritative.**
The initial assessment and older status tables below are chronological records;
several statements that Qwen4 or DFlash2 were “not implemented” have since been
superseded.

| Track | Current implementation/evidence | Still unproven / decision |
|---|---|---|
| Qwen4-Exp text architecture | Native loader, architecture dispatch, cached generation, QSA/indexer state, GDN, MoE/HC, and PLE paths are present. Real config/tensor metadata is validated without materializing the 35B weights. Tiny QSA+PLE tests cover cached/uncached comparison, rollback and request isolation. | No full-checkpoint logits or generation parity; no claim that the cached local 35B model has been successfully served end-to-end. |
| QSA/indexer-safe cache | Indexer/key state is part of request-local cache and speculative transaction paths. Synthetic interleaved request rollback/commit tests pass. | Real-weight QSA/cache correctness, prefix/SSD lifecycle on this model, and simultaneous server-agent behavior remain open. |
| Qwen4 DFlash2 | Server route exists. Real 5-layer sidecar forward (all layer traces and final hidden) and selector chain match z-lab MLX exactly on same-device Metal with synthetic conditioning/logits. A non-zero synthetic one-layer drafter round on a tiny Qwen4 verifier matches plain greedy. | No real 35B verifier taps/logits, acceptance/quality result, or serving A/B. Exact sidecar math alone is not proof of speculative benefit. |
| PLE out-of-core | Selective-row mmap/dequant is wired into Qwen4 cached decode; the packed-row LRU remains available but serving now opens it disabled (`capacity=0`) after a repeated warm lookup benchmark found the 2,048-row cache slower. Component and chunked PLE tests pass. | No end-to-end serving gain, cold/page-fault or memory-pressure result; revisit cache only with a workload-level multi-agent A/B. |
| Role-based mixed precision | Existing per-role quantization overrides in the checkpoint are parsed by the loader. | No intervention, per-task quality baseline, or speed/memory A/B supports changing precision policy; defer changes. |
| Concurrent multi-turn evaluation | `scripts/qwen4_agent_load.py` now drives synchronized N-agent, multi-turn HTTP requests and records latency, usage, output hashes/text and sampled physical footprint. Its no-network harness test passes. | No full-weight load test has been run. rMLX currently serializes generation, so this measures queue contention, not parallel decode. |

Recent local gates: Qwen4 unit namespace **36 passed, 0 failed, 19 ignored**;
DFlash2 namespace **41 passed, 0 failed, 2 ignored**; real sidecar hidden/selector
parity and tiny non-zero-drafter round tests pass; server speculative-routing
suite **23 passed**. The synthetic `mlx_vlm` Qwen4 comparator is within 0.002
logit/tap tolerance, not exact and not full-weight. Formatting, test-target
compile, library Clippy, and diff checks pass. A strict `cargo clippy --tests
-- -D warnings` run is not green because test-target lint debt exists; do not
report that broader gate as passing.

**Overall decision:** keep the architecture and optimization paths experimental
until a full-weight correctness gate and reserved-window multi-agent/multi-turn
quality, latency, throughput and memory A/B are completed. No production
service should be stopped or restarted to obtain those measurements without an
explicitly scheduled GPU window.

## Initial decision — 2026-12-12 (historical)

**Do not port Basalt's kernels or model pack into rMLX.** Basalt targets NVIDIA Blackwell/CUDA (including GB10), while rMLX is Apple Silicon/Metal, MLX-format only, and deliberately has no CUDA, x86, GGUF, or Python runtime. Basalt is MIT-licensed, but its CUDA kernels and `.basalt` pack are not executable by rMLX.

**The first useful distillation is an architecture enablement project, not a micro-optimization.** Qwen4 still has no registry entry or loader arm, so rMLX cannot serve the model. A preliminary `qwen4_exp` module now contains config validation, four-stream HC math, PLE row hashing, a staged QSA/KV cache contract, an affine-Q4 mmap row reader, and a Qwen3.5 GDN adapter. These are tested components, not an end-to-end architecture; none of the optimizations is yet exercised by Qwen4 generation.

Basalt's Qwen4-35B-A3B documentation describes Qwen4-Exp: 40 layers (30 Gated Delta Net and 10 QSA sparse-attention/indexer layers), 4-stream hyper-connections, a PLE n-gram table, and 256 routed experts with top-8 routing plus a shared expert. Its pack and kernel formats (NVFP4, IQ4_NL, CUDA tensor-core formats) are Basalt-specific, not MLX formats.

## Initial target identification — 2026-12-12 (historical)

The local evaluation fixture includes an MLX-format **Unsloth Qwen4-35B-A3B 4-bit** checkpoint and a working `mlx_vlm.models.qwen4_exp` reference implementation. This makes the implementation target concrete; it is not necessary to guess between an HF raw checkpoint and a converted MLX checkpoint. The checkpoint index reports 3,259 tensors across seven language-model shards plus separate MTP and vision shards (about 35.4 GB total indexed tensor payload). The first rMLX target should be text-only: do not load or dispatch the vision shard.

The observed text config has 40 layers, hidden size 2,048, vocabulary 248,320, 256 routed experts with top-8, 4 HC streams, a 1 Mi-token context declaration, and `linear_attention` / `full_attention` layer types repeating every four layers (30/10). It declares a PLE layer, n-gram size 3, 128 split n-gram parts, and MTP. Its affine quantization is mixed by tensor role (mostly 4-bit expert weights, with 5-bit expert down projections and 8-bit embeddings, shared experts, attention/GDN/HC projections). rMLX's affine width set includes 5-bit, so this is not blocked by the generic width gate. The key implementation risk is tensor-name/layout and Qwen4 math/cache semantics, not the file container.

**Proof plan for this exact fixture:** (1) validate config and tensor inventory without allocating model weights; (2) compare each ported component against the installed MLX reference using small deterministic inputs; (3) compare full prefill logits and greedy tokens with cache disabled/enabled; (4) verify truncate/replay and two interleaved request caches; (5) run a short native rMLX generation smoke before any multi-agent performance comparison. Keep MTP/vision separate until text-only exactness passes. The reference package is an evaluation fixture, not a runtime dependency: rMLX must remain Rust/MLX-native.

## Initial candidate analysis — 2026-12-12 (historical)

### P0 — Qwen4-Exp architecture support (blocking)

Implement a native MLX-checkpoint path for the exact Qwen4-Exp variant intended for serving. The model is not just “Qwen3.5 with more experts”. The port must account for:

- GDN recurrent layers and their state lifecycle.
- QSA sparse attention plus its indexer and selected-position metadata.
- Hyper-connection streams and their read/write projections.
- PLE n-gram embedding/table lookup.
- Routed MoE weights, top-8 routing, shared expert, quant overrides, and model-specific tensor names.
- Qwen4 chat protocol, thinking/reasoning delimiters, and tool-call parsing.

Use `docs/ADDING_A_MODEL.md` as the integration map. Existing Qwen3.5 hybrid code is a source of reusable GDN/cache seams, **not proof of Qwen4 compatibility**. Add text-only generation first; vision/video can be a later project.

### P1 — Sparse cache must preserve indexer semantics

Basalt reuses target-selected sparse positions when drafting and has dedicated QSA KV/indexer storage and streaming code. The transferable idea is to treat selected-position/indexer state as part of the target cache contract. For rMLX, any prefix cache, SSD spill/hydrate, truncate-after-rejection, or multi-agent slot reuse must keep KV and index metadata in lockstep. A cache implementation that restores K/V but recomputes, misaligns, or cross-contaminates selected indices can be fast and wrong.

A staged cache primitive is now implemented: indexer-key/position appends are committed only after the matching target KV offset advances; truncate/reset keep both states aligned, and reusable block summaries survive append but are discarded on truncate. Tests cover failed commit, truncate, in-memory state round trip, mixed 2-D/3-D position IDs, and independent cache slots. This does **not** yet prove model-level sparse attention, prefix-cache or SSD round trips; those remain required before any sparse-KV speedup.

### P2 — Qwen4-specific speculative decoding

Basalt includes both MTP and a Qwen4-targeted DFlash 2 drafter. Its documented DFlash 2 path reads selected target hidden layers, uses hyper-connection mixed rows, and searches a target-head top-16 selector path. Basalt also uses a draft vocabulary plus a bounded set of conversation/context rows to avoid scoring the entire output head for every draft.

rMLX already has a shared speculative round loop and a DFlash2 implementation for other target families. That is useful infrastructure, but does **not** make Basalt's Qwen4 DFlash2 checkpoint compatible: Qwen4's hidden-state taps, HC, sparse selector, vocabulary and weight layout need explicit support. Add a Qwen4 drafter only after P0 correctness and only if real workloads show a gain.

Basalt reports Qwen4-35B-A3B on an RTX 5090: DFlash2 versus no speculation was 445 vs 313 tok/s on conversation, 1,080 vs 313 on structured output, and 369 vs 313 on prose. These are CUDA/RTX results, not predictions for MLX. The same report explicitly shows the benefit depends on output type. A rMLX gate must include multi-agent, multi-turn code/tool workloads and compare DFlash2, MTP, and no speculation; measure TTFT, aggregate throughput, per-agent decode, memory, and exact output equivalence.

### P3 — PLE table as an out-of-core random-access asset

Basalt's PLE table is a large n-gram embedding table (its Qwen4 doc says `--ple-io direct` reads rows from SSD; `ram` pins an additional 10.73 GiB). The transferable design is **selective row access with a bounded page/row cache**, not Basalt's IQ4_NL codes or CUDA I/O implementation.

A Rust mmap reader is now implemented for the checkpoint's MLX affine-Q4 row layout, with a bounded packed-row LRU and selected-row dequantization. A CPU-only check against the local fixture validated its 128 logical shards (160,003,584 rows × 128 values) and dequantized two rows while copying only 144 payload bytes. This proves the storage layout/path, not a serving win: it is not connected to the decoder, and no cold/warm latency, page-fault, memory-pressure, quality, or tokens/s A/B has been run. Keep it experimental until those measurements show a useful tradeoff.

### P4 — Mixed precision by tensor role, quality-gated

Basalt allocates different formats to routed experts, dense projections, hyper-connections, output head, PLE, and KV. The useful principle is per-role quantization validated against a BF16 teacher. The actual NVFP4, IQ4_NL, FP8 row, PAIR1 trellis and Qwen4 Basalt container must not be copied into rMLX as if they were MLX formats.

For an MLX Qwen4 checkpoint, first use formats rMLX actually supports; compare the existing affine/MXFP pathways (where the checkpoint supports them), then consider a new codec only with an on-Metal kernel, model-appropriate calibration, and per-task quality bounds. KV quantization also needs QSA-specific cache correctness and quality testing.

### P5 — Continuous-batch memory planning and expert locality

Basalt sizes per-request state from the configured concurrent slots and adaptively places expert weights. The general ideas—budget each slot's KV/state before admitting it, maintain explicit memory ceilings, and exploit repeated expert locality—are relevant to rMLX's multi-agent use. The GPU-VRAM/host-RAM placement policy itself is not directly transferable to Apple unified memory. Do not increase concurrency based on Basalt's RTX numbers; derive the cap from measured MLX memory and latency on the target Mac.

## Correctness finding — Qwen4 GDN normalization

The installed Qwen4-Exp reference overrides the inherited Qwen3.5 GDN normalization: Qwen4 L2-normalizes Q and K using `x / sqrt(sum(x²) + 1e-6)`, scales Q by `1/sqrt(head_dim)`, and leaves K unscaled. The pre-existing rMLX Qwen3.5 path instead uses RMS normalization and distinct Q/K scale factors, so blindly reusing it for Qwen4 would be incorrect. A Qwen4-specific normalization branch and an independent-formula regression test have been added, while the Qwen3.5 loaders explicitly retain their previous mode. The regression test is ignored pending a safe MLX compute-stream test window; no numerical parity claim is made yet. The adapter also uses Qwen4’s unit-weight gated RMSNorm and parses the configured output gate (`sigmoid` or `silu`), instead of inheriting Qwen3.5’s learned norm/gate behavior. The parsed MoE config also now preserves Qwen4’s `norm_topk_prob` (default `true` per the reference config), which is needed to reproduce routed-expert weighting.

## Initial implementation status — 2026-12-12 (superseded by current snapshot)

The component work remains partial and Qwen4 is unsupported in the architecture registry/loader. Qwen4 now has a tensor-name MoE assembly helper that reuses Qwen3.5's router/top-k/expert compute while applying Qwen4 quant-layer conversion and retaining Qwen4 `norm_topk_prob`; it has not yet been called by a model loader or forward path. Recent focused tests did **not** validate MLX-backed components: the PLE mmap-row fixture, even when passed `Device::Cpu`, fails inside MLX `dequantize` with `MLX gave no default Gpu stream`; a prior attempt to initialize a CPU-only MLX stream reported “No Metal device available.” Pure JSON/config tests now pass (4 tests), including validation of `sigmoid`, rejection of unsupported output-gate activations, and rejection of invalid GDN/QSA head geometry; PLE hashing tests (2) pass. Fixture-backed, weights-free tests passed against the local checkpoint: one verifies the 40-layer schedule (30 GDN, 10 QSA/full-attention) and hidden/vocabulary dimensions; another verifies the actual text tensor namespace and all 128 PLE shard weight entries. These only validate config/index metadata; they do not load/dequantize model weights or prove model outputs. `cargo check -p rmlx-models --lib`, strict library Clippy, `cargo fmt --check`, and `git diff --check` pass. No GPU-backed retry or production inference was attempted: a process/Metal inspection confirmed two `omlx-server` processes plus the rMLX coder watchdog, so GPU activity could interfere with serving; no process was stopped. Metal is present (Apple M5 Ultra), so the earlier `No Metal device available` result is a runtime/stream setup issue, not lack of a GPU. Treat the earlier PLE fixture result as metadata/storage-layout validation only; it is not MLX dequantization, model-serving, or performance evidence.

| Candidate | Status | Gate still required |
|---|---|---|
| Qwen4 architecture | Partial config/HC/GDN/QSA-cache/PLE components plus an MoE assembly helper; not registered or loadable | Native text-only forward/loader, layer and full-logit reference parity, generation smoke |
| QSA/indexer-safe cache | Bookkeeping primitive/tests only; not called by a model | Attention integration, cache-vs-uncached parity, truncation/replay, prefix/SSD round trip, multi-agent interleave |
| Qwen4 speculative drafter | Not implemented | First pass architecture correctness, then multi-agent/multi-turn quality/latency/memory A/B |
| PLE out-of-core | Mmap row path and fixture validation; not decoder-integrated or benchmarked | Integrate without semantic drift; cold/warm I/O and resident-memory/latency/quality A/B |
| Role-based mixed precision | Not evaluated | Per-role accuracy/per-task quality and memory/throughput measurements on the target Mac |

## Recommended delivery sequence

1. Identify the exact Qwen4 model/checkpoint format and validate tokenizer/chat-template metadata without downloading or loading the entire model.
2. Build Qwen4-Exp text architecture in rMLX, using only MLX-compatible weights and Metal/MLX operations; add layer-by-layer CPU/reference checks and a golden-token smoke test.
3. Add cache semantics for GDN state + QSA K/V + indexer selection; test cache truncate, prefix reuse, SSD hydrate, and interleaved agents.
4. Benchmark baseline serving at 1, 3, and 6 agents over multiple turns and long prompts. Record TTFT, wall time, aggregate/per-agent tok/s, peak Metal in-use memory, swap, and task quality.
5. Try already-supported generic KV/cache/scheduler options one at a time; choose those with measured wins.
6. Port Qwen4 MTP/DFlash2 and/or PLE out-of-core only as separate experiments with feature flags already permitted by project policy, exact-output/correctness tests, and A/B evidence. Do not add CLI flags or environment variables without approval.

## Explicit non-ports

- Basalt's `.basalt` file format and CUDA/Blackwell kernels.
- NVFP4, IQ4_NL, PAIR1/Trellis, GPU tensor-core staging, PCIe peer placement, or pinned-host-VRAM policies as direct code.
- Performance numbers from RTX 5090 / Blackwell as expected Apple Silicon results.
- Model-specific shortcuts before rMLX can load Qwen4 and prove the unoptimized output correct.

## Sources inspected

- Basalt README: <https://github.com/jesdga95/basalt>
- Qwen4-35B-A3B architecture, cache, drafting and performance: <https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md>
- Qwen4 precision/quality results: `docs/precision/qwen4-35b-a3b.md` in Basalt `main`.
- Basalt Qwen4 implementation directory: `src/models/qwen4exp/` (including decode, DFlash2/MTP, PLE/ngram, QSA, GDN and prefill code).
- rMLX architecture registry/loader: `crates/rmlx-models/src/arch/{registry.rs,loader.rs}`.
- rMLX model integration contract: `docs/ADDING_A_MODEL.md`.
- rMLX speculative-decoding contract: `docs/SPECULATIVE.md`.
- rMLX KV and SSD contracts: `docs/KV_QUANT.md`, `docs/SSD_TIER.md`, `docs/PROMPT_CACHE.md`.

No Basalt source code was copied. This review records architecture-level candidates only; it does not claim Qwen4 support or a performance improvement.

## Follow-up verification attempt

A fresh isolated run on 2026-12-12 executed `cargo test -p rmlx-models --lib qwen4_exp::`. The pure config/PLE-hash tests passed (7 total including their namespace's regular tests), and the two ignored fixture-only config/index checks passed when invoked individually against the local Qwen4 snapshot. However, the isolated namespace run is **not green**: 10 MLX-backed HC/QSA/PLE tests failed before meaningful numerical assertions. Most observed empty shapes (`[]`) at `Array` construction/use boundaries; the PLE affine dequant test failed with `MLX gave no default Gpu stream`. This matches an MLX stream/test-harness setup problem, not evidence that those components are correct or incorrect. Do not count these tests as parity evidence. Re-run them only under the repository's supported MLX test initialization and a safe Metal window; no production server was stopped or GPU inference attempted.

### Additional metadata milestone

Added `qwen4_exp::validate_checkpoint`, a weights-free config/safetensors-header contract check for text-only Qwen4 snapshots. It validates each configured GDN versus QSA layer's required tensor-name family, both per-layer HC mixers, sparse-MoE projection names, the final HC mixer, optional PLE projections, contiguous PLE weight/scale/bias shard triples, and logical matrix/norm dimensions after accounting for per-role packed quant widths. It mmap-opens shards read-only and parses headers only; it does not dequantize or materialize model weights. A fixture-backed test proves the real checkpoint passes, that removing the QSA index projection is refused, and that corrupting the QSA q-projection shape is refused.

This check exposed an important loader detail: the target fixture has **no** `language_model.model.norm.weight`; the final path is `hyper_connection_mixer`, so an ordinary Qwen3.5-style final RMSNorm must not be assumed. This remains metadata/header-only validation: it does not decode quantized payloads or run the decoder. `cargo check -p rmlx-models --lib`, strict library Clippy, the fixture contract test, and `git diff --check` pass. An elevated process inspection confirmed two `omlx-server` processes and the coder watchdog are still running, so GPU-backed component/parity tests remain intentionally unrun.

### HC projection contract correction — 2026-12-12

Reviewing the installed `mlx_vlm.models.qwen4_exp.language.Qwen4ExpGatedResidual`
implementation against the checkpoint tensor inventory exposed a mistake in the
initial HC component: `block_inject_weight` is a separate projection with shape
`[hc_count, hc_count * hidden_size]`; it is **not** concatenated onto
`input_mix_weight_down`. The reference computes the low-rank mixer as
`SiLU(input_mix_weight_down(normed) / hc_count)`, and independently computes
`2 * sigmoid(block_inject_weight(normed) / hc_count)`. The rMLX helper has been
corrected to keep these projections separate and to reject mismatched runtime
projection shapes. Its scalar-reference fixture now represents the independent
projection contract.

This correction is source/shape-contract work only. `cargo check -p rmlx-models
--lib` passes, but the focused MLX HC test invocation is still not green in the
current test runtime: inputs arrive with empty shapes (`[]`) in the HC forward,
and the stream-injection fixture fails shape validation. This matches the
previous MLX default-stream/test-harness issue; the correction is not claimed as
numerically validated. The report's earlier claim that the HC component was
already tested should be read as test-fixture presence, not passing backend
parity.

### Runtime/proof follow-up — 2026-12-12

The exact local checkpoint's ignored `real_checkpoint_satisfies_the_qwen4_text_tensor_contract`
test was explicitly run against `unsloth-qwen4-mlx-4bit/config.json`; it passes
and checks the text-only layer inventory, all safetensors header shapes/dtypes,
and refusal of a missing QSA indexer projection or corrupt QSA projection shape.
`cargo test -p rmlx-models --lib --no-run` also compiles all registered model
unit tests. This raises confidence in the checkpoint metadata contract only,
not in any tensor math or forward pass.

The inability to run numerical component proofs is reproducible outside Qwen4:
`cargo test -p rmlx-mlx --lib lib_tests::reshape_basic -- --exact` fails on a
basic CPU reshape with `MLX gave no default Gpu stream: vector at
mlx/c/stream.cpp:203`. A direct Qwen4 HC fixture also receives an empty input
shape (`[]`) before reaching its math. Therefore this test environment's MLX
stream/runtime is currently unusable even for a generic CPU primitive; this is
not a Qwen4-specific parity result. Do not route around it by claiming the
scalar fixtures or the successful compile as numerical proof.

### Corrected component-test evidence — 2026-12-12 (supersedes runtime claims above)

The earlier runtime paragraphs describe the first sandboxed test attempts and are
stale. The supported isolated test invocation was subsequently run outside the
sandbox, where Metal is available. The following component tests passed there:

- `qwen4_exp::hyper_connection_tests`: 4 passed, including scalar-reference
  HC projection/injection behavior after correcting `block_inject_weight` to be
  a separate projection.
- `qwen4_exp::` focused suite: 17 passed, 4 ignored (the ignored tests require
  the explicit local-checkpoint fixture).
- Independent Qwen4 GDN Q/K L2-normalization formula test: passed.
- Tiny affine-Q4 PLE mmap/dequant/cache fixture: passed.
- Local checkpoint PLE storage fixture: mapped the table and read/dequantized
  two rows (144 payload bytes), passed.
- Local checkpoint safetensors header/tensor-inventory contract fixture:
  passed.
- `cargo check -p rmlx-models --lib`, `cargo test -p rmlx-models --lib
  --no-run`, strict library Clippy, formatting, and diff checks passed in the
  same verification cycle.

This supersedes the claims above that HC tests were still failing or that PLE
had only metadata-level validation. The sandbox's MLX/Metal stream failure was
a test-environment limitation, not a failure of these later approved isolated
runs. Keep the scope precise: these results validate components, local PLE row
storage, and checkpoint tensor metadata. They do **not** establish a decoder
forward pass, QSA attention correctness, full-logit parity, generation/cache
parity, or serving performance. No full model was loaded and no production
process was stopped.

| Candidate | Updated evidence/status | Remaining gate |
|---|---|---|
| Qwen4 architecture | Native text loader, uncached reference path, and experimental cached chunk API now compile; tiny synthetic cached-vs-uncached logits match exactly (all-zero fixture); not registered for serving | Non-zero reference/layer/full-logit parity on real checkpoint; QSA+PLE+GDN cached chunk/replay/inter-agent proof; registry/serving integration |
| QSA/indexer-safe cache | Transactional wrapper is now wired into decoder/model cached path; component and tiny GDN-only request-cache tests pass | QSA-containing model parity, failure rollback at full model boundary, prefix/SSD hydrate and multi-agent inference |
| Qwen4 speculative drafter | Not implemented | Wait for native baseline parity; then quality/latency/memory A/B |
| PLE out-of-core | Affine-Q4 mmap selective rows, chunk-continuous n-gram history, PLE convolution-tail state, and model-cache wiring are implemented; real row fixture passes | Non-zero full-vs-chunk PLE parity, reference PLE/full logits, cold/warm latency and memory A/B |
| Role-based mixed precision | Not evaluated | Per-role quality and throughput/memory A/B on target hardware |

The four Basalt-derived ideas remain measurement-gated. QSA/indexer-safe cache
and PLE out-of-core have implementation paths in the experimental cached model,
but are not yet proven on QSA-containing/non-zero model weights or measured on
workloads. The drafter and role-based precision remain deferred until that
baseline is proven. No speedup or production-readiness claim is made.

### QSA selector oracle milestone — 2026-12-12

Added a test-only host-side QSA oracle in
`crates/rmlx-models/src/qwen4_exp/qsa_reference.rs`. It independently encodes
(1) per-head positive query/compressed-key dot products summed across indexer
heads and scaled by `sqrt(head_dim)`, (2) top-k selection among only complete
visible blocks, and (3) the causal fallback / selected-block-plus-uncompressed-
tail attention mask. Distinct-score fixtures avoid relying on unspecified
tie-order behavior of MLX `argpartition`.

Six focused tests pass, covering score reduction, sparse block and tail mask,
full-causal fallback through the top-k threshold, partial-block tail behavior,
left-padding exclusion/block offsets, and invalid geometry. `cargo check -p rmlx-models --lib`, strict library
Clippy, `cargo fmt --check`, and `git diff --check` pass. This is a correctness
oracle only; it is deliberately `cfg(test)` and does not provide production QSA
attention or prove GPU/Metal parity. The next QSA step remains implementing the
indexer projections/normalization/RoPE/scoring and integrating the resulting
mask with the Qwen4 attention cache.

### QSA MLX selector/mask component — 2026-12-12

Implemented `crates/rmlx-models/src/qwen4_exp/qsa.rs` with production MLX
operations for (a) f32 block-score calculation from normalized/rotary queries
and compressed keys, and (b) the dense boolean SDPA mask: causal fallback,
left-padding exclusion, selected complete blocks, and the uncompressed causal
tail. Selection remains on device (`argpartition` plus tensor comparisons); no
score or selected-index readback to the host is used. The mask shape is
`[batch, 1, query, key]`, suitable for Qwen4 attention integration. It is not
yet called by an attention layer, and pooling/normalization/RoPE construction
of compressed index keys is still outstanding.

Proofs: 4 MLX CPU component tests pass (f32 head-score reduction, sparse
selected-block/tail mask, causal fallback with left-padding exclusion, and
independent batch-row selections with different padding), as do all 6
host-oracle fixtures. The full Qwen4 namespace is green: 27 passed, 4 ignored
(local-checkpoint fixture tests), 0 failed. Strict library Clippy, `cargo check`, formatting,
and diff checks pass. The first selector-mask fixture exposed a contract detail:
`score_blocks` spans `floor(key_len / compress_ratio)` blocks, even when the
current query sees fewer; the fixture was corrected to model that reference
shape and then passed. This is still component evidence, not attention-cache
or model-level parity.


### QSA indexer + transactional attention-wrapper milestone — 2026-12-12

Continued only the correctness-critical QSA path before any speedup experiment.
`qsa.rs` now includes the text indexer projection, Qwen4 zero-centered RMSNorm,
query/compressed-key RoPE, raw-key prefix concatenation, block-mean compression,
f32 scoring and mask selection, plus a `QsaAttention` wrapper that stages indexer
state, advances target K/V, and commits the indexer state only after target
attention succeeds. Target attention errors and indexer commit errors attempt to
truncate target KV back to its starting offset. The QSA mask is converted to
`0/-inf` additive bias because this MLX SDPA path interprets U8 numerically,
not as a boolean keep mask.

The focused integrated wrapper test first failed in the sandbox with MLX's
`Array::try_clone: expected a non-empty mlx_array`; rerunning outside the
sandbox passed, confirming this fixture needs the supported MLX runtime. The
full isolated namespace then passed: **30 passed, 4 ignored, 0 failed**
(`cargo test -p rmlx-models --lib qwen4_exp::`). This proves component and
tiny-wrapper behavior only. The wrapper is not connected to a Qwen4 decoder,
and no real checkpoint weights were loaded; no model-level parity or serving
claim is made. The four Basalt-derived optimization experiments remain gated
behind decoder integration and reference/cache correctness.

### Native decoder-layer composition started — 2026-12-12

Added `qwen4_exp/decoder.rs` as the first Qwen4-specific decoder composition:
attention and MoE branches are each wrapped by their own four-stream HC mixer
and per-stream injection, with the hybrid branch dispatching to the Qwen4 GDN
path or the QSA attention wrapper. This intentionally stops short of claiming
native architecture support: the layer is not yet built by a checkpoint loader,
PLE is not integrated, no model/cache owner exists, and there is no assembled
layer/model output parity test. The new layer currently exposes only the
uncached/full-sequence entry point plus optional GDN recurrent state; QSA KV and
indexer cache integration at model scope remains to be implemented.

After this addition, `cargo check -p rmlx-models --lib`, strict library Clippy,
`cargo fmt --check`, `git diff --check`, and the full Qwen4 component namespace
all pass (30 passed, 4 checkpoint-fixture tests ignored). These results prove
compilation and the already listed component contracts, not the newly composed
layer's numerical parity. Next critical work remains PLE integration, native
checkpoint construction/dispatch, then assembled-layer and full-logit/cache
parity against mlx-vlm before benchmarking the remaining three Basalt ideas.


### PLE out-of-core hashed-row adapter — 2026-12-12

Extended `PleMmapTable` with `lookup_token_rows`, which accepts the hasher's
`[batch][sequence][head]` row IDs, bounds-checks dense dimensions, reads only
those affine-Q4 rows, and reshapes to the reference-compatible
`[batch, sequence, heads * row_width]` embedding. A fixture exposed and fixed
a mistaken test expectation about flattened per-token head ordering; the
corrected test passes and checks distinct first/second-token slices, row-cache
hits/misses, and selected-row-only I/O. The full Qwen4 namespace remains green
(30 passed, 4 ignored). This is the table-lookup portion of PLE out-of-core,
not the PLE projection/norm/convolution module, decoder integration, parity,
or a performance result.


### PLE neural path composition — 2026-12-12

Added `qwen4_exp/ple_layer.rs` and connected it as the optional pre-attention
branch in `Qwen4DecoderLayer`. The new uncached path consumes hashed rows from
the mmap table, applies the PLE key/value projections, grouped zero-centered
RMSNorms, signed-square-root gate, and dilated short depthwise convolution,
then adds the PLE result to the HC streams. It validates tensor/table geometry
and is limited to a fresh full-sequence call: persistent n-gram context and
convolution-window caches are not yet implemented. The PLE neural path has
compiled under strict library Clippy but does not yet have an output-parity
fixture or construction from the real checkpoint; do not treat it as verified
model math. Full namespace remains 30 passed / 4 ignored; those tests establish
only existing components and out-of-core row lookup.

### Qwen4 GDN gated-normalization correction — 2026-12-12

A source-to-reference audit found a real architecture mismatch before loader
integration: the Qwen4 GDN constructor had been substituting an all-ones output
norm weight, which discarded the checkpoint's zero-centered
`linear_attn.norm.weight`. The reference Qwen4 norm applies `1 + weight` after
RMS normalization and then the configured SiLU/sigmoid gate. The constructor now
loads the checkpoint tensor, converts it to BF16, and stores its effective
`1 + weight` gamma. A focused MLX test checks representative zero-centered
weights map to `[1.0, 1.5, 0.75]`. The Qwen4 namespace now reports 31 passed,
4 ignored, 0 failed; strict library checks also pass. This closes a component
math bug, but the GDN still needs a Qwen4 layer/reference parity test.


### Uncached Qwen4 text model and checkpoint loader — 2026-12-12

Added `Qwen4ExpText` and `qwen4_exp::load_from_path`: the loader resolves the
MLX text tensor prefix, per-tensor affine quantization overrides, the 30/10
GDN/QSA schedule, four-stream mixers, sparse MoE, zero-centered attention/GDN
norms, the final stream mixer, and the PLE mmap table/module. The model exposes
only fresh full-sequence `forward_seq`; it is deliberately not yet added to the
architecture registry because it has no persistent per-request GDN/QSA/PLE
cache, no incremental generation parity, and no load-window/runtime proof.
That separation prevents an uncached, quadratic decode fallback from being
misrepresented as production support.

The real checkpoint config/tensor-header contracts and PLE row geometry were
verified by running all four previously ignored fixture tests: **4 passed**,
including a two-row PLE read from the real table without materializing it. The
regular Qwen4 namespace is **31 passed, 4 ignored, 0 failed**; strict library
Clippy, `cargo check`, formatting and diff checks pass. The full 35B checkpoint
was not loaded and no model logits were computed. Remaining architecture proof
requires a safe full-model execution window plus a reference comparator, after
request cache semantics are implemented.

### Fresh verification after native loader composition — 2026-12-12

Rechecked the current working tree. Under the supported Metal test runtime,
`cargo test -p rmlx-models --lib qwen4_exp::` passes **32 tests, 0 failed, 4
ignored**. The four ignored local-fixture tests were then explicitly run with the
actual local snapshot and all passed (**4/4**): config parsing, text tensor
contract, full tensor-header contract/refusal cases, and two-row PLE mmap
access. `cargo check -p rmlx-models --lib`, strict library Clippy,
`cargo fmt --check`, and `git diff --check` also pass.

The first attempted fixture invocation used a stale/wrong directory and failed
with missing-file errors; it was rerun against
`llm-serving/benchmark/evals/.../unsloth-qwen4-mlx-4bit` and passed. The
sandboxed MLX run is likewise not proof: its known missing-default-Metal-stream
failure was followed by the supported-runtime run above.

**Gate decision:** native Qwen4 text construction now exists in `qwen4_exp`,
but is not production architecture support: no registry/generation dispatch,
no persistent per-request GDN/QSA/PLE caches, and no real-checkpoint forward or
logit parity. We therefore do not claim “architecture proven” and do not start
speculative decoding or role-precision changes that depend on a correct target.
No full checkpoint was loaded, no GPU inference was run, and no production
process was stopped in this verification cycle.

| Basalt-derived idea | Current implementation/evidence | Decision before baseline parity |
|---|---|---|
| QSA/indexer-safe cache | Transactional wrapper is connected to cached model chunks; QSA components and cache bookkeeping pass, but model proof uses only a synthetic GDN layer | Keep experimental pending QSA-model parity and multi-agent test |
| Qwen4 speculative drafter | Not implemented; target taps/HC/indexer semantics remain unproven | Defer until full-logit and cached-generation parity |
| PLE out-of-core | mmap selective rows plus cached n-gram/convolution state are wired; real table fixture and rolling-hash chunk equivalence pass | No PLE neural chunk parity or latency/memory A/B; keep experimental |
| Role-based mixed precision | Checkpoint role quantization is parsed/loaded, but no per-role intervention or quality/memory A/B | Defer until baseline and quality harness |

The next proof stage is a safe target-Mac window for a non-zero, QSA/PLE-bearing
model comparison against the installed reference, followed by interleaved-agent
cache/replay tests and workload A/B. The synthetic all-zero GDN model proves
only cached path execution and equality in that degenerate fixture. No full
checkpoint inference or performance experiment was performed; no commit or push
was made.

### PLE chunked n-gram history primitive — 2026-12-12

Added `PleHasher::row_ids_with_history` so an out-of-core PLE caller can hash
incremental chunks without resetting context at each chunk. The rolling history
is explicit per batch/request, requires exactly `ngram_size - 1` preceding
IDs, resets to virtual EOS history at an EOS boundary, and rejects malformed
state before mutating it. Added tests comparing two-chunk hashing against
whole-sequence hashing across EOS boundaries and checking malformed-state
non-mutation. The focused pure-Rust PLE suite passes **4/4**; library check,
strict Clippy, formatting and diff checks pass.

This advances only the n-gram-history component of PLE out-of-core. The
`Qwen4PleLayer` still exposes only fresh-sequence forward and does not yet
persist its dilated-convolution tail, so chunked PLE neural-output equivalence,
model cache integration, and cold/warm serving measurements remain unproven.

### PLE recurrent request-state implementation — 2026-12-12

Advanced the PLE out-of-core path with `Qwen4PleState` and
`Qwen4PleLayer::forward_cached`. The state now carries per-sequence rolling
hash history plus the dilated convolution's `(kernel - 1) * ngram_size` input
tail. Chunk hashing is staged on a cloned history; the history and convolution
state are committed only after row lookup, projections, normalization,
convolution and output construction all succeed. Existing uncached evaluation
continues to use zero-prefix semantics. The stateful entry point is not yet
wired into a model/request cache, and no chunk/full MLX output parity was run
in this turn; therefore this remains implementation progress, not proof of
cache correctness or a PLE serving win. Static checks and pure PLE hashing tests
remain green.

### Decoder request-cache wiring — 2026-12-12

Added the layer cache factory and cached chunk path for Qwen4 decoder layers:
GDN layers receive per-request `LinearAttnCache`; QSA layers receive a
`QsaIndexerCache` wrapping the selected `KvQuant`; PLE layers receive the
stateful n-gram/convolution cache. Added public `Qwen4ExpText::new_cache` and
`forward_chunk` APIs with a monotonically assigned model-instance identity,
global processed-token offset, and fail-closed cache poisoning if an error
occurs after any layer may have mutated state. A cache from another model
instance is refused. The model retains `forward_seq` as a fresh, uncached
reference path.

The tiny loader construction test now also constructs an empty per-request
cache and checks offset zero. It compiles but has not been run in this turn
because the sandbox cannot initialize the MLX stream; do not count this as a
runtime proof. Pure PLE streaming-hash tests (4/4), QSA host-oracle tests (6/6),
`cargo test --no-run`, library check, strict Clippy, formatting, diff check, and
the `check-kv-layer-quants` policy gate pass. Cached-vs-uncached logits,
interleaved-agent model inference, rollback/replay, real-checkpoint loading,
architecture registry/serving dispatch, and performance benchmarks remain
unverified. The decoder cache API is therefore experimental and not yet
advertised as production Qwen4 support.


### Tiny cached-model parity exposed and fixed plain-expert dispatch — 2026-12-12

Added a one-layer synthetic checkpoint test that compares uncached full-sequence
logits against a two-token prefill plus one cached token. The first Metal run
failed in the shared plain-expert MoE fallback: a 2-D token matrix was
broadcast against per-token expert matrices, creating an unintended extra
token-batch axis and failing reshape. The fallback now keeps an explicit
singleton matrix axis per token before batched matmul. A dedicated two-expert
3×2 matrix test verifies the selected experts' exact outputs and shape. After
the fix, the plain-expert regression test passes and the tiny Qwen4
cached-vs-uncached logits test passes exactly; the Qwen4 component suite passes
**35 passed, 0 failed, 4 ignored** on the supported Metal runtime. The synthetic
checkpoint's weights are all zero, so this proves wiring/shape/cache execution,
not useful non-zero model math or reference parity. Strict Clippy, library
check, formatting, diff checks, test compilation and the KV-layer-quant policy
gate pass.

### Final verification update — 2026-12-12

A later supported-runtime Metal run supersedes the preceding stale test-count
paragraphs: `cargo test -p rmlx-models --lib qwen4_exp:: -- --test-threads=1`
passes **36 tests, 0 failed, 4 ignored**. In particular, the tiny synthetic
checkpoint's GDN projection/convolution weights are now nonzero, and its
interleaved-request cached-chunk logits still match the uncached reference.
QSA selector/mask and staged-cache tests, HC scalar-reference tests, PLE
full-vs-chunk neural-output test, and affine-Q4 mmap row test also pass in this
run. This is materially stronger than the earlier all-zero fixture, but it is
still a tiny synthetic model: it does not exercise real QSA layer weights,
real PLE projection/table values in a model forward, or the 40-layer checkpoint.

The shared plain-expert MoE dispatch regression passes separately on Metal
(1/1). `cargo check -p rmlx-models --lib`, strict library Clippy,
`cargo fmt --check`, and `git diff --check` pass. A sandboxed duplicate test
attempt failed because MLX did not get a default GPU stream; do not interpret
that as a model failure—the supported Metal invocation above is the valid test
result.

**Architecture gate remains closed:** this code is an experimental native
text-model construction/reference and chunk-cache implementation, not a
registered production architecture. No real-checkpoint weights were loaded,
no reference-model logits/tokens were compared, and no server dispatch or
production inference was tested. Therefore the four Basalt-derived ideas are
not all “done”: QSA/indexer-safe cache and PLE out-of-core have synthetic
correctness evidence but no real-model proof or measured serving benefit;
Qwen4-specific speculative drafting and role-based mixed-precision A/B remain
deferred until the real baseline is established. Do not enable these paths in
production or claim speed/memory/quality gains on this evidence. No full model
was loaded, no production process was stopped, and no commit or push was made.

### Real checkpoint metadata revalidation — 2026-12-12

Re-ran only the three explicitly scoped, weights-free fixture checks against
`qwen4_unsloth_vs_sushi_20261209/models/unsloth-qwen4-mlx-4bit/config.json`:
real config/schedule and text-only tensor index (2 checks total), plus the
full safetensors-header inventory/shape contract. Results: **3 passed, 0
failed**. The validator mmap-opens the indexed shards and reads
headers; it does not dequantize tensors or construct the model. A mistakenly
broad `--ignored` invocation was interrupted immediately after it started
unrelated package tests; no model-load fixture was selected by that command.
This revalidation upgrades confidence in the exact checkpoint's metadata and
shape contract only. It is not a weight-load, forward, reference-logit, cache,
or serving proof.

### Qwen4 final projection contract correction — 2026-12-12

A source-to-loader audit against the installed `mlx_vlm.models.qwen4_exp`
reference found a concrete end-to-end blocker missed by the header-only test:
Qwen4 has **no final RMSNorm tensor or operation**. Its final
`hyper_connection_mixer` normalizes each stream, merges them, and sends the
merged hidden state directly to the LM head. The rMLX loader had nevertheless
required `{prefix}.norm.weight` and applied an additional RMSNorm. Removed that
nonexistent tensor requirement and extra norm from both cached and uncached
logit paths. The tiny safetensors loader fixture now intentionally omits a final
norm tensor, matching the real checkpoint contract. Both native construction
and nonzero-GDN cached-versus-uncached Metal tests pass (2/2); library check,
strict Clippy, formatting and diff checks pass. This is reference-source
alignment plus synthetic loader/cache proof—not a real-checkpoint logit
comparison. The real fixture's config/header contract still passes, but full
model loading, QSA/PLE real-weight forward, and reference logits remain open.

The checkpoint-header regression now explicitly asserts that the target's
`language_model.model.norm.weight` is absent. The real local checkpoint contract
test still passes after that assertion, confirming the loader no longer needs a
phantom final norm for this exact snapshot. The supported-runtime Qwen4 suite
was rerun after the correction: **36 passed, 0 failed, 4 fixture-only ignored**.

### QSA and PLE reference audit — 2026-12-12

A line-by-line comparison with the installed `mlx_vlm.models.qwen4_exp.language`
reference found and fixed two additional math/shape defects:

- QSA `index_qk_proj` emits `(indexer_n_heads + 1) * indexer_head_dim`
  (configured query heads plus the single indexer KV head), not
  `2 * indexer_n_heads * indexer_head_dim`. The previous check rejected the
  real fixture's 4-query-head layout. The Metal test now uses two query heads
  and one KV head and passes; the actual checkpoint's header validator
  independently checks its configured projection dimensions.
- PLE's signed gate is `sqrt(max(abs(score), 1e-6)) * sign(score)`. The old
  implementation used `sqrt(max(score^2, 1e-6)) * sign(score)`, which is not
  equivalent. Corrected it and added a scalar MLX test with positive, negative,
  and zero scores; it passes.

Added a nonzero synthetic full-attention/QSA checkpoint model test. It compares
uncached logits with cached chunk logits while interleaving two independent
requests; both requests match exactly. This exercises QSA target attention,
selector/indexer cache staging, and model-level request-cache wiring together.
It is not a real-weight/reference parity result. The current full Qwen4 component suite passes **38 tests, 0 failed, 4 ignored**
on the supported Metal runtime.

The real Qwen4 PLE table fixture was also re-tested after the selector/gating
corrections: mmap-open the actual 128-shard affine-Q4 table, dequantize two
requested rows, and verify the bounded-row-cache statistics and 144 payload
bytes copied. Result: **1 passed**. This remains storage-row evidence; no PLE
neural projection was run with real checkpoint weights.

### Tiny model cross-implementation parity — 2026-12-12

The synthetic interleaved-cache QSA fixture can optionally export its
checkpoint and rMLX logits by setting `QWEN4_REFERENCE_EXPORT_DIR`. The
reference is the installed `mlx_vlm.models.qwen4_exp` implementation (the
`mlx_lm` package in this environment does not implement `qwen4_exp`). With a
two-layer full-attention+GDN schedule, multi-query QSA indexer, nonzero
projections, router/head/embedding tensors, and `[3,4,5,6]` input, the
`mlx_vlm` and rMLX logits match **exactly** (`shape=(8,)`, max absolute
difference `0.0`). This proves only a tiny synthetic model, not real 35B
weights, production quant overrides, or the PLE-bearing full model.

### Request-cache context ceiling — 2026-12-12

Added `Qwen4ExpText::new_cache_with_max_seq` so request construction can use
rMLX's resolved per-request context ceiling rather than the generic KV-cache
default. The normal `new_cache` now derives the model-declared ceiling, and
`Qwen4ExpCache::forward_chunk` rejects an append that would exceed its ceiling
before running any layer or mutating state. Added a tiny-checkpoint regression
for an oversized initial chunk: it asserts the typed error and confirms the
cache offset remains zero. The focused test initially could not initialize
MLX's default GPU stream in the sandbox; rerun with the repository-supported
Metal runtime passed (1/1). `cargo check -p rmlx-models --lib` and strict library
Clippy pass. This is a cache-boundary correctness improvement only: the model
is still not registered in common `Architecture` dispatch and does not yet have
a production generation/prompt-cache/SSD integration. No real checkpoint
weights were loaded and no production service was stopped.

### QSA prefill-cache lifecycle proof — 2026-12-12

Added explicit Qwen4 request-cache `enter_prefill`, `eval_prefill_state`, and
`exit_prefill` lifecycle methods. They transition every QSA KV cache in lockstep,
flush QSA/GDN/PLE state between prompt chunks, and attempt to finalize all QSA
layers even if one finalization fails (then poison the request cache). The
interleaved two-request QSA fixture now exercises two-chunk bulk prefill, state
evaluation, prefill finalization, then one-token decode; both resulting logits
match their uncached full-sequence references exactly. The supported Metal run
passes 1/1. This closes a gap in the previous synthetic QSA proof, which had
appended chunks outside the same lifecycle the serving prefill path must use.
It remains a two-layer synthetic checkpoint—not a real-weight Qwen4 serving or
multi-agent throughput proof. A fixture without a declared context length now
uses rMLX's standard KV sequence ceiling; the real checkpoint's declared
context is retained and passed through its per-request cache construction.

### Native architecture integration and proof checkpoint — 2026-12-13

The text-only `Qwen4MoeForConditionalGeneration` path is now registered in
rMLX's common architecture dispatch, with load, sequence-forward, generation,
metadata, and KV-byte metric access wired through the shared APIs. The loader
requires `language_model_only=true`, preventing the text-only implementation
from silently accepting a multimodal checkpoint. Qwen4 request caches enforce a
configured context limit before mutating state. The generation path uses the
shared decode context/pipeline, request-local Qwen4 cache, cancellation,
sampling, and context handling. Qwen4 prefill chunk selection, thinking support,
and Qwen-style XML tool-parser fallback are also connected. The large Qwen4
architecture variant is boxed to avoid inflating the common dispatch enum.

Verification performed on 2026-12-13:

- Sandboxed `cargo test -p rmlx-models qwen4_exp --lib` cannot run MLX tests:
  MLX reports “no default Gpu stream” and empty arrays in the unavailable
  Metal stream. This is an environment/runtime failure, not passing evidence.
- The same focused suite under the supported host Metal runtime passed:
  **40 passed, 0 failed, 4 ignored**. It includes synthetic QSA/GDN model
  cached-vs-uncached chunk checks (including interleaved request caches),
  generation/cache accounting, context-overflow immutability, QSA indexer/cache
  lockstep and truncation/round-trip/slot isolation, PLE chunk continuity, HC
  math, and selective affine-Q4 PLE row reads.
- Four ignored local-checkpoint fixture tests passed when explicitly enabled:
  config parse, text-only safetensors header/tensor contract, PLE mmap/read,
  and required/malformed tensor checks. These inspect metadata/selected PLE
  rows; they do **not** load or infer the 35B checkpoint.
- Architecture dispatch tests: **13 passed**. Qwen tool parser suite:
  **36 passed**.
- `cargo fmt --check`, model/server `cargo check`, strict model/server
  `clippy -D warnings`, and `git diff --check` passed.

This is a meaningful synthetic correctness gate, but **not real-weight
correctness**: synthetic layer weights are mostly zero or small deterministic
fixtures. No full local-checkpoint forward, reference-logit/greedy-token parity,
production server request, or performance/memory comparison has been run. The
full checkpoint was not loaded and no production service was stopped.

| Basalt-derived idea | What is in rMLX now | Evidence / decision |
|---|---|---|
| QSA/indexer-safe cache | QSA selector/indexer and transactional cache are connected in the Qwen4 experimental model; request-local state, commit/truncate, context limits are covered | Synthetic chunked/interleaved tests pass. Real-weight QSA parity, prefix reuse, SSD spill/hydrate, rejection rollback at full real model, and multi-agent service A/B remain unproven. Keep speedup claims disabled. |
| Qwen4 speculative drafter | Not implemented | Must wait for real-weight baseline parity. Draft hidden-state taps/selectors/vocabulary and exact speculative acceptance need target-specific proof; then compare against no speculation on multi-agent, multi-turn code/tool traces. |
| PLE out-of-core | Affine-Q4 mmap selective-row path and bounded row cache are implemented and exercised by tiny and local-checkpoint row fixtures; chunked PLE state is wired into the experimental model | Correct storage/row access and synthetic chunk continuity pass. Full-logit equivalence and cold/warm latency, page-fault, quality, and memory A/B remain open. |
| Role-based mixed precision | Not implemented/evaluated | Requires real-weight quality/throughput/memory comparisons against the currently supported checkpoint formats. No codec or precision policy should be changed before the baseline gate. |

**Next safe gate:** run the exact local MLX reference and rMLX on a controlled,
non-production GPU window: first prompt/logit/token parity on one request, then
cache chunk/replay/truncate parity, and finally interleaved multi-agent and
multi-turn traces while recording TTFT, aggregate/per-agent decode, peak memory,
and quality. Only after this baseline passes should speculative drafting and
role-based precision be implemented or enabled; measure PLE cold/warm access
and QSA cache reuse in the same workload matrix. No commits or pushes have been
made.


### Reference harness audit correction — 2026-12-13

Re-running the checked-in parity harness against the actual installed evaluation
virtualenv found the script imported `mlx_lm`, which has no `qwen4_exp` model
class here. After switching to `mlx_vlm.utils.load_model` and supplying the
minimal vision/text config required by that wrapper, the first comparison was
wrong by a factor of two: the script had manually overwritten zero-centered
Qwen4 RMSNorm weights with ones. The installed Qwen4 reference's norm already
computes `1 + weight`, so that rewrite applied the base scale twice. Removed
the rewrite and re-ran the exact tiny exported QSA fixture:

```text
shape=(8,), max_abs_diff=0.0, exact=True
```

This confirms the synthetic cross-implementation result with the actual
installed Qwen4 reference and fixes the harness so it can be reproduced. The
previous description of an `mlx_lm` sanitizer special case and manual `1+w`
conversion was inaccurate and is superseded here. The local 35B checkpoint is
still not loaded; real-weight parity and serving metrics remain open.

The corrected parity harness also now has an explicit full-checkpoint gate, kept
ignored so it cannot accidentally load 35B weights during ordinary test runs.
In a reserved GPU window, it can export rMLX logits via
`QWEN4_FULL_CHECKPOINT=<checkpoint-dir>` and
`QWEN4_RMLX_LOGITS_PATH=<output-file>` with the test
`real_checkpoint_exports_rmlx_logits_for_reference_comparison`; the Python
script accepts that output through `--rmlx-logits`. It is compile-checked but
intentionally not executed against the full checkpoint yet.

Final suite count after adding the full-checkpoint gate: **40 passed, 0 failed,
5 ignored**; the extra ignored test is the deliberate full-weight parity test.

### PLE bounded-cache microbenchmark and LRU correction — 2026-12-13

Added an opt-in CPU component microbenchmark over 512 deterministic random row
IDs from the actual PLE table (72 packed bytes/row), plus a synthetic three-row
LRU-order regression. The first measured warm-cache lookup took 7.654 ms for 512
rows; inspection showed the LRU hit path used `VecDeque::retain`, making each
hit scan the recency list. Replaced it with an O(1) linked LRU stored alongside
the row map, with a race-safe duplicate-fill check, and added a test sequence
that distinguishes true LRU from FIFO.

After the correction, the same single-run component benchmark reported:

- mmap/cache first lookup: 1,228 ms (includes cold host page faults; not a
  repeatable isolated storage-latency estimate);
- same 512 rows with the packed-row cache warm: 0.629 ms;
- no row cache, first lookup after those pages had already been touched: 2.331
  ms; repeated: 0.597 ms.

The warm cache dropped from 7.654 ms to 0.629 ms in this run, consistent with
removing O(n²) recency maintenance. However, compared with a no-cache lookup
under already-warm OS file pages, it was slightly slower (0.629 vs 0.597 ms).
This is a component microbenchmark with one measured sample, not a serving
A/B; it does **not** establish a PLE throughput win. It does show the table
reads only 512 × 72 = 36,864 packed payload bytes rather than materializing
the 160,003,584-row table. Keep the row cache bounded and the PLE path
experimental until repeated cold/warm measurements under realistic memory
pressure and full model quality/throughput comparison justify its default.

After the LRU implementation and recency regression were finalized, the full
Qwen4 component suite was rerun: **40 passed, 0 failed, 6 ignored**. The second
new ignored test is the real-checkpoint PLE component benchmark; the other
ignored tests are checkpoint metadata fixtures and the full-weight parity gate.


A second, more controlled 11-sample alternating run warmed both the row cache
and host file pages before collecting steady-state timings. With the packed row
entry held by `Arc` (avoiding copying three `Vec`s on each hit), p50/p95 were
**537.5/570.0 µs** for cached lookup and **545.5/583.2 µs** for no row cache.
The ~1–2% difference is too small to establish a meaningful performance win;
the cache reduced backing-payload copies from 442,368 to 36,864 bytes for these
samples but did not reduce dequantization/output materialization. The row
payload is 72 bytes (144 bytes was the total for the earlier two-row fixture).
Keep the current O(1), bounded implementation for now, but do not claim a PLE
speedup from this component test.

The controlled 11-sample benchmark was followed by another complete Qwen4 test
run after the Arc-backed row-cache change: **40 passed, 0 failed, 6 ignored**;
`cargo clippy -p rmlx-models --lib -- -D warnings`, formatting, and diff checks
also pass. The full 35B weight parity test remains intentionally unexecuted.

### PLE-enabled chunk test and reference-fixture boundary — 2026-12-13

The tiny interleaved QSA request-cache fixture now enables PLE as well. Under
the supported Metal runtime, the test passes (1/1): both request-local caches
run multi-chunk prefill/finalization plus decode and stay within `1e-3` max
absolute difference from their uncached logits. This is tolerance-based because
full-sequence and chunked kernels produce small float32 rounding differences;
byte equality was too strict. The Qwen4 suite currently passes **40/40** with
**6 intentionally ignored** tests.

The first direct `mlx_vlm` attempt was **not** a PLE parity pass: the synthetic
rMLX fixture stores PLE rows as affine-Q4 triplets while `mlx_vlm` expects dense
embedding rows, resulting in a `(4,8)` vs `(4,64)` shape mismatch. The fixture
now also exports the mathematically equivalent dense BF16 rows solely for the
reference harness; the harness rewrites a temporary safetensors index to use
them, leaving the rMLX affine-Q4 fixture unchanged. The comparator reads rMLX
logits as little-endian float32 and checks a documented `2e-3` absolute
threshold plus greedy-token equality. QSA+PLE comparison now passes with
max-absolute-difference **0.00115966796875** and the same greedy token. This is
close numerical parity, **not bit-exact parity**, and is only for the tiny
synthetic fixture. The earlier no-PLE synthetic comparison remains separate.

After this fixture change, `cargo test -p rmlx-models --lib qwen4_exp::` on
Metal passed **40 passed, 0 failed, 6 ignored**. `cargo check -p rmlx-models
--lib`, strict library Clippy, `cargo fmt --check`, and `git diff --check` all
pass. The full local 35B checkpoint remains unloaded.


### Dense PLE reference bridge and QSA+PLE parity — 2026-12-13

To avoid testing mlx_vlm against rMLX's custom affine-Q4 container, the tiny
fixture now exports a second, dense BF16 PLE shard with values exactly matching
the affine rows' zero-code-plus-bias dequantization. The reference script builds
a temporary view of the fixture whose index maps the PLE embedding key to that
dense shard; the original rMLX checkpoint and its packed weight/scale/bias
triplet are not altered. Added `--atol` (default `0.002`) and greedy-token
comparison, rather than requiring bitwise equality across different MLX
execution paths.

On supported Metal, the PLE-enabled interleaved QSA cached-vs-uncached test
passes (1/1), and the reference comparator passes with max absolute logit
difference **0.00115966796875**, same greedy token, and `exact=False`. This is
synthetic QSA+PLE cross-implementation evidence with a stated tolerance; it is
not full-checkpoint evidence and is not bit-exact. The entire focused Qwen4
suite again passes **40 passed, 0 failed, 6 ignored**; `cargo check`, strict
Clippy, formatting, and diff checks pass. Python compilation of the comparator
is also checked. The full 35B checkpoint remains unloaded, so speculative
acceptance and role-precision quality/performance remain gated on a reserved
real-weight run.

### GPU-window readiness check — 2026-12-13 01:25 +07:00

A read-only process/LaunchAgent inspection found the coder server, Gemma chat,
fast 7B, OCR, STT, embedding, gateway classifier, healthcheck, and coder
watchdog jobs active. The current 35B production coder and other inference jobs
therefore still occupy the host; no full-checkpoint test was launched and no
service was stopped. Reclaiming the GPU safely requires explicit confirmation
of the exact stop set and its automatic restoration at **06:00 on 2026-12-14
(+07:00)**. Component and tiny-reference tests remain safe and complete as
recorded above.

### Revalidation of real-checkpoint metadata and PLE access — 2026-12-13

Against the local Unsloth Qwen4 MLX fixture, the three explicit weights-free
checks passed: config parse, text-only index contract, and the full safetensors
header/shape inventory (**3/3**). The PLE mmap fixture also passed on the
supported host runtime and read/dequantized two real rows (**144 packed bytes**)
without materializing the table.

Repeated the 512-row PLE component benchmark on the real table. The first
cached access included cold host page faults (**1,288.987 ms**); after warming
both row and OS page caches, cached lookup p50/p95 was **547.500/567.000 µs**,
while no-row-cache lookup was **545.666/573.500 µs**. The bounded row cache
reduced packed payload copies from **442,368 to 36,864 bytes** across measured
steady-state samples, but p50 was effectively unchanged/slightly slower. This
supports selective out-of-core access and lower payload copying, not a serving
latency win. The full checkpoint was not loaded, and no production service was
stopped.

### Qwen4 DFlash2 causal-mask compatibility — 2026-12-13

The locally cached serving drafter `RadixArk/Qwen4-35B-A3B-Dflash2` has
`is_causal=true`, `block_size=8`, hidden width 2,048, and target taps
`[19,23,27,31,35]`. The previous rMLX DFlash2 config gate refused every causal
checkpoint, despite the installed `dflash.model_mlx.DFlashAttention` reference
having an explicit causal sliding-window branch. rMLX now supports both modes:
context rows remain sliding-window bounded, while a causal draft query reads
only block keys up to itself; earlier block keys remain available even for a
block wider than the context window. The existing bidirectional mask remains
unchanged.

Evidence: the DFlash2 focused Metal suite passes **41/41**, including a
cell-by-cell oracle for causal masks in BF16 and F32, a block longer than its
window, the pre-existing bidirectional/reference suite, and config acceptance
for both values. An ignored weights-free test parsed the actual cached Qwen4
DFlash2 config and verified its causal flag, block size, hidden width, and
layer taps. `cargo check`, strict Clippy, formatting, and diff checks pass.
No DFlash2 weights were loaded.

This is **not yet Qwen4 speculative serving support**. The shared DFlash2 round
loop still wires its verifier seams only for Qwen3.5-family target models; it
needs Qwen4 hidden-state tap/HC handling, verifier embedding/head integration,
and actual candidate/acceptance parity before the drafter can run against the
Qwen4 target. Do not enable or benchmark this as a Qwen4 speculative path yet.

### Revalidation after the 2026-12-13 handoff — 2026-12-13

This section supersedes earlier statements that the Qwen4/DFlash2 focused suites
were green. The current checkout was rerun serially through the repository's
Metal claim wrapper (so this was not an unclaimed concurrent GPU test):

- `target/debug/rmlx claim run -- cargo test -p rmlx-models --lib qwen4_exp:: -- --test-threads=1`
  **failed: 15 passed, 25 failed, 6 ignored**. Many failures occur before
  numerical assertions because MLX arrays report empty shapes (`[]`); others
  surface shape-validation errors downstream. This run does not prove the new
  math wrong, but it also cannot be counted as correctness evidence.
- `target/debug/rmlx claim run -- cargo test -p rmlx-models --lib speculative::dflash2:: -- --test-threads=1`
  **failed: 16 passed, 25 failed, 1 ignored**, with a similar pattern of
  malformed/empty MLX array shapes. In particular, the causal-mask GPU test
  did not reach a usable cell-by-cell comparison in this run. The prior 41/41
  and current 42-test suite results must not be represented as a fresh pass for
  this checkout/runtime.
- `cargo check -p rmlx-models --lib`, strict library Clippy, `cargo fmt
  --check`, and `git diff --check` pass.

The claim wrapper acquired `/var/tmp/rmlx.claim`; no production process was
stopped, no service restoration schedule was created, and the full checkpoint
was not loaded. At this point, the four Basalt-derived tracks are **not all
proved or complete**: (1) QSA/indexer request-local state and PLE selective-row
storage exist but their current MLX-backed tests need a healthy test runtime;
(2) Qwen4 DFlash2 causal mask support exists, but Qwen4 verifier integration
and end-to-end speculative parity are absent; (3) PLE mmap access exists, but
its measured component lookup does not show a meaningful latency win; (4)
role-based precision remains unimplemented pending a real-weight quality/memory
baseline. Do not enable or market any of these as a serving speedup yet.

Next safe gate is to diagnose the MLX array/runtime test failure using a minimal
rmlx-mlx reproducer under the supported test invocation, then rerun the tiny
Qwen4 component/cache/reference tests. Only after those pass should the Qwen4
DFlash2 verifier path be wired and tested against exact target-hidden/HC taps.
Full-weight correctness, quality, and multi-agent performance A/B still require
a separately authorized production GPU window; that authorization has not
been received.

### Sandbox-vs-Metal test diagnosis and successful revalidation — 2026-12-13

The prior section's focused failures were reproduced by a generic baseline test,
not isolated to Qwen4: `rmlx-mlx::lib_tests::reshape_basic` fails inside the
sandbox with `MLX gave no default Gpu stream`. A direct MLX stream-affinity
regression test also fails there. Re-running that same stream test outside the
sandbox, serialized under `rmlx claim run`, passes (1/1). This identifies the
observed empty-array/test failures as a sandbox Metal-stream restriction in
this invocation, rather than evidence of a Qwen4 regression. Do not count the
sandbox-only failures as code-correctness failures or as passing tests.

All relevant focused checks were then rerun outside the sandbox through the
Metal claim (no production services stopped and no full checkpoint loaded):

- Qwen4 component/cache suite: **40 passed, 0 failed, 6 intentionally ignored**.
- DFlash2 suite: **41 passed, 0 failed, 1 intentionally ignored**, including
  the causal-mask cell oracle in F32/BF16 and the existing bidirectional path.
- Actual cached `RadixArk/Qwen4-35B-A3B-Dflash2` config-only test: **1 passed**;
  it reads config metadata, not draft weights.
- Real Unsloth checkpoint text tensor/header contract: **1 passed**; it mmap
  reads safetensors headers and does not materialize or dequantize model weights.
- Tiny synthetic QSA+PLE comparison against the Qwen4-capable `mlx_vlm`
  environment: **max abs logit difference 0.00115966796875**, greedy token
  matches, and `exact=False` at the `0.002` threshold. This remains synthetic
  tolerance-based evidence only.

An initial attempt to run the Python comparator with the separate Gemma4
reference venv failed because that environment's `mlx_vlm` lacked Qwen4-Exp;
rerunning it with the installed Qwen4-capable OMLX evaluation venv succeeded.
This is a reference-environment correction, not a model-code change.

These results establish tiny-component/cache behavior and synthetic forward
parity plus the real checkpoint's metadata contract. They still do **not**
prove full-checkpoint logits/token parity, real multi-agent behavior, or any
serving speedup. No production service was stopped or scheduled for restart;
full-weight parity and multi-agent latency/memory/quality gates remain reserved
for an explicitly authorized GPU window.

### Shared architecture dispatch smoke — 2026-12-13

Added `tiny_qwen4_loads_and_forwards_through_shared_architecture_dispatch` to
`qwen4_exp::loader_tests`. Unlike the existing direct-loader fixture, it calls
`crate::arch::load_model`, asserts the returned `Architecture::Qwen4Exp` and
layer count, and executes/evaluates a tiny forward through the common enum. The
test passes under `rmlx claim run` outside the sandbox (1/1). The complete
focused Qwen4 namespace was rerun after this addition: **41 passed, 0 failed,
6 ignored**. This closes the synthetic shared-dispatch wiring gap, not real
35B weight parity.

### Qwen4 DFlash target-hidden contract, independently compared — 2026-12-13

The Qwen4-capable `mlx_vlm` reference's `Qwen4ExpModel` captures a selected
layer only **after applying the shared hyper-connection mixer**. Capturing the
raw flattened `hc_count * hidden_size` residual would therefore have the wrong
shape and semantics for DFlash2's projection. rMLX now exposes
`Qwen4ExpText::forward_seq_with_hidden_taps` and the architecture-dispatch
wrapper; it validates non-empty, in-range, strictly increasing layer IDs and
returns `[1, sequence, tap_count * hidden_size]` of the reference-defined
HC-mixed rows, alongside last-position logits. This API is explicitly
uncached; it is not yet the cached speculative round/verifier path.

The tiny QSA+PLE export fixture now records taps for layers `[0, 1]`. The
reference script asks `mlx_vlm` for the same Qwen4 `capture_layer_ids` and
compares the concatenated captures. Result: logits max-abs difference
**0.00115966796875**, same greedy token; intermediate tap shape `[1,4,8]`,
max-abs difference **0.0018868446350097656**, both within the declared `0.002`
absolute threshold and not bit-exact. The shared architecture-dispatch smoke
now also exercises the tap API. Focused Qwen4 tests pass **41/41** with six
full-checkpoint/metadata tests ignored by policy. This closes the tap-shape and
math-contract question for the synthetic fixture only; round rollback, cached
capture, Qwen4 DFlash end-to-end acceptance, and real-weight parity remain
open.

### Cached Qwen4 hidden-tap seam — 2026-12-13

Added `Qwen4ExpText::forward_chunk_with_hidden_taps` as a cached verifier
seam. Unlike the earlier fresh-sequence tap API, it advances the real
per-request GDN, QSA/indexer, and PLE state once and returns the reference
HC-mixed hidden rows for all positions in the chunk. It validates ordered tap
indices, cache/model identity, context bounds, and poisons the cache if a
forward fails after possible state mutation. This makes chunked capture
available to a future Qwen4 speculative verifier without changing the existing
uncached reference API.

Proof: `tiny_qsa_checkpoint_interleaved_cached_chunks_match_uncached_logits`
now also captures taps across two cached chunks and compares the joined bytes
against fresh-sequence captures. It passes on Metal (1/1); the complete Qwen4
namespace immediately before this addition passed 41/41 with 6 ignored, and
`cargo check -p rmlx-models --lib`, formatting, and `git diff --check` pass.
The cached tap proof is on synthetic nonzero fixtures. It does not yet provide
speculative cache rollback: GDN tape recording/re-fold, QSA KV/indexer
truncate, and PLE history/convolution rollback must be coordinated as one
request-level transaction before a rejected draft can safely continue. No
Qwen4 DFlash2 serving route was enabled.

The full-model parity/performance tests remain intentionally ignored because
they load all 35B weights and require a reserved GPU window. No production
service was stopped or restarted. Role-based precision remains unimplemented:
there is no quality-gated A/B basis yet, so checkpoint quantization is left
unchanged rather than applying an unproven precision policy.

### Qwen4 speculative cache transaction — 2026-12-13 (supersedes prior rollback gap)

Added request-level `begin_speculative_round`, `commit_speculative_round`, and
`rollback_speculative_round` APIs. They coordinate per-layer state as follows:

- QSA K/V and indexer keys/positions truncate to one target offset.
- GDN recurrent state is refolded from the recurrence tape with no model-weight
  reread, using the existing shared speculative rollback primitive.
- PLE records per-chunk normalized convolution inputs and token IDs, then
  reconstructs rolling n-gram history and the convolution tail at the accepted
  position, including a rejection boundary inside a multi-token verifier chunk.
- Any failure after rollback starts poisons the request cache; invalid accepted
  lengths are rejected without consuming the active transaction. Full accept
  releases tapes without refolding.

Synthetic QSA+GDN+PLE tests now prove exact cached-logit equivalence to streaming
baselines for: zero acceptance, partial acceptance inside one multi-token
chunk, partial acceptance across separate cached calls, and full commit. The
four transaction tests pass on Metal (4/4). The Qwen4 component namespace after
these changes passes 45/45 with 6 ignored; strict library Clippy, test-target
compilation, formatting, and `git diff --check` pass.

This is a cache rollback foundation, **not an integrated Qwen4 DFlash2 drafter**:
there is still no Qwen4 `RoundDrafter`/serve route, no cached verifier API
returning the required per-position target logits plus HC-mixed taps as a single
DFlash round, no draft-weight loading/parity, and no acceptance/quality or
multi-agent throughput benchmark. P2 remains experimental and unavailable to
serving. P4 role-based precision likewise remains deferred pending a real-weight
baseline and quality-gated measurements. Full Qwen4-35B parity and all four
ideas' performance gates remain open; no full checkpoint was loaded and no
production process was stopped.

### Cached verifier logits + taps seam — 2026-12-13

Added `forward_chunk_verify_capture`: one cached Qwen4 forward now returns the
per-position full-vocabulary logits and Qwen4 reference-contract hidden taps
needed to adapt the DFlash verifier (`[1, fed_len, vocab]` and
`[1, fed_len, tap_count * hidden_size]`). Its synthetic test compares the
multi-position cached verifier output to token-by-token cached logits (max
absolute error <= `1e-3`) and confirms exact tap bytes against the cached tap
path. This removes another model-math/cache seam from a future DFlash round
adapter, but does not change the current shared `RoundCtx` cache-stack contract
or register a serving route.

Correction to the immediately preceding test summary: after adding the
zero-acceptance test, the focused namespace result is **45 passed, 0 failed, 6
ignored** (51 total). The cached verifier test was added after that namespace
run and passed independently (1/1); rerun the complete namespace before
counting it in the aggregate. The real checkpoint header/tensor contract was
also re-run CPU-only against the local Unsloth fixture and passed (1/1), without
loading weights.

### Latest Qwen4 speculative-cache regression run — 2026-12-13

The interleaved two-request speculative-round test was run with the supported
Metal claim wrapper and passed (1/1). It begins independent rounds on two caches,
rolls back one request while committing the other, then checks both subsequent
logits against independent streaming baselines. The complete
`qwen4_exp::` namespace was then rerun on Metal: **47 passed, 0 failed, 6
ignored** (53 total). The ignored tests are fixture/full-model gates requiring
the local full Qwen4 checkpoint or an explicit component benchmark invocation.

This confirms only synthetic QSA+GDN+PLE cache semantics and registered Qwen4
unit tests. It does not close real-weight forward parity, full checkpoint
generation, the Qwen4 DFlash2 serving integration, or any multi-agent
performance/quality/memory gate. The four ideas remain in experimental status;
role-based precision stays disabled until measured against a real-weight quality
baseline. No full model was loaded and no production service was stopped.

### Real-table PLE selective-row microbenchmark — 2026-12-13

Ran the opt-in CPU-side mmap/dequant microbenchmark against the local Unsloth
Qwen4 PLE tensor in two working-set sizes (not a model load or serving run):

| Unique rows per sample | bounded-cache p50 / p95 | no-row-cache p50 / p95 | packed bytes read (cached / uncached) |
|---:|---:|---:|---:|
| 512 | 550 / 568 µs | 562 / 573 µs | 36,864 / 442,368 |
| 4,096 | 3,721 / 3,774 µs | 3,892 / 4,412 µs | 294,912 / 3,538,944 |

These are 11-sample, warmed host-page-cache component measurements of 72-byte
packed rows plus MLX CPU dequant/output materialization. The bounded row cache
reduced packed reads by 12x for 512 rows and 12x for 4,096 rows; measured
end-to-end lookup improvement was small (about 2% and 4% at p50 respectively,
with higher p95 variability at 4,096). First-call values (1.26 s and 2.20 s)
include one-time MLX/runtime setup and are not cold-SSD estimates. This supports
the selective-read/memory-footprint path, but does **not** demonstrate a
meaningful serving-latency gain or justify a larger cache; GPU decoder
integration, page-fault/I/O behavior under memory pressure, and multi-agent
serving A/B remain open. PLE stays experimental.

### Qwen4 DFlash2 round integration — 2026-12-13

The previous status saying that no Qwen4 DFlash2 route existed is superseded.
The shared speculative loop now supports the Qwen4 unified request cache: each
round transacts QSA/indexer, GDN recurrence, and PLE history together; the
verifier captures per-position logits and target taps; and DFlash prefill is
chunked while retaining only the bounded conditioning tail. A synthetic
Qwen4 round-loop test produces token IDs equal to plain greedy. The real local
~1.5 GB DFlash2 sidecar was loaded on CPU and completed one draft block. This
proves neither the sidecar's draft quality nor target-model correctness: the
test drafter has zero decoder layers, and the 35B target weights were not
loaded. Therefore this remains an experimental, unavailable-to-production
path until real-weight target/drafter parity and multi-agent, multi-turn
quality/latency/memory A/B gates pass.

Verification rerun on 2026-12-13: `cargo fmt --check`, `git diff --check`,
`cargo clippy -p rmlx-models --lib -- -D warnings`, and
`cargo check -p rmlx-models --tests` passed. A DFlash2 full namespace run was
attempted both directly and via `target/debug/rmlx claim run`; both produced
25 failures among 43 tests. Most MLX-backed tests failed before numerical
assertions because arrays had empty shapes or MLX reported `no default Gpu
stream`; one snapshot loader assertion also returned an empty codebook. Thus
the earlier handoff's green namespace result could not be reproduced in this
run and must not be treated as current verification. The claim wrapper acquired
and released its claim successfully; no production process was stopped and no
35B target checkpoint was loaded. Resolve the MLX test-stream/runtime issue,
then rerun before claiming these tests pass.

### Corrective verification note — 2026-12-13

The just-mentioned Qwen4 speculative-integration checks do **not** reproduce in
the current shell/runtime. A full claimed-metal run of
`cargo test -p rmlx-models --lib qwen4_exp:: -- --test-threads=1` acquired the
repository Metal claim but ended **15 passed, 34 failed, 6 ignored**. Failures
span even primitive MLX array construction and report empty shapes (`[]`),
including HC, QSA, PLE and the synthetic round-loop tests. A separately
claimed DFlash2 namespace run ended **16 passed, 25 failed, 2 ignored**, with
the same empty-array / `no default Gpu stream` pattern plus an empty codebook
in one loader test. The test processes did not establish a usable MLX stream
merely by holding the claim. These are failed verification runs—not evidence
that the numerical implementations are wrong, and not green tests. The
previously recorded green counts describe prior invocations only and must not
be used as the present gate. Resolve the test/runtime initialization first,
then re-run; leave all features experimental until the results are green.

### Host Metal re-verification — 2026-12-13

The earlier corrective failures were caused by running MLX tests inside the
restricted sandbox, where the library could not create its default GPU stream.
A shared test initializer now creates the per-test-thread MLX CPU/GPU defaults
before these fixtures construct arrays. This does not change production model
execution; GPU tests are explicitly ignored in the default unit gate and must
run serialized under the claim with host Metal access. The default Qwen4
namespace then passed **36 passed, 0 failed, 19 ignored**. All 13 tiny-checkpoint
GPU tests were separately selected and passed under one claim (13/13), including
loader dispatch, cached-vs-uncached logits, chunked prefill, speculative
rollback/commit, and interleaved request isolation. The complete DFlash2
namespace passed **41 passed, 0 failed, 2 ignored**. The ignored local Qwen4
DFlash2 native-loader test also passed (1/1) after pointing it at the cached
sidecar config; it loaded the ~1.5 GB drafter on CPU and did not load the Qwen4
35B verifier. The independent Qwen4 GDN formula test passed (1/1) as a normal
CPU test after its stale GPU-only ignore was removed.

This resolves the MLX test-stream blocker for these suites. It does not resolve
the larger proof gates: the synthetic Qwen4 DFlash round has a zero-layer test
drafter, full-weight Qwen4 target parity is still unrun, the real draft block
forward test remains only a drafter-side check, and no multi-agent/multi-turn
quality, latency or memory A/B has been performed. All four Basalt-derived
ideas remain experimental and are not enabled for production serving.

The host verification also reran the real-checkpoint metadata gates against the
locally cached Unsloth MLX snapshot without loading weights: config plus index
contract **2/2**, and full safetensors tensor-inventory validation **1/1**.
`check_gpu_tests_ignored.sh` now passes after marking the 13 tiny-checkpoint
Metal tests as explicitly ignored for the default parallel unit gate. This is
checkpoint namespace evidence only; full-weight forward/logit parity remains
unproven.

### Fresh synthetic parity and nonzero real-sidecar execution — 2026-12-13

Re-ran the tiny QSA+PLE `mlx_vlm` comparator under the Metal claim. The logit
max-absolute difference remains `0.00115966796875` (same greedy token, not
bit-exact); the captured HC-mixed tap max-absolute difference is
`0.0018868446350097656` at the declared `0.002` tolerance. This confirms the
checked-in reference script and previously exported fixture still reproduce
the documented synthetic result.

Strengthened the opt-in local DFlash2 sidecar test to feed deterministic,
nonzero BF16 draft-block and Qwen4-width hidden-tap tensors through the actual
cached RadixArk weights, then assert the output is finite and nonzero. The
~1.5 GB CPU-only sidecar test passed (1/1) under the claim. This is a meaningful
real-weight execution smoke, not an oracle comparison: it still proves no
DFlash logits/token parity, target-side acceptance rate, or serving gain.

### Qwen4 request-cache memory-accounting audit — 2026-12-13

Audited the native Qwen4 request-state construction and accounting path. The
unified cache has one state variant per decoder layer: QSA layers own a
`QsaIndexerCache` (the single target `KvCache` plus selector keys, positions,
and cached block summaries); GDN layers own one `LinearAttnCache` (convolution
and delta recurrence plus any armed speculative tape). PLE state is attached
only to layers that declare PLE. `Qwen4ExpCache::resident_bytes` sums those
layer states; no parallel legacy `Vec<KvCache>` is constructed alongside the
unified Qwen4 cache. Model weights and transient kernel/workspace allocations
are intentionally outside this request-cache estimate.

The byte walk includes the live QSA/GDN/PLE arrays and speculative tapes. One
observability boundary remains intentional: generation that exits immediately
after prefill (for example `n_tokens == 1` or EOS on the first selected token)
does not mint `PostDecode`, so it does not publish a new KV-byte sample; the
sequence-tagged counter prevents a caller from mistaking the previous
request's sample for the current one. The normal decode path records the total
only after the decode loop. This is a reporting gap for short-circuit requests,
not evidence of duplicate cache allocation or a cache-size undercount in the
normal post-decode path. Changing that contract would require an explicit
prefill-complete witness and a decision about decode-time allocations; it was
not weakened in this audit.

Verification: the focused tiny-checkpoint generation/accounting test passed
(1/1) under `target/debug/rmlx claim run` with host Metal access. The same test
failed inside the restricted sandbox before model execution because MLX could
not create its default GPU stream; that run is not counted as a code failure.
This proves the request path emits a nonzero cache-byte sample after decode,
not an exact correspondence to process-wide Metal allocation or full-weight
35B memory use. No production service or full checkpoint was started.

The complete Qwen4 namespace was also rerun on 2026-12-13 under the Metal
claim after the sandbox-only attempt reproduced its missing-stream failure:
**36 passed, 0 failed, 19 ignored**. GPU tests remain individually gated and
were not included in this default namespace result; the separately claimed
focused generation/cache-byte test passed 1/1.

### PLE integration status correction — 2026-12-13

The preceding selective-row benchmark paragraph's phrase “GPU decoder
integration ... remain open” was stale. Source audit confirms that this is
already wired: `qwen4_exp::loader` opens one `PleMmapTable` for each configured
PLE layer, `Qwen4PleLayer::forward_cached` performs hashed selective row
lookup, and `Qwen4DecoderLayer::forward_cached` applies that layer during
request inference. The cached-vs-uncached PLE layer fixture also compares the
projection/norm/gate/convolution outputs across chunking, and passed in the
Metal-backed Qwen4 suite. The real-table microbenchmark still measures only
row lookup/dequantization, not decoder serving latency, cold page faults,
concurrent-agent contention, or end-to-end quality/throughput/memory. Thus PLE
integration and synthetic chunk correctness are established; production
benefit remains unproven and PLE remains experimental. No cache-size change is
justified by the 2–4% component p50 result.

The cited PLE neural-layer parity test was rerun independently on 2026-12-13
under the host Metal claim: **1 passed, 0 failed**. `cargo fmt --check`,
`cargo check -p rmlx-models --tests`, and `git diff --check` passed after
removing the now-stale `dead_code` allowance on the loader-wired PLE layer
constructor.

### Current-source reference fixture regeneration — 2026-12-13

Regenerated `/private/tmp/qwen4_reference_export` from the current Rust source
by rerunning `tiny_qsa_checkpoint_interleaved_cached_chunks_match_uncached_logits`
under the Metal claim (1/1 passed), then immediately ran
`qwen4_reference_parity.py` with the Qwen4-capable OMLX evaluation venv against
`mlx_vlm`. Result: final-logit max absolute difference `0.00115966796875`,
same greedy token, and concatenated tap max absolute difference
`0.0018868446350097656`; both are within the harness's `0.002` tolerance, but
neither is exact. This closes stale-fixture concern for the synthetic oracle
run only; it is not full-checkpoint parity.

The same PLE audit found the internal `lookups` and `rows` statistics were
previously aliases of `cache_hits + cache_misses`, despite comments implying
call count versus row count. They now use relaxed atomic request counters:
`lookups` counts `lookup()` invocations and `rows` counts requested row IDs
(including duplicates), while hit/miss/bytes remain cache/backend counters.
The affine-Q4 fixture test now asserts these values across duplicate requests
and LRU eviction; under the host claim it passed **1/1**. Strict library
Clippy, test-target check, formatting, and diff whitespace checks pass.

### Real-sidecar DFlash2 candidate-selector parity — 2026-12-13

Extended the opt-in RadixArk sidecar test to execute the production `select_chain`
path with seven rows from the real drafter's final hidden output, a fixed anchor
(token 1234), and deterministic, non-tied synthetic verifier logits across the
full 248,320-token vocabulary. The installed `z-lab/dflash.model_mlx`
`CandidateSelector.select` received the same inputs and weights on the same
Metal backend. The seven selected ids matched exactly:
`[154361, 33554, 181201, 80528, 228175, 127502, 26829]`. This is exact parity
for the selector/codebook scoring and candidate path on the real sidecar; the
prior five intermediate decoder traces and final hidden output were also
bit-identical on Metal.

Scope: synthetic verifier logits are deliberate, and the Qwen4 35B verifier
was not loaded. This does not establish real verifier-logit candidate-set
parity under ties, acceptance rate, task quality, or multi-agent serving gain.
The result supports keeping the drafter/selector as an experimental integration,
not enabling speculative decoding by default. The reference run and Rust test
both completed successfully under the Metal claim.

### Focused speculative/cache regression rerun — 2026-12-13

Re-ran two small-checkpoint GPU gates under the host Metal claim against the
current working tree. `dflash2_round_loop_runs_on_qwen4_and_matches_plain_greedy`
passed **1/1**: speculative DFlash2 generation matched plain greedy output on a
tiny QSA+PLE Qwen4 verifier and did execute a draft block. Its drafter is
intentionally zero-layer, so this validates Qwen4 verifier/cache round
integration and greedy acceptance semantics, not the real five-layer drafter's
end-to-end draft quality or speedup.

`qwen4_speculative_rounds_are_isolated_across_interleaved_requests` also
passed **1/1**. Two separate request caches were prefetched with different
prompts, opened into speculative rounds, then interleaved; one was rolled back
and the other committed. Subsequent logits matched independently replayed
baselines byte-for-byte. This is cache isolation evidence for two serialized
interleaved requests on synthetic weights, not simultaneous server agents or a
full-weight multi-agent load test.

### Server-side DFlash2 routing gate — 2026-12-13

Ran the server's actual speculative-declaration suite (the test module is
`engine::speculative::speculative_tests`, not `engine::speculative_tests`):
**23 passed, 0 failed**. This covers declaration-based drafter selection,
explicit-kind contradiction handling, declared block-size clamping, and the
regression ensuring DFlash and DFlash2 snapshots do not route to one another.
It validates dispatch policy only; it does not load the production pair or
exercise concurrent HTTP requests.

### Non-zero DFlash2 trunk in the Qwen4 round-loop oracle — 2026-12-13

Strengthened `dflash2_round_loop_runs_on_qwen4_and_matches_plain_greedy`: the
fixture now uses one deterministic **non-zero** DFlash2 decoder layer, including
attention projections, SwiGLU MLP, both dynamic convolutions, conditioning
projection, and non-zero selector weights/codebooks. The tiny QSA+PLE Qwen4
verifier's speculative token sequence still matches plain greedy exactly, and
the test confirms that more than one draft block ran. The focused host-Metal test
passed **1/1** on the current tree; formatting and test-target compilation pass.

This supersedes the preceding zero-layer-fixture limitation for this synthetic
integration test. It does not supersede the separate real-sidecar parity scope:
the tiny drafter's weights are synthetic, while the real 5-layer sidecar has
only been checked as a drafter forward plus selector against the MLX reference
with synthetic conditioning/logits. Full Qwen4 verifier weights, task quality,
latency, throughput, memory, and simultaneous multi-agent service behavior
remain unmeasured.

### Reproducible concurrent-agent A/B harness — 2026-12-13

Added `scripts/qwen4_agent_load.py` and `docs/QWEN4_AGENT_LOAD.md` to make the
remaining multi-agent gate runnable without changing/stopping a server. The
harness sends synchronized request waves for N agents over multiple turns,
retains independent per-agent histories, fixes seed/sampling parameters, and
records p50/p95 TTFT and request latency, token usage/aggregate throughput,
full response text and hashes, the input-workload digest, and sampled
`rmlx_process_phys_footprint_bytes`. It explicitly records the scope: the
current server queues one generation at a time; these are concurrent clients
and queue contention, not parallel decode. Hash equality is an exact-output
signal only, not a semantic quality score.

The no-network harness self-test passed for SSE/usage parsing, two agents over
two history-carrying turns, per-agent result summaries, prompt digest, and
memory-metric sampling. Python bytecode compilation passed. No target server was
started and no GPU inference was measured; the new driver is preparation for,
not a substitute for, the authorized full-weight A/B window.

### Paired multi-agent result analysis — 2026-12-13

Added `scripts/qwen4_agent_compare.py` alongside the load driver. It refuses
A/B files with different prompt digests, model/sampling/load settings, failed
requests, or missing agent-turn rows; verifies response-text hashes; reports
exact-output match fraction and relative throughput/latency/sampled-footprint
deltas; and preserves paired response text for manual or external semantic
quality review. Its self-test passed, including the mismatched-workload refusal
case. This completes the reusable harness/analysis path, not the full-weight
measurements themselves.

### Current-tree Qwen4 Metal regression gate — 2026-12-13

Reran `qwen4_exp::` under the host Metal claim on the current tree: **36 passed,
0 failed, 19 ignored**. Then explicitly selected the 13 tiny-checkpoint Metal
integration tests (excluding the single test that loads the full 35B checkpoint):
**13/13 passed**. This set includes the now non-zero one-layer DFlash2-vs-greedy
round test, chunked DFlash prefill/tap capture, cached per-position verifier
logits, QSA/GDN/PLE speculative commit and rollback, zero acceptance, interleaved
request isolation, context-limit refusal, cached-vs-uncached logits, generation
KV-byte reporting, and shared architecture dispatch. It is synthetic/tiny
checkpoint evidence only; the ignored full-weight export/parity test remains
reserved and was not run.

### Fresh real-checkpoint metadata recheck — 2026-12-13

Re-ran the ignored fixture-backed metadata gates against the local
`unsloth-qwen4-mlx-4bit` snapshot without initializing model weights:
`qwen4_fixture_index_has_text_only_decoder_tensor_contract` passed **1/1**,
and `real_checkpoint_satisfies_the_qwen4_text_tensor_contract` passed **1/1**.
The latter parsed the real safetensors shard headers and validated all required
text tensor shapes/dtypes plus negative cases; it completed in about 10 seconds.
An initial test invocation used an incomplete Rust test filter and selected zero
tests; it was corrected to the fully qualified test names, and only the actual
1/1 passes above count.

No GPU/Metal claim was acquired in this check. The PLE mmap/dequant fixture and
tiny Qwen4 integration suite were already separately verified in the earlier
Metal-claim runs documented above; no full 35B tensor payload was loaded here.
The remaining release gate is unchanged: full-weight forward/logit/token parity
and the reserved-window, concurrent multi-agent/multi-turn quality, latency,
throughput and memory comparison. Until then, the four ideas stay split by
evidence: QSA/indexer transactional cache and PLE selective-row path are
implemented experimentally with synthetic/component correctness, DFlash2 has
component/tiny-round correctness but no real-verifier benefit result, and
role-based precision changes are deferred because there is no measured case to
justify changing the checkpoint's existing role policy.

### Checkpoint role-precision contract regression — 2026-12-13

Strengthened the weights-free real-config test to assert that Qwen4 parsing
retains representative role overrides rather than flattening them to the global
4-bit default: routed expert gate/up 4-bit, routed expert down 5-bit, shared
expert 8-bit, GDN/QSA/PLE projections 8-bit, PLE table shards 4-bit, and
embedding/output head 8-bit. The fixture test passed **1/1** without loading
model weights or using Metal. A direct count of the fixture's 876 quantization
overrides is 625 at 8-bit, 210 at 4-bit, and 41 at 5-bit.

This closes the configuration-contract portion of the role-precision idea: the
existing checkpoint policy is preserved by the native loader. It does not
justify a new precision policy or a quantization intervention. No alternative
checkpoint/teacher quality data, full-weight logits, task-quality scores, or
speed/memory A/B exists, so changing role widths remains deferred. It would be
misleading to claim the role-based precision optimization has a measured
serving benefit from config parsing alone.

### Follow-through cleanup and local gates — 2026-12-13

Removed an obsolete `dead_code` allowance from `qwen4_exp::qsa`: its rationale
claimed selector math was waiting for decoder/loader wiring, but the current
loader and decoder do invoke `QsaAttention`. Strict library Clippy and the
model test-target compile both pass without that allowance. `cargo fmt --check`
and `git diff --check` also pass. The multi-agent load-driver and paired
comparator no-network self-tests both pass again, and Python bytecode compilation
passes for both harnesses and the Qwen4/DFlash2 reference comparators.

### Independent QSA mask cross-check strengthened — 2026-12-13

Updated the QSA mask component test to compare the production vectorized MLX
mask against the independent scalar selector oracle for distinct boundary
scores, including selected blocks and the uncompressed causal tail. Corrected
the oracle's module comment: the production selector is now wired; the oracle
exists to cross-check it. The six pure-Rust oracle tests pass, and formatting,
test-target compilation, strict library Clippy, and diff checks pass. The new
MLX-vs-oracle assertion compiled but was not executed in this turn because that
component test initializes MLX and no GPU window is reserved; it must be run
under the supported Metal claim before counting as parity evidence.

### QSA restored-state geometry hardening — 2026-12-13

A cache-contract audit found that `QsaIndexerCache::from_state` checked token
axis lengths but could accept a restored position tensor with a batch dimension
that disagreed with raw index keys; derived block-key tensors were checked only
for presence/ratio, not for batch/head/block geometry. Restore now validates
positive key geometry, 2-D/3-D position batch alignment, positive ratio, and
block-summary batch/head dimensions plus the maximum complete-block count.
`set_block_keys` enforces the same relationship to already committed indexer
state, including rejecting summaries before keys are committed.

Added regressions for malformed restored position batches and block-summary
batch geometry. `cargo check -p rmlx-models --tests`, strict library Clippy,
formatting, and diff checks pass. These MLX-backed regressions compiled but were
not executed in this turn; they remain to be run under the supported Metal
claim. No prefix/SSD serializer exists yet, so this hardening protects the
in-memory state boundary without claiming an end-to-end tier round trip.

### CPU-verifiable QSA restore-shape contract — 2026-12-13

Factored restored-state dimension checks into a shape-only validator used by
`QsaIndexerCache::from_state`. This allows malformed offsets, 2-D/3-D position
batch alignment, and derived block-summary geometry to be tested without
constructing MLX arrays or taking the Metal claim. The contract now requires a
restored block summary to cover exactly the complete blocks for its ratio, not
an arbitrary partial prefix; `set_block_keys` applies the same rule.
Three pure-Rust tests passed, covering empty/text/MRoPE valid states, malformed
position ranks/batches, incomplete block summaries, and zero ratios. The
MLX-backed malformed-state integration tests remain compile-only pending a
reserved Metal run. Formatting, model test-target compilation, strict library
Clippy, and `git diff --check` pass.

### CPU-only revalidation — 2026-12-13

Re-ran the three pure QSA restored-shape tests (**3/3**) and scalar QSA oracle
tests (**6/6**), plus the real Qwen4 config/precision-role fixture (**1/1**)
and full text tensor-inventory/header contract (**1/1**, about 10 seconds).
These checks require no Metal claim and do not load tensor payloads. They
reconfirm the CPU-verifiable gates after the QSA state-validation refactor; the
new MLX cache integration regressions and full-weight parity remain outside this
run. `git diff --check` passes.

### PLE shard lookup complexity — 2026-12-13

The PLE row hot path previously linearly searched the 128-entry shard vector on
every cache miss. Since `open` validates contiguous, increasing shard ranges,
`read_row` now uses `partition_point` to locate the backing shard in O(log N)
rather than O(N). A CPU-only boundary test passes for first/last rows of each
synthetic shard and rejects the end-of-table row. Test-target compilation,
strict library Clippy, formatting, and diff checks pass. This is a complexity
improvement with no measured end-to-end benefit claim; rerun the PLE component
benchmark and serving A/B in a reserved window before quantifying impact.

### Upstream Basalt re-check — 2026-12-13

Re-read Basalt's Qwen4 model guide, precision report, and 0.7.3 changelog as
currently published. The 0.7.3 notes are dated 2026-12-10. Relevant delta from
the earlier architecture-only review:

- Basalt now describes continuous batching up to 64 active slots and reports
  Qwen4 structured-output aggregate decode at 1/4/8/32 requests, with its own
  RTX 5090 data. Its 0.7.3 changelog calls out batched DFlash2 graph capture
  and canonical slot ordering. I found no upstream evidence that the drafter
  always runs at exactly 32 requests; 32 is one of the published benchmark
  concurrency points, not a stated policy. This sharpens the local gate:
  rMLX's current serial generation path
  cannot inherit those batching gains; implement a batched drafter only together
  with real multi-slot verifier/cache semantics and benchmark it against the
  serialized baseline, not by copying CUDA graph/kernel details.
- Basalt documents PLE `direct` reads as SSD-backed and `ram` as pinning the
  10.73-GiB table; its guide reports 11.5–13.6 GiB host use even in `direct`
  mode. These are CUDA/host-memory figures, not Apple unified-memory forecasts.
  rMLX's mmap selective-row path remains the transferable design; only a local
  cold/warm, pressure, and serving A/B can establish its value.
- The precision report's detailed quality tables use its own BF16 teacher,
  evaluation set, and CUDA pack formats (NVFP4/IQ4_NL/int8-row/FP8). The useful
  lesson is to pair role changes with task-stratified quality and confidence
  intervals; none of those numbers establishes quality for rMLX's affine-MLX
  checkpoint. Keep its existing role policy and do not transplant Basalt codecs.

The upstream claims are recorded as design evidence, not rMLX benchmarks. The
local code changes in this report remain measurement-gated; no new serving
feature was enabled by this source re-check.

### Sandboxed CPU/MLX test recheck — 2026-12-13

Rechecked the CPU-verifiable gates in the current worktree: restored QSA
shape-contract tests **3/3**, independent scalar QSA oracle tests **6/6**, and
PLE shard-boundary lookup **1/1** passed. `cargo check -p rmlx-models --tests`,
`cargo fmt --all -- --check`, and `git diff --check` also passed.

Attempted the production-vectorized-QSA-mask comparison, the two malformed
QSA-state integration tests, the affine-Q4 PLE read/dequant fixture, and the
DFlash2 selector tests outside a Metal claim. Those MLX-backed runs could not
execute in this restricted test context: cache/PLE/DFlash2 tests stopped at
`MLX gave no default Gpu stream`; the QSA mask test observed empty deferred
array shapes and failed before comparing against its scalar oracle. Treat these
as **environment/setup failures, not passes and not evidence of a model math
regression**. The QSA test's target comparison and malformed-cache integration
gates still need a run through the repository's supported Metal-claim harness.
No model weights were loaded, no production process was stopped/restarted, and
no serving performance or memory result was collected. The earlier separately
claimed Metal results documented above remain the only GPU-backed evidence.


### Claimed Metal regression rerun and PLE cache decision — 2026-12-13

The earlier restricted-shell test failures were caused by MLX stream setup in
the sandbox. Re-running through `target/debug/rmlx claim run` with host access
produced a different result and exposed one stale test assertion: the malformed
QSA restore path correctly returned the new `restored positions` error, while
the test still expected the former `restored indexer tensors` wording. Updated
that assertion to match the contract actually enforced.

After the correction, the complete non-ignored Qwen4 namespace passed **42/42**
(19 ignored, including the explicitly full-checkpoint test), and the DFlash2
namespace passed **41/41** (2 ignored). The additional 13 ignored tiny/synthetic
Qwen4 Metal integration tests passed **13/13** under the same claim, including
QSA cache restore/truncate/interleaving, cache-vs-uncached logits, speculative
commit/rollback and DFlash2-vs-greedy. No full 35B weights were loaded. The
focused QSA restore/mask, DFlash2 selector and affine-Q4 PLE row tests also
passed; their results are included in those namespace/integration counts, not
added as independent unique-test totals.

Re-measured the real-table 512-row warm random-lookup component test three
times, alternating cached/uncached lookup order, 11 paired samples per run.
Cached p50s were 540.333, 536.875 and 547.833 µs (median 540.333 µs); uncached
p50s were 481.333, 487.583 and 497.750 µs (median 487.583 µs): the cache was
about **10.8% slower** at median p50. p95 showed the same direction. It cut
packed payload reads from 442,368 to 36,864 bytes (12×), but did not improve
latency with the host page cache warm. Therefore Qwen4 loader serving now uses
selective-row mmap/dequant with the packed-row LRU disabled by default; the LRU
remains available for future explicit workload tests. This is a measured
component-level choice only—not an end-to-end serving or memory win claim.

The independent scalar oracle, PLE shard-boundary test, format check and diff
check still pass. Full-checkpoint parity and multi-agent/multi-turn serving
quality/latency/throughput/memory remain unmeasured and require the separately
reserved full-model window.

### Post-cache-default verification — 2026-12-13

After changing only the serving loader's packed-row cache capacity to zero, the
Qwen4 non-ignored namespace again passed **42/42** and the same 13 tiny/synthetic
Metal integration regressions passed **13/13** under `rmlx claim run`. This
includes actual tiny cached Qwen4 generation, cached-vs-uncached logits, QSA
interleaving and speculative rollback with the updated PLE loader default.
`cargo clippy -p rmlx-models --lib -- -D warnings`, the model test-target
compile, formatting, and diff checks pass. Finally, the local real-checkpoint
text tensor inventory/header contract passed **1/1** in about 10 seconds and
the text-only fixture-index contract passed **1/1**; both inspected metadata,
not the 35B tensor payload. Full-model and serving-scale gates remain unchanged.

### Fresh current-tree Qwen4 reference comparison — 2026-12-13

Regenerated the tiny QSA+PLE synthetic checkpoint export from the current Rust
source under `rmlx claim run` and immediately compared it with the installed
`mlx_vlm` Qwen4 reference. The four-token final logits had max absolute
difference **0.00115966796875**, identical greedy argmax, and the concatenated
layer taps had max absolute difference **0.0018868446350097656**; both are
within the explicit 0.002 tolerance. The tiny cached-vs-uncached Rust test also
passed. This confirms the reference artifacts are fresh after the PLE cache
capacity change, but remains approximate synthetic parity—not exact parity or
full-checkpoint evidence.

### DFlash2 fresh real-sidecar rerun attempt — 2026-12-13

Retried the real cached Qwen4 DFlash2 drafter/reference comparison after fixing
an environment-variable wiring mistake: the shell now resolves and passes the
actual cached `config.json` path into the child process. The focused Rust test
was launched through `target/debug/rmlx claim run`, but failed before loading
the drafter or reading its checkpoint tensors: `init_mlx_test_stream()` returned
`MLX gave no default Gpu stream` at `crates/rmlx-models/src/lib.rs:78`. Thus this
is an execution-environment/Metal-stream setup failure, not a DFlash2 numerical
parity result and not evidence of a model-code failure. The Python reference
comparison did not run because the Rust exporter produced no output. The
previous successful real-sidecar/reference result remains documented earlier;
this attempted refresh adds no new parity evidence. No verifier weights or
production process were touched.

The repository's canonical narrowed GPU runner (`make gpu-test
CRATE=rmlx-models FILTER=local_qwen4_dflash2_drafter_weights_satisfy_native_loader_contract
VALIDATE=0`) reproduced the same host limitation. It compiled the updated tree,
then the test failed in stream setup before loading weights. A diagnostic
CPU-only bypass of that setup reached the input cast but MLX returned
`astype: expected a non-empty mlx_array`; that probe was discarded and its
source change reverted, so the checked-in test remains unchanged. The run's
underlying Metal error identifies this execution as a headless/sandboxed host
with no available Metal device. No weights were loaded and no parity result was
produced. A real-device run remains required for this refresh.

### Current-tree weights-free checkpoint audit — 2026-12-13

Re-ran the local Unsloth Qwen4 fixture gates against the present source tree:
config parsing (including checkpoint role-bit overrides) **1/1**, text-only
index contract **1/1**, and `qwen4_exp::tensor_inventory::tests::real_checkpoint_satisfies_the_qwen4_text_tensor_contract`
**1/1**. The last test opens mmap-backed safetensors headers to check tensor
inventory, shape, and dtype contracts and negative cases; it does not evaluate
or materialize model weight payloads. Four config-logic tests also pass
**4/4** (two fixture-only tests remain ignored in the ordinary run).

The retained DFlash2 export artifacts in `/private/tmp` are from an earlier
successful run, but a fresh attempt to re-run their Python reference comparator
also fails at `import mlx.core`: MLX reports no available Metal device even with
`--device cpu`. Therefore those artifacts are not counted as a fresh current
parity run; they remain historical evidence documented above. Fresh native
35B inference/reference parity still needs a Metal-capable execution host.

### Full-checkpoint parity gate — 2026-12-13 (FAIL; serving benchmark still blocked)

The first real-weight parity export and `mlx_vlm` comparison ran on Metal with
`unsloth-qwen4-mlx-4bit`, using token IDs `[3,4,5,6]`. Embedding lookup matched
exactly (max abs diff 0), but logits failed the 0.002 tolerance (max abs diff
5.7658; RMSE 1.0411). The greedy top-1 happened to match; that is not parity.
The first HC-mixed tap already failed at layer 0 (max abs 1.6719, RMSE 0.1483),
and error generally grew with depth. This establishes that the current full
checkpoint forward is not correct enough for generation or performance A/B.

A follow-up one-token run (`[3]`) also failed: the layer-0 tap max abs diff was
0.5234 (RMSE 0.0862), despite exact embeddings. Because this reference path
uses a singleton token, sequence-batched quantized-projection reduction alone
cannot explain the discrepancy. The current tap export is now explicitly cast
to float32; prior half-sized tap artifacts were a dtype/serialization issue,
not parity evidence. Next debugging step is to add temporary, narrowly scoped
intermediate probes around layer-0 attention HC, GDN branch, residual injection,
MLP HC, and MoE output, then compare those against the reference on the same
single-token input. Do not relax tolerance to mask this error.

The full checkpoint test passes as an exporter (Metal, one token; 9.99 seconds),
but numerical parity fails as stated. Therefore no real-weight generation
smoke, QSA cache proof, concurrent multi-agent/multi-turn serving benchmark, or
Basalt optimization A/B has been run. DFlash2, PLE-I/O, and precision changes
remain performance-unproven and must not be promoted based on synthetic results.
A sandbox-only rerun could not obtain an MLX default GPU stream; the successful
numerical run used the approved Metal execution path. The test-only exporter was
updated to serialize hidden taps as float32 so the comparator shape/dtype is
well-defined.

### Follow-up after gated-RMSNorm correction and layer-0 probe instrumentation — 2026-12-13

Corrected Qwen4 GDN gated-RMSNorm scaling: unlike the zero-centered HC norms,
`linear_attn.norm.weight` is used directly (no `+1`). A focused layer-0
recurrence probe after this fix matches the reference closely (max abs about
0.000122, RMSE about 4.4e-6); the layer-0 output tap improved substantially,
but still does not pass parity. The Qwen4 Rust namespace suite passed **43/43**
non-ignored tests on the Metal host (19 intentionally ignored).

A fresh full-checkpoint four-token run on Metal, using `[3,4,5,6]` and the
current working tree, was exported and compared against `mlx_vlm`. Embeddings
still match exactly, but logits remain **FAIL** at max abs **1.7464004** and
RMSE **0.3032103** (greedy top-1 matches at token 363). This is an improvement
over the pre-fix 5.7658 max difference, but remains far above the unchanged
0.002 tolerance. Therefore do not claim parity and do not start serving
performance/A-B measurements.

Temporary ordered layer-0 probes now export the reference-comparable stages
through HC mixed input, GDN projections/convolution/q-k-v/gates/recurrent
output/norm/output projection, residual injection, MLP input/output, and final
residual. The prior saved Python probe script was for layer 1 and its mapping
 diverged after the GDN recurrence (reference and Rust captured different
stages); those later-stage comparisons are explicitly invalid. Regenerate the
Python probes for layer 0 with one-to-one stage names/shapes before using the
Rust probe files to localize the remaining error. The row-invariant projection
helper was also tested on the four-token path but did not materially alter the
parity metrics; keep it only if its call-site/behavior is justified separately.

Fresh outputs are in `/private/tmp/qwen4_rmlx_logits_20261213.bin`,
`/private/tmp/qwen4_reference_logits_20261213.bin`, and
`/private/tmp/qwen4_rmlx_layer0_probes_20261213/`. No production process was
stopped or modified, and no commit/push was performed. Next gate remains a
correctly stage-aligned reference-vs-rMLX intermediate comparison; only after
full-checkpoint logits/hidden taps and cache/generation correctness pass may
multi-agent, multi-turn serving or Basalt optimization A/B be measured.

### Stage-aligned checkpoint probes: PLE/HC normalization and MoE — 2026-12-13

The layer-0 and layer-1 reference probes have now been rebuilt to match the
Rust capture ordering, including the router, expert selection, shared branch,
and final HC mixer. This replaces the earlier invalid later-stage comparison.

A concrete PLE correction is verified: the reference performs zero-centered
RMS normalization and `(1 + gamma)` scaling in F32, then rounds once to the
activation dtype. rMLX had used fused RMSNorm, which rounded the normalized
BF16 activation before applying gamma. After replacing it with explicit F32
stages, layer-1 PLE key normalization (probe 2) is bit-identical to the
reference. Layer-1 query still differs because its input is already different:
the captured hyper tensor entering layer 1 differs by max **0.009765625**
(RMSE **0.00038645**). That input is the residual output of layer 0.

The same explicit F32 computation was applied to Qwen4 HC RMSNorm, following
the reference formula. With this patch, layer-0 attention HC probes through
normalization, low-rank projections, gates, and attention-HC mixed output match
exactly. Layer-0 GDN recurrence output differs by max **0.0001221**; subsequent
branch/residual errors remain nonzero. The stage-aligned layer-0 MoE probe
shows identical top-k expert IDs for all four tokens; router probabilities
(max diff **0.0004883**), routed output (**0.0039063**), shared output
(**0.0234375**), and combined branch (**0.0078125**) still differ. The raw
layer-0 residual entering layer 1 differs by max **0.009765625**.

Layer-1 MoE probe on the same four tokens found a real top-k set mismatch in
all four rows (not merely different `argpartition` ordering); it follows small
upstream input/router-logit differences. This needs to be rechecked after the
layer-0 and router/projection errors are narrowed. The Qwen4 shared-expert
row-invariant projection follows the reference call site but did not itself
improve the earlier full-parity result.

A fresh full-checkpoint run on Metal after the PLE/HC F32 changes still fails
the unchanged **0.002** gate: logits max abs **1.8511934** (greedy top-1 still
matches), and hidden taps max abs **3.837309**. Per tap, layer 0 is **0.25**,
layer 1 **1.951584**, layer 3 **1.200325**, layer 10 **1.652215**, layer 20
**1.854895**, and layer 39 **3.837309**. The F32 normalization changes are
kept as formula-correctness work, not claimed as a parity solution. Serving,
cache/generation, concurrent-agent, and Basalt performance benchmarks remain
blocked by the correctness gate. No tolerance was relaxed, and no production
server/checkpoint was modified.

Current artifacts are under `/private/tmp/qwen4_rmlx_layer0_hcf32_20261213/`,
`/private/tmp/qwen4_ref_layer0_probes_aligned_20261213/`,
`/private/tmp/qwen4_rmlx_layer1_hcf32_20261213/`, and the corresponding
`qwen4_ref_layer1_moeprobes_20261213/`. The checkpoint comparator outputs are
`qwen4_full_rmlx_logits_after_hcf32_20261213.bin` and
`qwen4_full_rmlx_taps_after_hcf32_20261213.bin`. The next critical work is to
trace the remaining layer-0 GDN-to-MLP residual error and determine why the
F32 HC formula increases the measured final-HC max error on a slightly
mismatched residual, then rerun full logits/taps. Do not start serving A/B
until full parity and cache/generation correctness pass.

### Follow-up after native `mlx_rsqrt` and layer-1 dtype capture — 2026-12-13

Replacing `1 / sqrt(x)` with the native MLX `rsqrt` wrapper in the Qwen4
normalization/GDN paths fixed the stage-aligned layer-0 GDN probes through the
attention residual to bit-identical values. Layer-0 MoE router logits and
expert IDs also match exactly on the four-token fixture. This is a proven
numerical correction, but not end-to-end parity: later layer-0 residual/HC
stages and the full model still diverge.

The real-checkpoint four-token full-logit run was repeated on Metal. It remains
**FAIL** at max absolute logit difference **1.7346232**, RMSE **0.29611683**;
greedy top-1 coincides at token 363. The unchanged parity threshold is 0.002.
No serving, cache/generation, concurrency, or Basalt A/B benchmark is permitted
until this gate passes.

Layer-1 probes now capture and print the original Rust tensor dtype before
float32 serialization. Direct MLX reference inspection confirms the MLP-HC
output consumed by the router (`x`) and router logits are both **BF16**. The
corresponding Rust probes (indices 32–34: MLP-HC mixed input, flattened router
input, router logits) are **F32**. On the aligned reference fixture, the MLP-HC
mixed input differs by max **0.0157505** / RMSE **0.001848**; router logits
(index 34) differ by max **0.0281639** / RMSE **0.010038**, and softmax differs
by max **0.0001251** / RMSE **3.80e-5**. Router top-k indices differ in all
four rows. This establishes a dtype/rounding mismatch at the MoE-HC boundary
as a concrete issue to investigate, but it does **not** yet prove that a cast
alone is the correct fix: the mixed input already differs numerically before
routing, and the route may be sensitive to near-tied logits. Do not add a
speculative cast without matching the MLX operation semantics and then rerun
the complete parity gate.

Current layer-1 Rust dtype/probe artifacts are in
`/private/tmp/qwen4_rmlx_layer1_dtype_20261213/`; the aligned Python reference
probes are in `/private/tmp/qwen4_ref_layer1_moeprobes_20261213/`. The exporter
now logs the dtype before converting each artifact to F32. `cargo check -p
rmlx-models --tests` passes; only pre-existing unnecessary-qualification
warnings remain. No commit/push was performed; the full-checkpoint parity goal
remains active.


### Full-checkpoint parity gate PASSED (bit-exact) — 2026-12-27

**Result.** Real Qwen4 35B-A3B 4-bit checkpoint, rMLX vs `mlx_vlm` reference,
same device, `atol=0.002` (unchanged): final-token logits **max_abs_diff = 0.0
(bit-exact)** and hidden taps (layers 3/7/11/19/39) **0.0** at every prompt
length measured: N = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17, 31, 32, 33, 63, 64,
65, 100, 127, 500, 1000, 2047, 2048, 2049, 2100, 2600, 3000, 4097, 6000.
Greedy top-1 equal in all. This covers the dense-QSA path (<= 2048 tokens), the
sparse indexed QSA kernel (> 2048), the 2..=8 token short-block path and the
sorted-MoE path (n*top_k >= 64).

**Reference version.** The reference was run against MLX **0.32.3** (the version
rMLX links, via a site-packages overlay). The checkpoint venv ships MLX 0.32.5,
where `gather_qmm` differs from 0.32.3 by 0.0078 (one bf16 ulp) on some
elements, so a 0.32.5 reference cannot be matched bit-for-bit without changing
the rMLX MLX pin. Decision recorded: compare against the pinned 0.32.3; do not
loosen `atol`.

**Root causes found and fixed (all kept bit-exact against the reference):**

1. `rsqrt` (native `mlx_rsqrt`, not `1/sqrt`) in Qwen4 norms/GDN.
2. PLE and HC RMSNorm computed fully in F32 with `(1 + gamma)` in F32, single
   cast at the end; PLE score/gate in BF16; router `softmax(precise=True)`.
3. q/k RMSNorm gamma kept as F32 `1 + w` (was rounded to bf16) and normalized
   with the F32 formula (`f32_rms_norm`).
4. RoPE: the reference rotates with its own MRoPE Metal kernel (F32 `pos *
   inv_freq`, `inv_freq = 1 / base**(arange/dim)`), not `fast::rope`; ported as
   `qwen4_exp/rope_kernel.rs`. `inv_freq` must be computed on host with MLX
   `power`; computing `pow` inside the kernel stayed one ulp off.
5. QSA indexer: query and compressed-block-key RoPE use the same kernel (block
   keys at positions `block * compress_ratio`, via a position stride), and the
   indexer q/k layernorm uses F32 gamma. Using `fast::rope` + bf16 gamma flipped
   top-k block choices near the cut-off for N > 2048 (first seen at N=2100:
   layer-3 error 0.42, wrong top-1).
6. Sparse QSA prefill uses the reference indexed kernel (`qsa_kernel.rs`) with
   block ids sorted per query.
7. `shared_expert_gate` row-invariant projection needs a rank-3 `[1, n, H]`
   input; with a flat `[n, H]` it silently fell back to batched qmm and drifted
   from n >= 32.
8. 2..=8 token blocks: the reference routes expert gate/up through a
   decode-exact short-block affine-4bit kernel (`fast_ops.exact_affine_switch_gate_up`)
   instead of `gather_qmm`; ported as `qwen3_5_moe/short_block_kernel.rs` (MSL
   generated verbatim from the reference for group_size 64). The reference also
   keys the unsorted-vs-sorted choice on `batch * top_k < 64`, so these blocks
   stay on the per-token path even when `n * top_k >= 64` (N=8 hit this).
   The fused down-projection kernel was not needed: its result matched.

**Cache / generation on the real checkpoint** (new ignored test
`real_checkpoint_cached_generation_matches_uncached_and_isolates_slots`):
- Single-chunk cached prefill (2600 tokens, crosses the 2048 QSA budget) equals
  uncached forward exactly.
- Chunked prefill (6 x 512 and 2048+549+3) differs from the uncached forward by
  0.74 / 0.66, **identically in the reference** (`lm.make_cache()` with the same
  chunk plan): rMLX vs reference with the same plan is **0.0** for all three
  plans. Chunk geometry changes bf16 reduction order; this is inherent to the
  model/reference, not an rMLX defect. Greedy top-1 is unchanged.
- Two agents interleaved (A: 2600-token prompt, B: 150-token prompt, 6 decode
  steps each, chunks and decode steps alternated) produce exactly the same
  tokens as each agent run alone with the same chunk plan.

**Not ported / still open:**
- Fused affine MoE-down + shared-add kernel (`exact_affine_moe_down`): output
  already bit-exact without it, so not needed for parity.
- Multimodal MRoPE position selection (text-only is the supported contract).
- Serving, multi-agent/multi-turn throughput and Basalt idea A/B were gated on
  this result; they are measured in the next entries.

No production checkpoint or server was touched. No tolerance was relaxed.
Test status: `qwen4_exp::` 44 passed / 19 ignored; the 13 ignored tiny
cache/rollback/isolation tests and the new real-checkpoint cache test pass;
`qwen3_5_moe::` 54 passed.


### Serving benchmark vs omlx — 2026-12-29 (rMLX LOSES; keep omlx)

Setup. Same checkpoint for both servers (`unsloth-qwen4-mlx-4bit`), isolated
ports (rMLX 8097, omlx 8098; production omlx 8091 untouched), workload
`workload_4x3.json` (4 agents x 3 multi-turn requests: Rust review, Python LRU,
Vietnamese mutex, SQL), `max_tokens=160`, greedy, `enable_thinking=false`,
driver `scripts/qwen4_agent_load.py`. omlx was run with `--max-concurrent-requests 8
--memory-guard off`, default paged-SSD prefix cache, and its default Qwen4
settings (Lightning MTP on, resident PLE). omlx numbers are the **warm** run;
the first omlx run included ~45 s of lazy model load and is excluded.

| Metric | rMLX (compiled HC decode) | omlx same checkpoint | omlx / rMLX |
|---|---|---|---|
| Single agent, 3 turns, aggregate tok/s | ≈ 40 | 209.9 | ≈ 5x |
| 4 agents x 3 turns, aggregate tok/s | 39.8 | 369.2 | 9.3x |
| 4 agents, wall time for 12 requests | 47.4 s | 5.1 s | 9.3x |
| 4 agents, TTFT p50 / p95 | 7.7 s / 12.3 s | 0.4 s / 0.4 s | ≈ 19x |
| 4 agents, latency p50 / p95 | 11.4 s / 16.1 s | 1.65 s / 1.72 s | ≈ 7x |
| Memory (phys_footprint) | ≈ 25.5 GB sampled peak | 36 GB (peak 37 GB) | rMLX 30% lower |

Reasons for the gap (measured, not guessed):
- rMLX serializes generation (no continuous batching for Qwen4); the other
  agents just queue. omlx batches the four agents and uses a prefix cache, so
  turns 2-3 re-prefill only the suffix (`cached=147 suffix=189` in its log).
- omlx uses Lightning MTP (accept ≈ 80-90%, ≈ 2.5-3.5 tokens/cycle). rMLX decodes
  one token per forward.
- rMLX per-step forward is ≈ 24 ms with `eval ≈ 0` in the new `decode_profile`
  log, and a `sample` of the process showed ≈ 80% of the MLX thread in graph
  encode: the decode graph is CPU-encode-bound by many small unfused kernels.
- Memory is the one axis where rMLX is better (out-of-core PLE rows); omlx keeps
  PLE resident ("PLE mode: resident") plus caches.
- The earlier 13.7 GB RSS figure for production omlx is a different checkpoint
  (`~/llm-workload/qwen4-mlx-4bit`) and RSS excludes mapped pages; it must not be
  compared with the footprint above.

Quality. Greedy outputs are **not** token-identical between the servers (they
diverge within the first ~50 characters in 11 of 12 requests; omlx 4-agent output
also differs from its own 1-agent output). This is expected from different
batching/MTP verify numerics and is not a parity signal: rMLX's own parity was
proven bit-exact against the reference separately, and rMLX is deterministic
across A/B arms (12/12 identical). A spot check of agent 0 turn 1 shows both
find the same bug (missing tail of `b`) with differently worded answers. No
rubric-based quality scoring was run; do not claim a quality winner.

Decode fusion experiment (kept). `hyper_connection.rs`/`decoder.rs` now run the
HC mixer for seq == 1 on GPU through `rmlx_mlx::compile`, mirroring the
reference's compiled pointwise. It is bit-exact against the unfused path (new
ignored Metal test `compiled_decode_hyper_connection_is_bit_exact_on_metal`;
real-checkpoint cached-generation test unchanged: single-chunk diff 0, chunked
0.74/0.66 same as reference, interleaved agents identical). Gain is small and
noisy: 4x3 aggregate 33.9 -> 40.0 tok/s and 38.3 -> 39.8 tok/s in the reversed
order run (+4% to +18%), outputs identical 12/12. The temporary
`RMLX_QWEN4_NO_COMPILE` A/B switch was removed (no new env vars without
approval), so the compiled path is always on for GPU decode.

Basalt idea A/B status:
- PLE row cache: disabled (`capacity=0`), earlier microbenchmark showed the cache
  slower; no workload-level win measured. Keep disabled.
- DFlash2: **measured, see the next section** (sidecar downloaded 2026-12-29).
- MTP / batching: omlx's gain comes mainly from these two; they are not
  implemented for Qwen4 in rMLX (`--experimental-batch-size` is Qwen3.5-MoE only).
- Mixed precision by role: no change, no evidence.

Pin note: the reference venv runs MLX 0.32.5 while rMLX links MLX 0.32.3.
Bit-exact parity holds across the two for this checkpoint.

Decision. rMLX does not meet the user's bar (beat omlx on time, quality and
memory in the multi-agent multi-turn case): it is ≈ 9x slower at 4 agents and
only wins on memory. Per the earlier rule, Qwen4 serving stays on omlx
(LaunchAgent `com.llmserving.omlx` + admin UI). Remaining rMLX work, if resumed:
continuous batching for Qwen4, MTP, then more decode fusion (GDN, MoE glue).

Final local gates (2026-12-29): `qwen4_exp::` 44 passed / 21 ignored;
`qwen3_5_moe::` 54 passed; real-checkpoint cached-generation test passed;
compiled-HC Metal test passed; `qwen4_agent_load` and `qwen4_agent_compare`
self-tests pass; `cargo fmt` clean; `cargo check --tests` has no warnings.
Strict `clippy --tests` is still not green (pre-existing lint debt, 264 errors
before and after this change); do not report it as passing.


### DFlash2 A/B on the real checkpoint — 2026-12-29 (helps, but omlx still far ahead)

Sidecar `RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GB, 5 layers, block 8) loaded with
`rmlx serve --draft-model <dir> --draft-kind dflash2` (existing flags; block 5 by
default). Same workload/settings as the table above, rMLX port 8097.

| Arm | 1 agent tok/s | 4 agents tok/s | 4-agent TTFT p50 | 4-agent latency p50 | footprint |
|---|---|---|---|---|---|
| rMLX plain (compiled HC) | ~40 | 39.8 | 7.7 s | 11.4 s | 25.5 GB |
| rMLX + DFlash2 | 79.6 | 56.1 | 4.8 s | 8.0 s | 34.7 GB |
| omlx (MTP + batching, same CK) | 209.9 | 369.2 | 0.4 s | 1.65 s | 36 GB |

- DFlash2 gives +99% single-stream and +41% at 4 agents (still serialized, so the
  4-agent gain is the per-request speedup only). It costs ≈ +9 GB footprint
  (the drafter itself is only 0.79 GB; the rest is speculative verify/draft
  buffers and the hidden taps), so rMLX loses its memory advantage (34.7 GB vs
  omlx 36 GB, essentially equal).
- Acceptance is modest: mean per-request accept rate 0.42 (0.20 to 0.64),
  accepted_per_step ≈ 0.8 to 2.3 with block 5, versus omlx MTP at 80-90%.
- Greedy text differs from the plain arm in 12/12 requests (diverges within the
  first 0-200 characters; two requests ended at different lengths). Verify scores
  a 5-token block, so bf16 reduction order differs from single-token decode, the
  same effect as the chunked-prefill drift documented in the parity section. The
  DFlash2 round itself was exact on tiny models (earlier entries); no
  rubric-based quality comparison was run, so no quality winner is claimed.
- Not tried: block-size tuning, `--experimental-batch-size` (Qwen3.5-MoE only).

Final verdict is unchanged: rMLX Qwen4 is ≈ 6.6x slower than omlx at 4 agents even
with DFlash2 (56 vs 369 tok/s) and no longer lower in memory. Keep production on
omlx. DFlash2 is worth keeping as the only measurable Basalt win for rMLX
(+41% to +99%); PLE cache stays off; MTP and batching for Qwen4 are the missing
pieces and would be a separate project.
