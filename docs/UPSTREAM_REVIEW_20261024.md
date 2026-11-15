# Upstream review — 2026-10-24

## Outcome / scope

Reviewed the consolidated landscape report's 22 GitHub URLs: 14 repositories
and 3 linked issues. Public GitHub API snapshot at 10:59 UTC; default-branch
commits since October 18 (at most 12 per repository), latest releases, plus
selected deeper commit/patch inspection. This is a bounded review, not a claim
that every commit/linked document was audited. `pushed_at` alone is not evidence
of a new default-branch runtime. No dependency upgrade, runtime knob, cache
migration, production switch, or blanket merge was made.

## Measurements that changed the memory conclusion

The old binary, same checkpoint, MLX 0.32.3 / mlx-c 0.7.0, one serial client,
2 prompt-cache slots / 1 GiB, no KV quantization, 128 generated tokens:

- After a 7,810-token prompt: active allocator **17.746 GiB**, reusable-free
  allocator cache **7.487 GiB**, process physical footprint about **25.62 GiB**.
- Clearing only free allocator buffers while idle dropped physical footprint
  **25.416 → 17.888 GiB**. Active bytes stayed exactly **19,054,776,000**.
  Next repeated request had identical synthetic output hash and token counts.
- A separate fresh process, allocator limit **1 GiB before the first request**:
  long cold sampled physical-footprint peak **20.790 GiB**, settled **19.107 GiB**.
  The earlier Python fresh-process peak was **21.112 GiB**. Seven synthetic
  output hashes and input/output token counts matched; Python has an additional
  `prompt_tokens_details` usage field, so the full usage objects are not identical.
- This establishes allocator-retention policy as the main source of the old
  gap, not intrinsic Rust overhead or proof of a leak. It is not evidence that
  active allocations are identical across runtimes, or a release/performance
  certification. One trial, 100 ms sampling, live neighboring traffic, text-only.

The existing `release_chunk_buffers` compares cached bytes to **all active
bytes, including model weights**. A 7.5 GiB free pool therefore stays below the
~17.7 GiB live threshold and is not trimmed. A 1 GiB *prompt-cache* cap does not
bound this allocator pool. Python mlx-lm clears the allocator cache during
chunked prefill / serial decode; its policy differs from this runtime.

## Implemented selectively (local, not deployed)

1. Adapt [rMLX 8870da07](https://github.com/Pushkinist/rMLX/commit/8870da07ca7e):
   read cached bytes before active bytes after prefill trimming. A GPU completion
   between reads can otherwise count a freed buffer twice. A small shared
   `mlx_allocator_memory` reader captures this ordering. Counters are consecutive,
   not atomic; cache-first can undercount a transfer, never double-count it.
   This fixes telemetry, **not** the cache-retention threshold.
2. Expose process-global active/cached allocator counters in `/metrics/cache`
   as `allocator.{active_bytes,cached_bytes}` and in `/metrics` as unlabelled
   `rmlx_allocator_{active,cached}_bytes`. No per-model attribution, no clearing
   or limit changes in an HTTP metrics handler. Unknown stays null / omitted
   sample, not zero. These are not RSS/physical footprint or prompt-cache bytes.
3. Deterministic simulated-completion test: active-first mutation fails,
   cache-first passes; unknown/zero and JSON/Prometheus separation tests.

## Reference triage

| Reference | Verified update / status | Distillation / action |
|---|---|---|
| [Pushkinist/rMLX](https://github.com/Pushkinist/rMLX/releases/tag/v0.4.5) | v0.4.5 Oct 23; recurrent-state resume, per-request prefill event, stop/context fixes, reasoning_content input preservation, stream deadline/backpressure fixes | Read-order fix above ported. Prioritize separately auditing stream deadline/cancel, reasoning_content and reused-cache context ceiling; do not claim missing locally without diffing. Recurrent anchor adds memory. **SSD schema 9 wipes older index on first open**: no blanket upgrade. |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | v0.9.5 Oct 19; `c5112b227ec9` Flint Oct 23; `f512686b3722` activation overestimation | Use real forward shape (query tokens, sequences, packed/padded layout, workspace), separate persistent/transient headroom. Flint is a Candle implementation (including GGUF), not a native MLX loader to copy. Metal paged attention default is not a full checkpoint pass. |
| [vllm-metal](https://github.com/vllm-project/vllm-metal) | v0.32.0 Oct 21; `a236c56aa0d2` KV overrides before allocation; `f0812a6b679c` scaled benchmark headroom | Validate override >0 and <=capacity **before** allocating, use the same validated count everywhere. Scaled reserve is benchmark preflight, not a serving-runtime fix. Postrelease MLX 0.32.4 bump not adopted. |
| [mlx-rs](https://github.com/oxiglade/mlx-rs) | v0.32.0; active Oct 24; memory controls and FFI/compile handle cleanup | Own FFI already supports active/cache/peak/clear. Expose and distinguish counters rather than replace bindings/dependencies; new telemetry above is implemented. Deeper memory-control commit predates this audit window. |
| [mlxcel](https://github.com/lablup/mlxcel) | v0.7.0 Sep 9; Oct 23 vision work; `f69dd3010f` preflight dedup, `a223c0ff85` tile-alignment tests | Preflight accounting and tile-boundary tests useful; most recent work vision-specific. Do not copy CUDA stride fixes or change dtype policy without numeric/Metal tests. |
| [MTPLX](https://github.com/youssofal/MTPLX) | v2.12.2 / default branch Oct 3; no new commits in window | Existing memory-guard/prompt-estimate ideas remain useful. Oct 24 push is not a new default-branch fix; no new port claimed. |
| [candle-vllm](https://github.com/ericlbuehler/candle-vllm) | `b1055eca63de` Oct 18 Metal MoE GGUF kernel path | Precision/dispatch lessons only; not an MLX drop-in. |
| [Higgs](https://github.com/panbanda/higgs) | v1.8.0 Sep 2, default branch Sep 3 | No new default-branch runtime in window, despite recent repository push. |
| [OminiX-API](https://github.com/OminiX-ai/OminiX-API) | default branch Aug 17, v1.0.0 Mar 29 | No new update in window. |
| [OminiX-MLX](https://github.com/OminiX-ai/OminiX-MLX) | default branch Aug 23 | No new update in window. |
| [kiln](https://github.com/ericflo/kiln) | default branch Oct 4 docs, kiln-v0.5.2 Aug | No new update in window. |
| [Candle](https://github.com/huggingface/candle) | default branch Oct 14 action pin | No new update in window. |
| [mlex](https://github.com/vaibhavpandeyvpz/mlex) | default branch Jul 6 | No new update in window. |
| [local fork remote](https://github.com/thanhgiangleo/rMLX) | Oct 21 remote commits; local checkout ahead/dirty | Preserve local changes; no pull/reset or overwrite. |

Linked mistral.rs issues: [1939](https://github.com/EricLBuehler/mistral.rs/issues/1939)
closed Apr 26; [1998](https://github.com/EricLBuehler/mistral.rs/issues/1998)
closed Mar 21; [2032](https://github.com/EricLBuehler/mistral.rs/issues/2032)
still open (last update Mar 26). These are not all newly fixed this week.

## Remaining policy work / acceptance gates

The 1 GiB experiment is diagnostic, **not a new default**. Avoid conflating
prompt-cache budget with allocator-cache budget. Before a production policy:

- Choose an allocator budget from measured transient working sets/headroom,
  not model-weight size. Keep separate live KV/prompt, allocator-free, OS
  footprint and host-pressure metrics; account for lazy/in-flight buffers.
- Apply reclamation at a serialized compute boundary. Existing
  `trim_buffer_cache` takes the eval lock and temporarily changes global limits;
  do not run it from the metrics request thread or add an unapproved knob.
- Qualify cancellation/error cleanup, warm/cold latency, multi-request isolation,
  other architecture families and release-mode Metal/shader gates. Preserve
  claim ownership, cache state and backpressure; do not globally clear every
  token just to make an idle metric smaller.
- This patch is local observability/read-order work. CPU tests/build are not
  broad GPU/model certification. No service restart or runtime switch performed.
