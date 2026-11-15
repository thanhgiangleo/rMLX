# Upstream review — 2026-10-31

## Scope and outcome

Compared public default-branch HEAD for the 17 repositories listed in the consolidated landscape report against the 2026-10-29 snapshot. GitHub API requests returned 403 (rate limit), so HEAD was captured from public `/commits/HEAD/` pages. Metadata/descriptions for the focused PRs below were checked on GitHub; this is not a full diff, issue, release, or dependency audit. The complete HEAD list is in `../upstream-review-20261031/github-scan-20261031.json` (relative to the research directory; it is outside this source repo).

No source, dependency pin, model, serving configuration, or production process was changed. No upstream change reviewed here is sufficiently supported to patch/deploy to the production coder.

## Distilled items

| Reference | Finding | rMLX decision |
|---|---|---|
| [MLX #4568](https://github.com/ml-explore/mlx/pull/4568), merged | Custom kernels cache generated source/hash to avoid repeating that work. | Candidate benefit arrives via a future MLX pin bump; rMLX pins MLX 0.32.3. Its `MetalKernel` registrations are already held in `OnceLock` at reviewed call sites. No local profiling proves source/hash overhead is material. Do not copy MLX internals or bump the pin without approval; benchmark graph-build/TTFT and correctness on the candidate pin. |
| [mlx-rs #425](https://github.com/oxiglade/mlx-rs/pull/425) and [#426](https://github.com/oxiglade/mlx-rs/commit/2989815901b6ef0aac2efb00653d7a1362f97d41), HEAD `2989815901b6` (2026-10-31) | #425 preserves scoped streams for indexing/RNN. New #426 installs the MLX error handler before fallible native calls. | rMLX binds mlx-c directly, not mlx-rs. Static review found `mlx_thread.rs` explicitly installs thread defaults; reviewed tensor/custom-kernel paths use `with_stream`. Sampled public wrappers generally call `install_error_handler()` before native calls. No equivalent obvious omission found; this is not an exhaustive FFI audit or runtime test. No change. |
| [mlxcel #2785](https://github.com/lablup/mlxcel/pull/2785), merged | GELU selection follows checkpoint `hidden_act`, with the HF config-class default if absent. | Experimental/untracked PaddleOCR-VL vision currently calls erf GELU. No local config for the exact PaddleOCR/SenOCR checkpoint was found. Do not alter math until exact checkpoint config and numeric parity test establish a mismatch. |
| [vllm-metal #1200](https://github.com/vllm-project/vllm-metal/pull/1200), merged | Recursive Flint serving on paged path, including sliding-window and full-attention layer behavior and learned sinks. | Python/vLLM/MLX implementation is architectural reference only. Keep as Flint backlog; port only after mapping rMLX cache semantics and passing correctness, multi-turn, memory, tool-use and soak on rMLX. No model/runtime switch. |
| [MLX #4723](https://github.com/ml-explore/mlx/pull/4723), on MLX main | `sdpa_split` mid-row speculative decoding path. | Wait: rMLX MTP still has `tool_choice` required/named blocker in `rmlx-server/src/engine/speculative.rs`. No immediate production benefit; revisit only after contract fix and pin/benchmark review. |
| [MLX #4760](https://github.com/ml-explore/mlx/pull/4760), on MLX main | Float32 `g` and `beta` in `gated_delta_update`. | Separate test-only experiment and results are documented in the landscape report (2026-10-29). It did not justify production change for rMLX's own MSL/caller path. |

## Unchanged references

No default-branch HEAD movement versus 2026-10-29 for Pushkinist/rMLX, thanhgiangleo/rMLX, mlex, higgs, OminiX-API, OminiX-MLX, candle-vllm, kiln, MTPLX, laya, waybarrios/vllm-mlx, and mistral.rs. mlx-rs did move: new #426 is HEAD on 2026-10-31. In particular waybarrios #857/#843 and mistral.rs LFM3 were already present in the prior scan, not new findings in this pass. The snapshot JSON records all 17 full HEAD SHAs.

## Local checks and limits

- Read `rmlx-mlx/src/mlx_thread.rs` (`stream`, `set_thread_defaults`) and sampled the op wrappers/custom-kernel dispatch paths for scoped-stream use. Sampled high-level wrappers for `install_error_handler()` ordering after mlx-rs #426.
- Read `rmlx-mlx/src/metal_kernel.rs`: it passes source/header at registration; current reviewed model kernel handles are process-static `OnceLock` registrations.
- Inspected experimental `rmlx-models/src/paddleocr_vl/vision.rs`; it uses `rmlx_mlx::gelu`. Exact checkpoint `config.json` was not available locally, so activation parity remains unverified.
- No code changes and no tests were needed/run for this documentation-only review. No production services were touched.
- Scope is latest default-branch HEAD plus selected PR metadata, not complete commit/PR diffs for all repos. GitHub API rate limiting prevented an API-formatted snapshot; public HTML HEAD pages and focused PR pages were used instead.
