# Upstream review — 2026-11-07

## Scope and verdict
Compared `commits/HEAD.atom` default-branch snapshots for the 17 GitHub references in the landscape report against 2026-11-02. Nine repositories have a new HEAD. Inspected focused public patches for vllm-metal #1252, mistral.rs #2538, mlxcel #2876, and vllm-mlx #728. This is a targeted review, not a full commit/issue/release audit.

**No production code, dependency pin, model, server configuration, or service was changed. No new runtime behavior was judged sufficiently applicable to port in this pass.** The closest item, per-request context limits in mistral.rs #2538, already has corresponding request-level context override/resolution paths in this rMLX checkout (`openai/request.rs`, `openai/chat.rs`, `engine/batched.rs`, and generator implementations). Treat this as confirmation to maintain current tests, not a port candidate. The MLX pin remains 0.32.3 / mlx-c 0.7.0; #2876 is not authorization to bump it.

## New HEADs and decision

| Repository | New HEAD / latest feed title | Assessment for rMLX |
|---|---|---|
| `ml-explore/mlx` | [`fc344c986c41`](https://github.com/ml-explore/mlx/commit/fc344c986c4169d99f76b5d95ae6b4a58a359a63) · [CUDA] Pass MLX_CUDA_ARCH_LIST as a single quoted macro (#4839) (2026-11-06) | CUDA-only; target is Apple Metal, no applicability. |
| `oxiglade/mlx-rs` | [`adf439bf5361`](https://github.com/oxiglade/mlx-rs/commit/adf439bf5361d8a02955de7aaf651b0c45900945) · feat(mlx-sys): build against a prebuilt MLX with MLX_SYS_PREBUILT (#424) (2026-11-05) | Build option, not runtime fix; does not resolve prior Array Send/Sync/drop safety audit. No port. |
| `EricLBuehler/mistral.rs` | [`52b3c49b2021`](https://github.com/EricLBuehler/mistral.rs/commit/52b3c49b2021e77bbd80bcbbbcfae534a89decd0) · feat(serve): per-request context limits for coding agents (#2538) (2026-11-03) | Relevant concept, but this rMLX tree already contains per-request `max_ctx` override and context resolution. No duplicate implementation. |
| `panbanda/higgs` | [`837f1c2ac055`](https://github.com/panbanda/higgs/commit/837f1c2ac055e763bfc8f46eb4a263d0bd1582eb) · fix: satisfy clippy lints added in Rust 1.99 (#302) (2026-11-04) | Toolchain/lint maintenance only. |
| `waybarrios/vllm-mlx` | [`bda1643f38c6`](https://github.com/waybarrios/vllm-mlx/commit/bda1643f38c634f707999fe3462c45c299ded2d7) · Keep media out of text-only prefix cache paths (#728) (2026-11-05) | vLLM-MLX multimodal prefix-cache isolation; different implementation and no matching rMLX cache defect demonstrated. No port. |
| `vllm-project/vllm-metal` | [`9768348b5507`](https://github.com/vllm-project/vllm-metal/commit/9768348b55071517be75cebd7cbc219389f4ff11) · Allow seeded requests in deferred native decoding (#1252) (2026-11-07) | Enables seeded deferred decode while preserving sampler/speculation gates. Different vLLM scheduler; rMLX MTP is off and no equivalent deferred-native pipeline. Backlog only, no port/benchmark. |
| `Pushkinist/rMLX` | [`4c6e22ebc9ef`](https://github.com/Pushkinist/rMLX/commit/4c6e22ebc9ef4494189d2ffeb0ac1699ccd792f7) · chore(scripts): delete unused scripts, merge each family into one too… (2026-11-07) | Repo maintenance, not serving/runtime behavior; no port. |
| `youssofal/MTPLX` | [`eb580fce3fe4`](https://github.com/youssofal/MTPLX/commit/eb580fce3fe4465bafb261420e6fed794515dd61) · CI: run the macOS jobs on macos-15 (2026-11-06) | CI runner maintenance only; no runtime change. |
| `lablup/mlxcel` | [`f45a92cc984a`](https://github.com/lablup/mlxcel/commit/f45a92cc984a7455e70b2589842eb38382542c43) · update: advance MLX pin to 9f806b36 and refresh backend overlays (#2876) (2026-11-06) | Broad overlay rebase and pin update; cannot cherry-pick isolatedly or infer Metal gain. Keep current pin; benchmark only after an approved pin review. |

The other 8 references have unchanged HEAD from the 2026-11-02 scan: `thanhgiangleo/rMLX`, `vaibhavpandeyvpz/mlex`, `ericflo/kiln`, `OminiX-ai/OminiX-API`, `receptron/laya`, `ericlbuehler/candle-vllm`, `OminiX-ai/OminiX-MLX` and `huggingface/candle`.

## Tests / benchmarks
No performance benchmark was run: the new runtime/performance changes are CUDA-specific, vLLM scheduler-specific, or broad MLX overlay/pin updates and are not safely isolatable on the current production pin. A benchmark would not measure the referenced code without changing the dependency/runtime under test. For #2538, source inspection shows the feature is already represented locally; `CARGO_BUILD_JOBS=2 cargo test -p rmlx-models --lib context_tests` passed (16 passed, 0 failed). This validates current context resolution tests, not parity with mistral.rs implementation or end-to-end server behavior.

## Safety follow-ups retained
- mlx-rs #436 cross-thread lazy `Array` ownership/drop remains an audit item; this scan found no follow-up that closes it.
- Keep MLX 0.32.3 / mlx-c 0.7.0 unchanged; do not adopt mlxcel's broad pin/overlay update without separate approval and compatibility/correctness/performance gates.
- Keep MTP disabled; vllm-metal #1252 is not evidence to enable rMLX MTP.

## Evidence
Full SHA/title/date for all 17 feeds: `../upstream-review-20261107/github-scan-20261107.json`. Public patch references: `https://github.com/vllm-project/vllm-metal/pull/1252`, `https://github.com/EricLBuehler/mistral.rs/pull/2538`, `https://github.com/lablup/mlxcel/pull/2876`, `https://github.com/waybarrios/vllm-mlx/pull/728`.
