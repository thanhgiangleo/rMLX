# Upstream review — 2026-11-21

## Scope and verdict
Compared default-branch history for 18 GitHub references against the 2026-11-14 snapshot: the 17 repositories of the landscape report plus `ggml-org/llama.cpp`, added in this pass. Seven repositories have new commits (`ml-explore/mlx` 27, `lablup/mlxcel` 101, `panbanda/higgs` 197, `ggml-org/llama.cpp` 202, `vllm-project/vllm-metal` 12, `EricLBuehler/mistral.rs` 1, `huggingface/candle` 1). The GitHub API hit its rate limit part way, so mlxcel, higgs and llama.cpp were compared from blobless bare clones. Commits were filtered by title and about ten patches were read; no issues, pull requests or release artifacts were audited. This is a targeted review, not a full audit.

**No production code, dependency pin, model, server configuration, or service was changed by this review.** Three candidates are worth an experiment, none is ported yet. Every number below that belongs to mlxcel, higgs or llama.cpp is the upstream's own, measured on their hardware, and has not been reproduced on rMLX.

## Candidates

| Candidate | Upstream evidence | State in rMLX | Decision |
|---|---|---|---|
| Reuse a cached prefix for Qwen3.5 hybrid models | mlxcel [`20ff89d9`](https://github.com/lablup/mlxcel/commit/20ff89d9c75a72de26a24d995201126056918889) (#3055) stores recurrent state at each turn boundary. Its replay on qwen3.8-27b, edit one turn back: TTFT 87.0 s to 7.9 s, peak footprint 51.7 to 33.5 GB. higgs [`65f34fe7`](https://github.com/panbanda/higgs/commit/65f34fe7b7f681031eb862f0383775537fc6375f) resumes from recurrent checkpoints every 512 tokens, at most 8 per entry. | `Qwen35MoeEntry` is `ReusePolicy::ExactOnly`. A RAM slot is reused only on an Exact hit; a hydrated SSD entry may be reused as a strict prefix. Measured below: the whole history is prefilled again on every turn. | **Experiment first.** Needs the tail-logit judgement that `docs/PROMPT_CACHE.md` § "Judging a resume arm" requires. |
| Default cap on the MLX allocator cache | higgs [`1b81af1b`](https://github.com/panbanda/higgs/commit/1b81af1b204ea1a07b9202f379ef0007cd3498b1): one sixteenth of the recommended working set, at least 1 GB. Their Thinklite-27B run: footprint 65.5 to 47.1 GB, decode 28.9 to 28.8 tok/s. | `mlx_set_cache_limit` is called only inside `trim_buffer_cache`; there is no default limit. The production record already notes footprint far above RSS. | **Measure first.** A new flag or environment variable needs approval (CLAUDE.md). |
| Release prefill inputs held by lazy recurrent state | mlxcel [`37b053af`](https://github.com/lablup/mlxcel/commit/37b053af8c78eb0bb281b9134c1e46213ad2c762) (#3063): peak for a 28K-token prefill 59.5 to 31.8 GB on qwen3.8-27b; output byte-identical in 25 of 25 cells, prefill time within 3.5%. | `qwen3_5_moe/gated_delta_net.rs` contains no `eval` or `async_eval`; a grep only, not a measurement. | **Measure first.** The suspicion may be wrong. |

## Reviewed and not ported
| Repository | Item | Assessment for rMLX |
|---|---|---|
| `ggml-org/llama.cpp` | [`a946eb54`](https://github.com/ggml-org/llama.cpp/commit/a946eb541a6d3051496bdcc451a0fa85772b8dfd) (#32332): a `reasoning_effort` level the template raises on is answered with 400, not 500. | rMLX already does this: `output_config.effort` goes to the template as sent and a refused value is a 400 (`b993fad`). It confirms the design. |
| `ggml-org/llama.cpp` | [`0a767574`](https://github.com/ggml-org/llama.cpp/commit/0a76757469ea94ad5f88d14e18cc7370b9931f99) (#31913): sticky NaN in recurrent state. [`52975342`](https://github.com/ggml-org/llama.cpp/commit/52975342ff6b85127ff31930d39e36725fd08809) (#32434): server slot scheduling for recurrent models and LoRA. | No sign of the same defect in rMLX. Noted only. |
| `ggml-org/llama.cpp` | The other commits (CUDA, SYCL, Vulkan, OpenCL, Hexagon, web UI, new models, FP8 KV, host-memory MoE expert cache). | Discrete-GPU or non-Metal targets. No applicability. |
| `lablup/mlxcel` | [`5ee08ec6`](https://github.com/lablup/mlxcel/commit/5ee08ec651e5f4339f2e38dafdc5db4d2a43361e) (#3127): gate the SSM eval boundary on MLX's NAx flag instead of the chip brand string. | The cases it fixes are Nemotron-H and PLaMo 2 layers, which rMLX does not serve. `rmlx_mlx::nax_capability()` exists. No evidence the Qwen3.5 GDN path is affected. |
| `lablup/mlxcel` | MLA latent quantization, imagegen, NVFP4 loaders. | Other model families. |
| `ml-explore/mlx` | 27 commits, no release after v0.32.4. Metal items: affine `qmv_mma` for 2, 3, 5 and 6 bits (#4860), `malloc(0)` in the Metal allocator (#4881), `bool` in the Metal sort kernels (#4861). | The pin stays at 0.32.3 / mlx-c 0.7.0. Moving it is a separate pin review. |
| `vllm-project/vllm-metal` | vLLM 0.34 bump, GGUF MoE and Gemma 3, Python 3.13 wheels, MiniCPM-o. | Python and vLLM stack. No applicability. |
| `EricLBuehler/mistral.rs`, `huggingface/candle` | A maintainability refactor; clippy 1.100 lints. | Nothing to port. |

Unchanged since 2026-11-14: `oxiglade/mlx-rs`, `vaibhavpandeyvpz/mlex`, `thanhgiangleo/rMLX`, `Pushkinist/rMLX`, `ericflo/kiln`, `waybarrios/vllm-mlx`, `OminiX-ai/OminiX-API`, `OminiX-ai/OminiX-MLX`, `receptron/laya`, `ericlbuehler/candle-vllm`, `youssofal/MTPLX`.

## Carried from the 2026-11-14 scan
That scan has no file in this tree. Two of its candidates became commit `b993fad`: reasoning token budgets (mistral.rs #2541) and Anthropic `output_config.effort` (llama.cpp #32321), both on `/v1/messages`. Noted and not started: mlxcel #3044, #2999 and #3001; mistral.rs #2542; higgs #325 and #310; vllm-metal #1316 and #1192.

## Measurement: prompt cache on the production configuration
Date 2026-11-15. A `rmlx serve` built from `96bae2c` ran on a spare port with the production flags (`--max-ctx 65536 --kv-quant none --prompt-cache-slots 2 --prompt-cache-ram-gb 1 --experimental-batch-size 1`) on the production model. Six chat turns, synthetic prompt, the history growing by about 2,560 tokens a turn, `max_tokens` 3.

| | Prompt tokens | Time per turn | Cache hits / misses per turn | Branch |
|---|---|---|---|---|
| Turn 0 | 12,105 | 8.8 s | 0 / 1 | `no_match` |
| Turns 1 to 5 | 14,664 to 24,900 | 10.7 s to 19.1 s | 1 / 0 | `hydrated_declined_to_exact` |

Time grows with the token count at about 1,300 to 1,370 tokens/s, so nothing is saved. A slot that shares the prefix is found and then declined as not Exact-eligible. Thinking on and off give the same result (19.5 s and 19.1 s at turn 5). With a reused prefix a turn would prefill about 2,560 new tokens, roughly 1.9 s; that is an estimate from the prefill rate, not a measurement.

Limits: synthetic prompts, not agent traffic. The assistant reply was a fixed string, so the one-token mismatch at the end of the reasoning marker that a template probe showed between turns was not exercised. `--kv-ssd-cache-gb` was not tried.

## Evidence
Full SHA, title and date for every repository: `../upstream-review-20261121/github-scan-20261121.json`; the 2026-11-14 snapshot is `../upstream-review-20261114/github-scan-20261114.json`. The measurement script and logs were kept outside the repository.
