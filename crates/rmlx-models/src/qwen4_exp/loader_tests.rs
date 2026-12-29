use super::load_from_path;

use safetensors::tensor::TensorView;
use std::collections::BTreeMap;

fn write_tiny_checkpoint(root: &std::path::Path, qsa: bool, ple: bool) {
    let mut config = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": true,
        "text_config": {
            "model_type": "qwen4_exp", "max_position_embeddings": 64,
            "num_hidden_layers": if qsa { 2 } else { 1 }, "hidden_size": 4, "num_attention_heads": 1,
            "num_key_value_heads": 1, "head_dim": 4, "vocab_size": 8, "rms_norm_eps": 1e-6,
            "num_experts": 2, "num_experts_per_tok": 1,
            "moe_intermediate_size": 2, "shared_expert_intermediate_size": 2,
            "hc_count": 2, "hc_lowrank": 2,
            "linear_num_value_heads": 1, "linear_num_key_heads": 1,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 2,
            "indexer_n_heads": if qsa { 2 } else { 1 }, "indexer_kv_heads": 1, "indexer_head_dim": 4,
            "indexer_budget": if qsa { 1 } else { 2 }, "indexer_compress_ratio": 1,
            "ngram_size": 2, "heads_per_ngram": 1, "ngram_vocab_size_base": 1,
            "ple_embed_dim": if ple { 64 } else { 4 },
            "ple_layer_ids": if ple { vec![2] } else { vec![] },
            "split_ngram_parts": 1,
            "make_ngram_vocab_size_divisible_by": 512, "ple_conv_kernel_size": 1,
            "layer_types": if qsa { vec!["full_attention", "linear_attention"] } else { vec!["linear_attention"] },
            "rope_parameters": {"type": "default", "mrope_section": [1, 1, 0], "rope_theta": 10000, "partial_rotary_factor": 0.5},
            "eos_token_id": 2
        }
    });
    config["vision_config"] = serde_json::json!({
        "model_type": "qwen4_exp", "depth": 0, "hidden_size": 4,
        "intermediate_size": 4, "out_hidden_size": 4, "num_heads": 1,
        "image_size": 4, "patch_size": 2, "vocab_size": 8,
        "spatial_patch_size": 2, "spatial_merge_size": 1,
        "temporal_patch_size": 1, "num_position_embeddings": 4,
        "deepstack_visual_indexes": []
    });
    std::fs::write(
        root.join("config.json"),
        serde_json::to_vec(&config).expect("serialize config"),
    )
    .expect("write config");

    let h = "language_model.model";
    let layer = format!("{h}.layers.0");
    let mut specs = vec![
        (format!("{h}.embed_tokens.weight"), vec![8, 4]),
        ("language_model.lm_head.weight".to_owned(), vec![8, 4]),
        (
            format!("{h}.hyper_connection_mixer.hc_norm.weight"),
            vec![8],
        ),
        (
            format!("{h}.hyper_connection_mixer.input_mix_weight_down.weight"),
            vec![2, 8],
        ),
        (
            format!("{h}.hyper_connection_mixer.input_mix_weight_up.weight"),
            vec![8, 2],
        ),
        (
            format!("{layer}.linear_attn.in_proj_qkv.weight"),
            vec![96, 4],
        ),
        (format!("{layer}.linear_attn.in_proj_z.weight"), vec![32, 4]),
        (format!("{layer}.linear_attn.in_proj_b.weight"), vec![1, 4]),
        (format!("{layer}.linear_attn.in_proj_a.weight"), vec![1, 4]),
        (format!("{layer}.linear_attn.conv1d.weight"), vec![96, 2, 1]),
        (format!("{layer}.linear_attn.norm.weight"), vec![32]),
        (format!("{layer}.linear_attn.A_log"), vec![1]),
        (format!("{layer}.linear_attn.dt_bias"), vec![1]),
        (format!("{layer}.linear_attn.out_proj.weight"), vec![4, 32]),
        (format!("{layer}.mlp.gate.weight"), vec![2, 4]),
        (
            format!("{layer}.mlp.switch_mlp.gate_proj.weight"),
            vec![2, 2, 4],
        ),
        (
            format!("{layer}.mlp.switch_mlp.up_proj.weight"),
            vec![2, 2, 4],
        ),
        (
            format!("{layer}.mlp.switch_mlp.down_proj.weight"),
            vec![2, 4, 2],
        ),
        (
            format!("{layer}.mlp.shared_expert.gate_proj.weight"),
            vec![2, 4],
        ),
        (
            format!("{layer}.mlp.shared_expert.up_proj.weight"),
            vec![2, 4],
        ),
        (
            format!("{layer}.mlp.shared_expert.down_proj.weight"),
            vec![4, 2],
        ),
        (format!("{layer}.mlp.shared_expert_gate.weight"), vec![1, 4]),
    ];
    if qsa {
        specs.retain(|(name, _)| !name.contains(".linear_attn."));
        specs.extend([
            (format!("{layer}.self_attn.q_proj.weight"), vec![8, 4]),
            (format!("{layer}.self_attn.k_proj.weight"), vec![4, 4]),
            (format!("{layer}.self_attn.v_proj.weight"), vec![4, 4]),
            (format!("{layer}.self_attn.o_proj.weight"), vec![4, 4]),
            (format!("{layer}.self_attn.q_norm.weight"), vec![4]),
            (format!("{layer}.self_attn.k_norm.weight"), vec![4]),
            (
                format!("{layer}.self_attn.indexer.index_qk_proj.weight"),
                vec![12, 4],
            ),
            (
                format!("{layer}.self_attn.indexer.q_layernorm.weight"),
                vec![4],
            ),
            (
                format!("{layer}.self_attn.indexer.k_layernorm.weight"),
                vec![4],
            ),
        ]);
    }
    for branch in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let prefix = format!("{layer}.{branch}");
        specs.extend([
            (format!("{prefix}.hc_norm.weight"), vec![8]),
            (format!("{prefix}.input_mix_weight_down.weight"), vec![2, 8]),
            (format!("{prefix}.input_mix_weight_up.weight"), vec![8, 2]),
            (format!("{prefix}.block_inject_weight.weight"), vec![2, 8]),
        ]);
    }

    if qsa {
        let second_layer = format!("{h}.layers.1");
        let second_layer_specs = specs
            .iter()
            .filter(|(name, _)| {
                name.starts_with(&format!("{layer}.")) && !name.contains(".self_attn.")
            })
            .map(|(name, shape)| (name.replacen(&layer, &second_layer, 1), shape.clone()))
            .collect::<Vec<_>>();
        specs.extend(second_layer_specs);
        specs.extend([
            (
                format!("{second_layer}.linear_attn.in_proj_qkv.weight"),
                vec![96, 4],
            ),
            (
                format!("{second_layer}.linear_attn.in_proj_z.weight"),
                vec![32, 4],
            ),
            (
                format!("{second_layer}.linear_attn.in_proj_b.weight"),
                vec![1, 4],
            ),
            (
                format!("{second_layer}.linear_attn.in_proj_a.weight"),
                vec![1, 4],
            ),
            (
                format!("{second_layer}.linear_attn.conv1d.weight"),
                vec![96, 2, 1],
            ),
            (format!("{second_layer}.linear_attn.norm.weight"), vec![32]),
            (format!("{second_layer}.linear_attn.A_log"), vec![1]),
            (format!("{second_layer}.linear_attn.dt_bias"), vec![1]),
            (
                format!("{second_layer}.linear_attn.out_proj.weight"),
                vec![4, 32],
            ),
        ]);
        if ple {
            specs.extend([
                (format!("{second_layer}.ple.key_proj.weight"), vec![8, 64]),
                (format!("{second_layer}.ple.value_proj.weight"), vec![4, 64]),
                (format!("{second_layer}.ple.norm_key.weight"), vec![8]),
                (format!("{second_layer}.ple.norm_query.weight"), vec![8]),
                (format!("{second_layer}.ple.norm_conv.weight"), vec![8]),
                (format!("{second_layer}.ple.conv1d.weight"), vec![8, 1, 1]),
            ]);
        }
    }

    let storage = specs
        .iter()
        .map(|(name, shape)| {
            let mut bytes = vec![0_u8; shape.iter().product::<usize>() * 2];
            let values = if name == &format!("{h}.embed_tokens.weight") {
                Some(
                    (0..8)
                        .flat_map(|token| [token as f32 * 0.25, token as f32 * -0.125, 0.5, -0.25])
                        .collect::<Vec<_>>(),
                )
            } else if name == "language_model.lm_head.weight" {
                Some(
                    (0..8)
                        .flat_map(|row| [row as f32 * 0.125, 0.25, row as f32 * -0.0625, -0.125])
                        .collect::<Vec<_>>(),
                )
            } else if qsa
                && (name.starts_with(&format!("{layer}.self_attn.")) && name.ends_with(".weight"))
            {
                Some(
                    (0..shape.iter().product::<usize>())
                        .map(|index| ((index % 5) as i32 - 2) as f32 * 0.01)
                        .collect::<Vec<_>>(),
                )
            } else if name.contains(".linear_attn.in_proj_")
                || name.ends_with(".linear_attn.conv1d.weight")
                || name.ends_with(".linear_attn.out_proj.weight")
            {
                Some(
                    (0..shape.iter().product::<usize>())
                        .map(|index| ((index % 7) as i32 - 3) as f32 * 0.002)
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            if let Some(values) = values {
                for (slot, value) in bytes.chunks_exact_mut(2).zip(values) {
                    let bf16 = (value.to_bits() >> 16) as u16;
                    slot.copy_from_slice(&bf16.to_le_bytes());
                }
            }
            bytes
        })
        .collect::<Vec<_>>(); // Mostly zero BF16 weights with non-zero embedding/head.
    let mut tensors = Vec::with_capacity(specs.len());
    let mut weight_map = BTreeMap::new();
    for ((name, shape), data) in specs.iter().zip(&storage) {
        let view =
            TensorView::new(safetensors::Dtype::BF16, shape.clone(), data).expect("zero tensor");
        tensors.push((name.clone(), view));
        weight_map.insert(name.clone(), "model.safetensors");
    }
    let bytes = safetensors::serialize(tensors, None).expect("serialize weights");
    std::fs::write(root.join("model.safetensors"), bytes).expect("write weights");
    if ple {
        let ple_stem = format!("{h}.layers.1.ple.ple_embedding.ngram_embedding.shards.0");
        let weights = vec![0_u8; 512 * 8 * 4];
        let mut scales = Vec::with_capacity(512 * 2);
        let mut biases = Vec::with_capacity(512 * 2);
        let mut dense_reference = Vec::with_capacity(512 * 64 * 2);
        for row in 0..512_u16 {
            scales.extend_from_slice(&0x3f80_u16.to_le_bytes()); // BF16 1.0
            let value = f32::from(row % 7) / 16.0;
            let bias = (value.to_bits() >> 16) as u16;
            biases.extend_from_slice(&bias.to_le_bytes());
            for _ in 0..64 {
                dense_reference.extend_from_slice(&bias.to_le_bytes());
            }
        }
        let ple_tensors = vec![
            (
                format!("{ple_stem}.weight"),
                TensorView::new(safetensors::Dtype::U32, vec![512, 8], &weights)
                    .expect("PLE affine-Q4 weights"),
            ),
            (
                format!("{ple_stem}.scales"),
                TensorView::new(safetensors::Dtype::BF16, vec![512, 1], &scales)
                    .expect("PLE scales"),
            ),
            (
                format!("{ple_stem}.biases"),
                TensorView::new(safetensors::Dtype::BF16, vec![512, 1], &biases)
                    .expect("PLE biases"),
            ),
        ];
        std::fs::write(
            root.join("ple.safetensors"),
            safetensors::serialize(ple_tensors, None).expect("serialize PLE rows"),
        )
        .expect("write PLE table");
        std::fs::write(
            root.join("ple_reference.safetensors"),
            safetensors::serialize(
                vec![(
                    format!("{ple_stem}.weight"),
                    TensorView::new(safetensors::Dtype::BF16, vec![512, 64], &dense_reference)
                        .expect("dense reference PLE rows"),
                )],
                None,
            )
            .expect("serialize dense reference PLE rows"),
        )
        .expect("write dense reference PLE rows");
        for component in ["weight", "scales", "biases"] {
            weight_map.insert(format!("{ple_stem}.{component}"), "ple.safetensors");
        }
    }
    let index = serde_json::json!({ "weight_map": weight_map });
    std::fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).expect("serialize index"),
    )
    .expect("write index");
}

#[test]
fn tiny_checkpoint_constructs_native_qwen4_model() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary checkpoint");
    write_tiny_checkpoint(root.path(), false, false);
    let model = load_from_path(root.path())?;
    assert_eq!(model.cfg.num_hidden_layers, 1);
    let cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    assert_eq!(cache.offset(), 0);
    Ok(())
}

/// Exercise the public shared architecture registry/loader, not only the
/// Qwen4-specific loader, then execute one tiny forward through the dispatch
/// enum. This guards against a model that works in isolation but is not
/// actually servable through rMLX's standard architecture path.
#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn tiny_qwen4_loads_and_forwards_through_shared_architecture_dispatch(
) -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary checkpoint");
    write_tiny_checkpoint(root.path(), false, false);
    let architecture = crate::arch::load_model(
        root.path(),
        rmlx_mlx::Device::Gpu,
        &crate::arch::LoadOpts::default(),
    )?;
    assert!(matches!(
        architecture,
        crate::arch::Architecture::Qwen4Exp(_)
    ));
    assert_eq!(architecture.num_hidden_layers(), 1);
    let embedded = architecture.embed_tokens_raw(&[3, 4], rmlx_mlx::Device::Gpu)?;
    assert_eq!(embedded.shape(), [1, 2, 4]);
    let (logits, taps) =
        architecture.forward_seq_with_hidden_taps(&[3, 4], &[0], rmlx_mlx::Device::Gpu)?;
    assert_eq!(logits.shape(), [1, 1, 8]);
    assert_eq!(taps.shape(), [1, 2, 4]);
    let final_tap = taps.slice(&[0, 1, 0], &[1, 2, 4], &[1, 1, 1], rmlx_mlx::Device::Gpu)?;
    let head_logits = architecture.logits_from_final_hidden(&final_tap, rmlx_mlx::Device::Gpu)?;
    assert_eq!(head_logits.shape(), [1, 1, 8]);
    embedded.eval()?;
    head_logits.eval()?;
    logits.eval()?;
    taps.eval()?;
    assert_eq!(head_logits.to_bytes()?, logits.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn dflash_qwen4_chunked_prefill_keeps_tail_taps_and_seed_logits() -> rmlx_core::error::Result<()> {
    use std::sync::atomic::AtomicBool;

    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let prompt = [3, 4, 5, 6];
    let tap_ids = [0, 1];
    let mut cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let (actual_logits, actual_taps) = crate::speculative::dflash2::round::qwen4_prefill_capture(
        &model,
        &mut cache,
        &prompt,
        &tap_ids,
        2,
        device,
        &AtomicBool::new(false),
    )?;
    let (expected_logits, expected_taps) =
        model.forward_seq_with_hidden_taps(&prompt, &tap_ids, device)?;
    let expected_tail = expected_taps.slice(&[0, 2, 0], &[1, 4, 8], &[1, 1, 1], device)?;
    for array in [
        &actual_logits,
        &actual_taps,
        &expected_logits,
        &expected_tail,
    ] {
        array.eval()?;
    }
    assert_eq!(actual_logits.to_bytes()?, expected_logits.to_bytes()?);
    assert_eq!(actual_taps.shape(), [1, 2, 8]);
    assert_eq!(actual_taps.to_bytes()?, expected_tail.to_bytes()?);
    assert_eq!(cache.offset(), prompt.len() as i32);
    assert!(!cache.in_prefill());
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn dflash2_round_loop_runs_on_qwen4_and_matches_plain_greedy() -> rmlx_core::error::Result<()> {
    use std::sync::atomic::AtomicBool;

    use crate::{
        arch::Architecture,
        layers::{Activation, Linear, Mlp, RmsNorm},
        sampler::{Pcg32, PenaltyConfig, SamplerConfig},
        speculative::dflash2::{
            dflash2_generate, DFlash2Config, DFlash2Conv, DFlash2Drafter, DFlash2Layer,
            DFlash2Selector,
        },
    };

    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary Qwen4 checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let qwen4 = load_from_path(root.path())?;
    let verifier = Architecture::Qwen4Exp(Box::new(qwen4));
    let device = rmlx_mlx::Device::Gpu;
    let patterned_linear = |rows: i32, cols: i32, gain: f32| {
        let values = (0..rows as usize * cols as usize)
            .map(|index| {
                let row = index / cols as usize;
                let col = index % cols as usize;
                if row == col {
                    gain
                } else {
                    gain * (((row * 3 + col * 5) % 7) as f32 + 1.0) / 128.0
                }
            })
            .collect::<Vec<_>>();
        Ok::<Linear, rmlx_core::error::Error>(Linear::Plain {
            weight: rmlx_mlx::Array::from_f32_slice(&values, &[rows, cols])?,
        })
    };
    let hidden = 4;
    let rank = 2;
    let groups = hidden / 2;
    let dynamic_conv = || -> rmlx_core::error::Result<DFlash2Conv> {
        let base = (0..2 * 2 * hidden)
            .map(|index| if (index / hidden) % 2 == 0 { 0.8 } else { 0.1 })
            .collect::<Vec<f32>>();
        Ok(DFlash2Conv {
            base_kernel: rmlx_mlx::Array::from_f32_slice(&base, &[2, 2, hidden])?,
            kernel_projection: patterned_linear(2 * 2 * groups, hidden, 0.015)?,
        })
    };
    // Exercise the complete one-layer DFlash2 trunk with deterministic
    // non-zero attention, MLP, convolution and selector weights. The separately
    // reference-tested real sidecar remains the oracle for production-width
    // drafter math; this fixture makes the Qwen4 verifier/round-loop test
    // sensitive to the DFlash2 decoder actually running.
    let drafter = DFlash2Drafter {
        fc: patterned_linear(hidden, 2 * hidden, 0.04)?,
        hidden_norm: RmsNorm {
            weight: None,
            eps: 1e-6,
        },
        norm: RmsNorm {
            weight: None,
            eps: 1e-6,
        },
        layers: vec![DFlash2Layer {
            input_layernorm: RmsNorm {
                weight: None,
                eps: 1e-6,
            },
            post_attention_layernorm: RmsNorm {
                weight: None,
                eps: 1e-6,
            },
            q_proj: patterned_linear(hidden, hidden, 0.11)?,
            k_proj: patterned_linear(hidden, hidden, 0.09)?,
            v_proj: patterned_linear(hidden, hidden, 0.13)?,
            o_proj: patterned_linear(hidden, hidden, 0.12)?,
            q_norm: RmsNorm {
                weight: None,
                eps: 1e-6,
            },
            k_norm: RmsNorm {
                weight: None,
                eps: 1e-6,
            },
            mlp: Mlp {
                gate_proj: patterned_linear(hidden, hidden, 0.08)?,
                up_proj: patterned_linear(hidden, hidden, 0.07)?,
                down_proj: patterned_linear(hidden, hidden, 0.06)?,
                activation: Activation::Silu,
            },
            attention_conv: dynamic_conv()?,
            mlp_conv: dynamic_conv()?,
        }],
        selector: DFlash2Selector {
            hidden_projection: patterned_linear(rank, hidden, 0.05)?,
            predecessor_codebook: rmlx_mlx::Array::from_f32_slice(
                &[
                    0.1, 0.2, 0.3, 0.1, 0.2, 0.4, 0.4, 0.3, 0.5, 0.1, 0.6, 0.4, 0.7, 0.2, 0.8, 0.5,
                ],
                &[8, rank],
            )?,
            successor_codebook: rmlx_mlx::Array::from_f32_slice(
                &[
                    0.2, 0.1, 0.1, 0.3, 0.4, 0.2, 0.3, 0.5, 0.1, 0.6, 0.5, 0.2, 0.7, 0.4, 0.6, 0.8,
                ],
                &[8, rank],
            )?,
        },
        cfg: DFlash2Config {
            hidden_size: hidden as usize,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: hidden as usize,
            intermediate_size: hidden as usize,
            vocab_size: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            sliding_window: 16,
            is_causal: true,
            block_size: 4,
            conv_group_size: 2,
            conv_kernel_size: 2,
            selector_rank: rank as usize,
            selector_top_k: 2,
            mask_token_id: 7,
            target_layer_ids: vec![0, 1],
        },
        device,
    };
    use tokenizers::models::wordlevel::WordLevel;
    let tokenizer = tokenizers::Tokenizer::new(
        WordLevel::builder()
            .vocab((0_u32..8).map(|id| (format!("tok{id}"), id)).collect())
            .unk_token("tok0".to_owned())
            .build()
            .expect("literal vocab"),
    );
    let sampler = SamplerConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: Some(7),
        top_logprobs_k: 0,
    };
    let mut callback = |_: &crate::decode_loop::ProbeStep| None;
    let cancel = AtomicBool::new(false);
    let (spec_steps, ran_block) = dflash2_generate(
        &verifier,
        &drafter,
        &tokenizer,
        &[3, 4],
        4,
        4,
        Some(rmlx_kv_quant::KvQuant::None),
        Some(16),
        &[],
        &mut callback,
        &sampler,
        device,
        &cancel,
    )?;
    assert!(ran_block > 1);

    let reference_root = tempfile::tempdir().expect("independent Qwen4 checkpoint");
    write_tiny_checkpoint(reference_root.path(), true, true);
    let reference_model = load_from_path(reference_root.path())?;
    let mut rng = Pcg32::new(7);
    let mut history = Vec::new();
    let mut reference_callback = |_: &crate::decode_loop::ProbeStep| None;
    let plain_steps = crate::qwen4_exp::generate_greedy(
        &reference_model,
        &tokenizer,
        &[3, 4],
        4,
        device,
        rmlx_kv_quant::KvQuant::None,
        Some(16),
        0,
        &[],
        &mut reference_callback,
        None,
        &sampler,
        &mut rng,
        &PenaltyConfig::default(),
        &mut history,
        &cancel,
    )?;
    assert_eq!(
        spec_steps.iter().map(|s| s.token_id).collect::<Vec<_>>(),
        plain_steps.iter().map(|s| s.token_id).collect::<Vec<_>>(),
    );
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn request_cache_refuses_chunks_past_context_without_mutating_state() -> rmlx_core::error::Result<()>
{
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary checkpoint");
    write_tiny_checkpoint(root.path(), false, false);
    let model = load_from_path(root.path())?;
    let mut cache = model.new_cache_with_max_seq(rmlx_kv_quant::KvQuant::None, 2)?;
    assert_eq!(cache.max_seq(), 2);
    let error = model
        .forward_chunk(&[3, 4, 5], &mut cache, rmlx_mlx::Device::Gpu)
        .expect_err("oversized initial chunk must fail before running model kernels");
    assert!(error.to_string().contains("exceed cache context limit"));
    assert_eq!(
        cache.offset(),
        0,
        "rejected request must not advance cache state"
    );
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn tiny_qwen4_generation_uses_request_cache_and_reports_kv_bytes() -> rmlx_core::error::Result<()> {
    use crate::sampler::{Pcg32, PenaltyConfig, SamplerConfig};
    use std::sync::atomic::AtomicBool;
    use tokenizers::models::wordlevel::WordLevel;

    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary Qwen4 checkpoint");
    write_tiny_checkpoint(root.path(), true, false);
    let model = crate::arch::load_model(
        root.path(),
        rmlx_mlx::Device::Gpu,
        &crate::arch::LoadOpts::default(),
    )?;
    assert!(crate::arch::is_arch_supported(
        "Qwen4MoeForConditionalGeneration"
    ));
    assert_eq!(model.arch_class(), "Qwen4MoeForConditionalGeneration");
    let vocab = (0_u32..8).map(|i| (format!("tok{i}"), i)).collect();
    let tokenizer = tokenizers::Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("tok0".to_owned())
            .build()
            .expect("literal tiny vocab"),
    );
    let sampler = SamplerConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: Some(7),
        top_logprobs_k: 0,
    };
    let penalty = PenaltyConfig::default();
    let mut rng = Pcg32::new(7);
    let mut history = Vec::new();
    let mut callback = |_: &crate::decode_loop::ProbeStep| None;
    let cancel = AtomicBool::new(false);
    let steps = model.generate_greedy(
        &tokenizer,
        &[3, 4],
        3,
        rmlx_mlx::Device::Gpu,
        Some(rmlx_kv_quant::KvQuant::None),
        Some(8),
        0,
        &[],
        &mut callback,
        None,
        &sampler,
        &mut rng,
        &penalty,
        &mut history,
        &cancel,
    )?;
    assert_eq!(steps.len(), 3);
    assert_eq!(history.len(), 3);
    assert!(model.kv_cache_bytes_sample().seq > 0);
    assert!(model.kv_cache_bytes_sample().bytes > 0);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn tiny_checkpoint_cached_chunk_matches_uncached_logits() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary checkpoint");
    write_tiny_checkpoint(root.path(), false, false);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let full_a = model.forward_seq(&[3, 4, 5], device)?;
    let full_b = model.forward_seq(&[6, 2, 3], device)?;
    let mut cache_a = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let mut cache_b = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _prefill_a = model.forward_chunk(&[3, 4], &mut cache_a, device)?;
    let _prefill_b = model.forward_chunk(&[6], &mut cache_b, device)?;
    assert_eq!(cache_a.offset(), 2);
    assert_eq!(cache_b.offset(), 1);
    let decoded_a = model.forward_chunk(&[5], &mut cache_a, device)?;
    let _middle_b = model.forward_chunk(&[2], &mut cache_b, device)?;
    let decoded_b = model.forward_chunk(&[3], &mut cache_b, device)?;
    assert_eq!(cache_a.offset(), 3);
    assert_eq!(cache_b.offset(), 3);
    full_a.eval()?;
    full_b.eval()?;
    decoded_a.eval()?;
    decoded_b.eval()?;
    let full_a_bytes = full_a.to_bytes()?;
    let full_b_bytes = full_b.to_bytes()?;
    assert!(full_a_bytes.iter().any(|byte| *byte != 0));
    assert_ne!(full_a_bytes, full_b_bytes);
    assert_eq!(full_a_bytes, decoded_a.to_bytes()?);
    assert_eq!(full_b_bytes, decoded_b.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_speculative_rollback_restores_qsa_gdn_and_ple_state() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut cache, device)?;
    model.begin_speculative_round(&mut cache)?;
    let _ = model.forward_chunk(&[5, 6], &mut cache, device)?;
    assert_eq!(cache.offset(), 4);
    model.rollback_speculative_round(&mut cache, 1, device)?;
    assert_eq!(cache.offset(), 3);
    let actual = model.forward_chunk(&[7], &mut cache, device)?;
    let mut baseline = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut baseline, device)?;
    let _ = model.forward_chunk(&[5], &mut baseline, device)?;
    let expected = model.forward_chunk(&[7], &mut baseline, device)?;
    actual.eval()?;
    expected.eval()?;
    assert_eq!(actual.to_bytes()?, expected.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_cached_verifier_returns_per_position_logits_and_taps() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut verify_cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut verify_cache, device)?;
    model.begin_speculative_round(&mut verify_cache)?;
    let (verify_logits, verify_taps) =
        model.forward_chunk_verify_capture(&[5, 6], &[0, 1], &mut verify_cache, device)?;
    assert_eq!(verify_logits.shape(), [1, 2, 8]);
    assert_eq!(verify_taps.shape(), [1, 2, 8]);

    let mut step_cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut step_cache, device)?;
    let first = model.forward_chunk(&[5], &mut step_cache, device)?;
    let second = model.forward_chunk(&[6], &mut step_cache, device)?;
    let step_logits = rmlx_mlx::concatenate(&[&first, &second], 1, device)?;
    let mut tap_cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut tap_cache, device)?;
    let (_, expected_taps) =
        model.forward_chunk_with_hidden_taps(&[5, 6], &[0, 1], &mut tap_cache, device)?;
    for array in [&verify_logits, &step_logits, &verify_taps, &expected_taps] {
        array.eval()?;
    }
    let max_abs_diff = |left: &[u8], right: &[u8]| {
        assert_eq!(left.len(), right.len());
        left.chunks_exact(4)
            .zip(right.chunks_exact(4))
            .map(|(a, b)| {
                let a = f32::from_le_bytes(a.try_into().expect("f32 bytes"));
                let b = f32::from_le_bytes(b.try_into().expect("f32 bytes"));
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max)
    };
    assert!(max_abs_diff(&verify_logits.to_bytes()?, &step_logits.to_bytes()?) <= 1e-3);
    assert_eq!(verify_taps.to_bytes()?, expected_taps.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_speculative_zero_acceptance_restores_the_round_prefix() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut cache, device)?;
    model.begin_speculative_round(&mut cache)?;
    let _ = model.forward_chunk(&[5, 6], &mut cache, device)?;
    model.rollback_speculative_round(&mut cache, 0, device)?;
    assert_eq!(cache.offset(), 2);
    let actual = model.forward_chunk(&[5], &mut cache, device)?;

    let mut baseline = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut baseline, device)?;
    let expected = model.forward_chunk(&[5], &mut baseline, device)?;
    actual.eval()?;
    expected.eval()?;
    assert_eq!(actual.to_bytes()?, expected.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_speculative_rollback_spanning_cached_calls_matches_streaming_baseline(
) -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut cache, device)?;
    model.begin_speculative_round(&mut cache)?;
    let _ = model.forward_chunk(&[5], &mut cache, device)?;
    let _ = model.forward_chunk(&[6], &mut cache, device)?;
    model.rollback_speculative_round(&mut cache, 1, device)?;
    let actual = model.forward_chunk(&[7], &mut cache, device)?;

    let mut baseline = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut baseline, device)?;
    let _ = model.forward_chunk(&[5], &mut baseline, device)?;
    let expected = model.forward_chunk(&[7], &mut baseline, device)?;
    actual.eval()?;
    expected.eval()?;
    assert_eq!(actual.to_bytes()?, expected.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_speculative_rounds_are_isolated_across_interleaved_requests(
) -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut cache_a = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let mut cache_b = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut cache_a, device)?;
    let _ = model.forward_chunk(&[6, 5], &mut cache_b, device)?;
    model.begin_speculative_round(&mut cache_a)?;
    model.begin_speculative_round(&mut cache_b)?;
    let _ = model.forward_chunk(&[5, 6], &mut cache_a, device)?;
    let _ = model.forward_chunk(&[4, 3], &mut cache_b, device)?;
    model.rollback_speculative_round(&mut cache_a, 1, device)?;
    model.commit_speculative_round(&mut cache_b)?;
    let output_a = model.forward_chunk(&[7], &mut cache_a, device)?;
    let output_b = model.forward_chunk(&[2], &mut cache_b, device)?;

    let mut baseline_a = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut baseline_a, device)?;
    let _ = model.forward_chunk(&[5], &mut baseline_a, device)?;
    let expected_a = model.forward_chunk(&[7], &mut baseline_a, device)?;
    let mut baseline_b = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[6, 5], &mut baseline_b, device)?;
    let _ = model.forward_chunk(&[4, 3], &mut baseline_b, device)?;
    let expected_b = model.forward_chunk(&[2], &mut baseline_b, device)?;
    for array in [&output_a, &output_b, &expected_a, &expected_b] {
        array.eval()?;
    }
    assert_eq!(output_a.to_bytes()?, expected_a.to_bytes()?);
    assert_eq!(output_b.to_bytes()?, expected_b.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn qwen4_speculative_full_commit_keeps_all_cache_state() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA+PLE checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let mut cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut cache, device)?;
    model.begin_speculative_round(&mut cache)?;
    let _ = model.forward_chunk(&[5, 6], &mut cache, device)?;
    model.commit_speculative_round(&mut cache)?;
    assert_eq!(cache.offset(), 4);
    let actual = model.forward_chunk(&[7], &mut cache, device)?;
    let mut baseline = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let _ = model.forward_chunk(&[3, 4], &mut baseline, device)?;
    let _ = model.forward_chunk(&[5, 6], &mut baseline, device)?;
    let expected = model.forward_chunk(&[7], &mut baseline, device)?;
    actual.eval()?;
    expected.eval()?;
    assert_eq!(actual.to_bytes()?, expected.to_bytes()?);
    Ok(())
}

#[test]
#[ignore = "GPU Metal context; run serialized under rmlx claim"]
fn tiny_qsa_checkpoint_interleaved_cached_chunks_match_uncached_logits(
) -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let root = tempfile::tempdir().expect("temporary QSA checkpoint");
    write_tiny_checkpoint(root.path(), true, true);
    let model = load_from_path(root.path())?;
    let device = rmlx_mlx::Device::Gpu;
    let tokens_a = [3, 4, 5, 6];
    let tokens_b = [6, 5, 4, 3];
    let full_a = model.forward_seq(&tokens_a, device)?;
    let full_b = model.forward_seq(&tokens_b, device)?;
    let (_tap_logits, target_taps) =
        model.forward_seq_with_hidden_taps(&tokens_a, &[0, 1], device)?;
    assert_eq!(target_taps.shape(), [1, 4, 8]);
    target_taps.eval()?;
    let target_tap_bytes = target_taps.to_bytes()?;
    let mut tap_cache = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let (_, first_taps) =
        model.forward_chunk_with_hidden_taps(&tokens_a[..2], &[0, 1], &mut tap_cache, device)?;
    let (_, second_taps) =
        model.forward_chunk_with_hidden_taps(&tokens_a[2..], &[0, 1], &mut tap_cache, device)?;
    let streamed_taps = rmlx_mlx::concatenate(&[&first_taps, &second_taps], 1, device)?;
    streamed_taps.eval()?;
    assert_eq!(streamed_taps.shape(), target_taps.shape());
    assert_eq!(streamed_taps.to_bytes()?, target_tap_bytes);
    assert_eq!(tap_cache.offset(), tokens_a.len() as i32);

    let mut cache_a = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    let mut cache_b = model.new_cache(rmlx_kv_quant::KvQuant::None)?;
    model.enter_prefill(&mut cache_a)?;
    model.enter_prefill(&mut cache_b)?;
    let _ = model.forward_chunk(&tokens_a[..2], &mut cache_a, device)?;
    let _ = model.forward_chunk(&tokens_b[..1], &mut cache_b, device)?;
    model.eval_prefill_state(&cache_a)?;
    model.eval_prefill_state(&cache_b)?;
    let _ = model.forward_chunk(&tokens_b[1..3], &mut cache_b, device)?;
    let _ = model.forward_chunk(&tokens_a[2..3], &mut cache_a, device)?;
    model.eval_prefill_state(&cache_a)?;
    model.eval_prefill_state(&cache_b)?;
    model.exit_prefill(&mut cache_a, device)?;
    model.exit_prefill(&mut cache_b, device)?;
    let decoded_a = model.forward_chunk(&tokens_a[3..], &mut cache_a, device)?;
    let decoded_b = model.forward_chunk(&tokens_b[3..], &mut cache_b, device)?;
    for logits in [&full_a, &full_b, &decoded_a, &decoded_b] {
        logits.eval()?;
    }
    let full_a_bytes = full_a.to_bytes()?;
    let full_b_bytes = full_b.to_bytes()?;
    let decoded_a_bytes = decoded_a.to_bytes()?;
    let decoded_b_bytes = decoded_b.to_bytes()?;
    let max_abs_diff = |left: &[u8], right: &[u8]| {
        assert_eq!(left.len() % 4, 0);
        assert_eq!(left.len(), right.len());
        left.chunks_exact(4)
            .zip(right.chunks_exact(4))
            .map(|(a, b)| {
                let a = f32::from_le_bytes(a.try_into().expect("four bytes"));
                let b = f32::from_le_bytes(b.try_into().expect("four bytes"));
                (a - b).abs()
            })
            .fold(0.0_f32, f32::max)
    };
    assert!(max_abs_diff(&full_a_bytes, &decoded_a_bytes) <= 1e-3);
    assert!(max_abs_diff(&full_b_bytes, &decoded_b_bytes) <= 1e-3);
    assert_ne!(full_a_bytes, full_b_bytes);
    if let Some(export_dir) = std::env::var_os("QWEN4_REFERENCE_EXPORT_DIR") {
        let export_dir = std::path::PathBuf::from(export_dir);
        std::fs::create_dir_all(&export_dir).expect("create differential fixture directory");
        for name in [
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "ple.safetensors",
            "ple_reference.safetensors",
        ] {
            std::fs::copy(root.path().join(name), export_dir.join(name))
                .expect("copy synthetic checkpoint component");
        }
        std::fs::write(export_dir.join("rmlx_logits.bin"), &full_a_bytes)
            .expect("write rMLX logits for reference comparison");
        std::fs::write(export_dir.join("rmlx_taps.bin"), &target_tap_bytes)
            .expect("write rMLX Qwen4 target taps for reference comparison");
    }
    assert_eq!(cache_a.offset(), 4);
    assert_eq!(cache_b.offset(), 4);
    Ok(())
}

fn max_abs_logit_diff(
    a: &rmlx_mlx::Array,
    b: &rmlx_mlx::Array,
) -> rmlx_core::error::Result<(f32, usize, usize)> {
    let to_f32 = |x: &rmlx_mlx::Array| -> rmlx_core::error::Result<Vec<f32>> {
        let x = x.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
        x.eval()?;
        Ok(x.to_bytes()?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let (a, b) = (to_f32(a)?, to_f32(b)?);
    assert_eq!(a.len(), b.len(), "logit width mismatch");
    let top = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(0, |(i, _)| i)
    };
    let diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    Ok((diff, top(&a), top(&b)))
}

/// Real-checkpoint cache gate: cached (chunked prefill + per-token decode)
/// logits must match the uncached forward, and two interleaved requests must
/// not disturb each other. Reserved GPU window only.
#[test]
#[ignore = "loads the full Qwen4-35B-A3B checkpoint; run only in a reserved GPU window"]
fn real_checkpoint_cached_generation_matches_uncached_and_isolates_slots(
) -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let checkpoint = std::env::var_os("QWEN4_FULL_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_FULL_CHECKPOINT to the full text-only checkpoint directory");
    let atol: f32 = std::env::var("QWEN4_CACHE_ATOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.002);
    let model = load_from_path(&checkpoint)?;
    let device = rmlx_mlx::Device::Gpu;
    let kv = rmlx_kv_quant::KvQuant::None;
    // Distinct prompt per "agent"; the long one crosses the 2048-token QSA
    // budget so cached chunks hit the sparse kernel.
    let prompt = |start: u32, n: usize| -> Vec<u32> { (0..n as u32).map(|i| start + i).collect() };
    let prompt_a = prompt(3, 2600);
    let prompt_b = prompt(1000, 150);

    let uncached_a = model.forward_seq(&prompt_a, device)?;
    let uncached_b = model.forward_seq(&prompt_b, device)?;

    // Chunk plans: each runs the whole prompt through a fresh cache.
    let plans: [(&str, Vec<usize>); 3] = [
        ("single_chunk", vec![2600]),
        ("chunks_of_512", vec![512, 512, 512, 512, 512, 40]),
        ("big_then_short_tail", vec![2048, 549, 3]),
    ];
    for (name, plan) in &plans {
        let mut cache = model.new_cache(kv)?;
        let mut at = 0;
        let mut last = None;
        for &len in plan {
            last = Some(model.forward_chunk(&prompt_a[at..at + len], &mut cache, device)?);
            at += len;
        }
        let last = last.expect("plan");
        let (diff, got, want) = max_abs_logit_diff(&last, &uncached_a)?;
        println!("cache_plan={name} max_abs_diff_vs_uncached={diff} top1_cached={got} top1_uncached={want}");
        if let Some(dir) = std::env::var_os("QWEN4_CACHE_DUMP_DIR") {
            let f = last.astype(rmlx_mlx::Dtype::F32, device)?;
            f.eval()?;
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.bin")),
                f.to_bytes()?,
            )
            .map_err(|e| rmlx_core::error::Error::Model(e.to_string()))?;
        }
        assert_eq!(got, want, "{name}: cached top-1 differs from uncached");
        // Chunked prefill legitimately changes reduction geometry (the
        // reference shows the same drift), so only the single-chunk plan must
        // be bit-identical to uncached. Chunked plans are checked against the
        // reference's own chunked run by qwen4_reference_parity tooling.
        if plan.len() == 1 {
            assert!(
                diff <= atol,
                "{name}: cached/uncached logits differ by {diff} > {atol}"
            );
        }
    }

    // Two agents, interleaved by chunk, each decoding several tokens. Each
    // must match its own single-request reference run.
    let decode_steps = 6;
    // Chunk geometry changes bf16 reductions, so the solo baseline must use
    // the same chunk plan as the interleaved run.
    let run_alone = |tokens: &[u32], split: usize| -> rmlx_core::error::Result<Vec<u32>> {
        let mut cache = model.new_cache(kv)?;
        let _ = model.forward_chunk(&tokens[..split], &mut cache, device)?;
        let mut logits = model.forward_chunk(&tokens[split..], &mut cache, device)?;
        let mut out = Vec::new();
        for _ in 0..decode_steps {
            let (_, top, _) = max_abs_logit_diff(&logits, &logits)?;
            out.push(top as u32);
            logits = model.forward_chunk(&[top as u32], &mut cache, device)?;
        }
        Ok(out)
    };
    let alone_a = run_alone(&prompt_a, 1300)?;
    let alone_b = run_alone(&prompt_b, 75)?;

    let mut cache_a = model.new_cache(kv)?;
    let mut cache_b = model.new_cache(kv)?;
    // Interleave the two agents' prefill chunks; only the final chunk's logits matter.
    let _ = model.forward_chunk(&prompt_a[..1300], &mut cache_a, device)?;
    let _ = model.forward_chunk(&prompt_b[..75], &mut cache_b, device)?;
    let mut logits_a = model.forward_chunk(&prompt_a[1300..], &mut cache_a, device)?;
    let mut logits_b = model.forward_chunk(&prompt_b[75..], &mut cache_b, device)?;
    let (mut out_a, mut out_b) = (Vec::new(), Vec::new());
    for _ in 0..decode_steps {
        let (_, ta, _) = max_abs_logit_diff(&logits_a, &logits_a)?;
        let (_, tb, _) = max_abs_logit_diff(&logits_b, &logits_b)?;
        out_a.push(ta as u32);
        out_b.push(tb as u32);
        logits_a = model.forward_chunk(&[ta as u32], &mut cache_a, device)?;
        logits_b = model.forward_chunk(&[tb as u32], &mut cache_b, device)?;
    }
    println!("interleaved_a={out_a:?} alone_a={alone_a:?}");
    println!("interleaved_b={out_b:?} alone_b={alone_b:?}");
    assert_eq!(
        out_a, alone_a,
        "agent A drifted when interleaved with agent B"
    );
    assert_eq!(
        out_b, alone_b,
        "agent B drifted when interleaved with agent A"
    );
    let _ = (uncached_b, cache_a.offset(), cache_b.offset());
    Ok(())
}

/// Full-checkpoint parity gate. Intentionally ignored: loading this 35B
/// checkpoint consumes substantial unified memory and must only run in an
/// explicitly reserved, non-production GPU window.
#[test]
#[ignore = "loads the full Qwen4-35B-A3B checkpoint; run only in a reserved GPU window"]
fn real_checkpoint_exports_rmlx_logits_for_reference_comparison() -> rmlx_core::error::Result<()> {
    crate::init_mlx_test_stream();
    let checkpoint = std::env::var_os("QWEN4_FULL_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_FULL_CHECKPOINT to the full text-only checkpoint directory");
    let output = std::env::var_os("QWEN4_RMLX_LOGITS_PATH")
        .map(std::path::PathBuf::from)
        .expect("set QWEN4_RMLX_LOGITS_PATH to an output file outside the checkpoint");
    let tokens = std::env::var("QWEN4_PARITY_TOKENS")
        .unwrap_or_else(|_| "3,4,5,6".to_owned())
        .split(',')
        .map(|token| {
            token
                .parse::<u32>()
                .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))
        })
        .collect::<rmlx_core::error::Result<Vec<_>>>()?;
    let model = load_from_path(&checkpoint)?;
    if let Some(probe_dir) = std::env::var_os("QWEN4_RMLX_LAYER0_PROBES_DIR") {
        let probe_dir = std::path::PathBuf::from(probe_dir);
        std::fs::create_dir_all(&probe_dir)
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
        let probe_layer = std::env::var("QWEN4_PARITY_PROBE_LAYER")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?
            .unwrap_or(0);
        let (_, probes) =
            model.forward_seq_layer_probes(&tokens, probe_layer, rmlx_mlx::Device::Gpu)?;
        for (index, probe) in probes.into_iter().enumerate() {
            let shape = probe.shape();
            let dtype = probe.dtype();
            let probe = probe.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
            probe.eval()?;
            let path = probe_dir.join(format!("probe_{index}.bin"));
            std::fs::write(&path, probe.to_bytes()?)
                .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
            println!("layer_probe={index}, shape={shape:?}, dtype={dtype:?}");
        }
    }
    if let Some(embedding_path) = std::env::var_os("QWEN4_RMLX_EMBEDDINGS_PATH") {
        let embeddings = model.embed_tokens_for_parity(&tokens, rmlx_mlx::Device::Gpu)?;
        let embeddings = embeddings.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
        embeddings.eval()?;
        std::fs::write(embedding_path, embeddings.to_bytes()?)
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
    }
    if let Some(tap_path) = std::env::var_os("QWEN4_RMLX_TAPS_PATH") {
        let tap_layers = std::env::var("QWEN4_PARITY_TAP_LAYERS")
            .unwrap_or_else(|_| "0,1,3,10,20,39".to_owned())
            .split(',')
            .map(|layer| {
                layer
                    .parse::<usize>()
                    .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))
            })
            .collect::<rmlx_core::error::Result<Vec<_>>>()?;
        let (logits, taps) =
            model.forward_seq_with_hidden_taps(&tokens, &tap_layers, rmlx_mlx::Device::Gpu)?;
        let logits = logits.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
        let taps = taps.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
        logits.eval()?;
        taps.eval()?;
        std::fs::write(output, logits.to_bytes()?)
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
        std::fs::write(tap_path, taps.to_bytes()?)
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
    } else {
        let logits = model.forward_seq(&tokens, rmlx_mlx::Device::Gpu)?;
        let logits = logits.astype(rmlx_mlx::Dtype::F32, rmlx_mlx::Device::Gpu)?;
        logits.eval()?;
        std::fs::write(output, logits.to_bytes()?)
            .map_err(|error| rmlx_core::error::Error::Model(error.to_string()))?;
    }
    Ok(())
}
