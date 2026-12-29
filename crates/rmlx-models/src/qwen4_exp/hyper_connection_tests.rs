use super::hyper_connection::inject_streams;
use rmlx_core::error::Result;
use rmlx_mlx::{Array, Device};

#[test]
fn block_output_is_injected_independently_into_each_hc_stream() {
    crate::init_mlx_test_stream();
    let hyper = Array::from_f32_slice(&[1.0, 2.0, -1.0, 4.0], &[1, 2, 2]).expect("hyper");
    let output = Array::from_f32_slice(&[5.0, -2.0], &[1, 2, 1]).expect("output");
    let gates = Array::from_f32_slice(&[0.1, 0.2, 0.5, 0.25], &[1, 2, 2]).expect("gates");
    let actual = inject_streams(&hyper, &output, &gates, 2, 1, Device::Cpu).expect("inject");
    Array::eval(&actual).expect("eval");
    let bytes = actual.to_bytes().expect("bytes");
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("f32 bytes")))
        .collect();
    assert_eq!(values, [1.5, 3.0, -2.0, 3.5]);
}

#[test]
fn incompatible_hyper_connection_shapes_are_refused() {
    crate::init_mlx_test_stream();
    let hyper = Array::from_f32_slice(&[0.0; 3], &[1, 1, 3]).expect("hyper");
    let output = Array::from_f32_slice(&[1.0], &[1, 1, 1]).expect("output");
    let gates = Array::from_f32_slice(&[0.5, 0.5], &[1, 1, 2]).expect("gates");
    let err = inject_streams(&hyper, &output, &gates, 2, 1, Device::Cpu).unwrap_err();
    assert!(err.to_string().contains("incompatible injection shapes"));
}

#[test]
fn hyper_connection_matches_scalar_reference_for_two_streams() {
    use super::hyper_connection::HyperConnection;
    use crate::layers::Linear;

    crate::init_mlx_test_stream();
    let model = HyperConnection::with_inject(
        Array::from_f32_slice(&[0.0, 0.0], &[2]).expect("zero-centered norm weight"),
        Linear::Plain {
            weight: Array::from_f32_slice(&[1.0, 0.0], &[1, 2]).expect("down weight"),
        },
        Linear::Plain {
            weight: Array::from_f32_slice(&[0.0, 0.0], &[2, 1]).expect("up weight"),
        },
        Linear::Plain {
            weight: Array::from_f32_slice(&[1.0, 0.0, 0.0, 2.0], &[2, 2]).expect("inject weight"),
        },
        2,
        1,
        1,
        1e-6,
    );
    let hyper = Array::from_f32_slice(&[1.0, 3.0], &[1, 1, 2]).expect("hyper");
    let (mixed, inject) = model
        .forward(&hyper, Device::Cpu)
        .expect("hyper connection");
    let inject = inject.expect("layer mixer has injection output");
    Array::eval(&mixed).expect("eval mixed");
    Array::eval(&inject).expect("eval inject");
    let mixed_bytes = mixed.to_bytes().expect("mixed bytes");
    let inject_bytes = inject.to_bytes().expect("inject bytes");
    let mixed_value = f32::from_le_bytes(mixed_bytes[..4].try_into().expect("f32"));
    let inject_values: Vec<f32> = inject_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("f32 bytes")))
        .collect();

    // RMSNorm of either positive one-dimensional stream is approximately 1;
    // zero up-projection gives sigmoid(0) = 0.5 for each mixing weight.
    assert!((mixed_value - 0.5).abs() < 1e-5, "mixed={mixed_value}");
    // The independent projection has rows [1, 0] and [0, 2]. Each sees
    // a normalized stream value of one, then is divided by hc_count before
    // the 2*sigmoid gate.
    let expected = [
        2.0 / (1.0 + (-0.5_f32).exp()),
        2.0 / (1.0 + (-1.0_f32).exp()),
    ];
    for (actual, want) in inject_values.into_iter().zip(expected) {
        assert!((actual - want).abs() < 1e-5, "inject={actual}, want={want}");
    }
}

#[test]
fn final_hyper_connection_has_no_injection_output() {
    use super::hyper_connection::HyperConnection;
    use crate::layers::Linear;

    crate::init_mlx_test_stream();
    let final_mix = HyperConnection::final_mix(
        Array::from_f32_slice(&[0.0, 0.0], &[2]).expect("zero-centered norm weight"),
        Linear::Plain {
            weight: Array::from_f32_slice(&[1.0, 0.0], &[1, 2]).expect("down weight"),
        },
        Linear::Plain {
            weight: Array::from_f32_slice(&[0.0, 0.0], &[2, 1]).expect("up weight"),
        },
        2,
        1,
        1,
        1e-6,
    );
    let hyper = Array::from_f32_slice(&[1.0, 3.0], &[1, 1, 2]).expect("hyper");
    let (merged, inject) = final_mix.forward(&hyper, Device::Cpu).expect("final mixer");
    assert!(inject.is_none());
    Array::eval(&merged).expect("eval");
    let bytes = merged.to_bytes().expect("bytes");
    let actual = f32::from_le_bytes(bytes[..4].try_into().expect("f32"));
    assert!((actual - 0.5).abs() < 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU; compares fused Qwen4 decode mixer against the unfused reference path"]
fn compiled_decode_hyper_connection_is_bit_exact_on_metal() -> Result<()> {
    use super::hyper_connection::HyperConnection;
    use crate::layers::Linear;
    use rmlx_mlx::Dtype;

    crate::init_mlx_test_stream();
    let device = Device::Gpu;
    let model = HyperConnection::with_inject(
        Array::from_f32_slice(&[0.125, -0.25, 0.0, 0.5], &[4])?,
        Linear::Plain {
            weight: Array::from_f32_slice(
                &[1.0, 0.0, 0.25, -0.5, -0.25, 0.75, 0.5, 0.125],
                &[2, 4],
            )?,
        },
        Linear::Plain {
            weight: Array::from_f32_slice(&[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8], &[4, 2])?,
        },
        Linear::Plain {
            weight: Array::from_f32_slice(&[0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8], &[2, 4])?,
        },
        2,
        2,
        2,
        1e-6,
    );
    let hyper =
        Array::from_f32_slice(&[1.0, -2.0, 0.5, 3.0], &[1, 1, 4])?.astype(Dtype::Bf16, device)?;
    let (expected, expected_gate) =
        model.forward_with_probes(&hyper, device, Some(&mut Vec::new()))?;
    let (actual, actual_gate) = model.forward_decode_compiled(&hyper, 1, device)?;
    let expected_gate = expected_gate.expect("layer mixer gate");
    let actual_gate = actual_gate.expect("compiled layer mixer gate");
    expected.eval()?;
    expected_gate.eval()?;
    actual.eval()?;
    actual_gate.eval()?;
    assert_eq!(expected.to_bytes()?, actual.to_bytes()?);
    assert_eq!(expected_gate.to_bytes()?, actual_gate.to_bytes()?);
    Ok(())
}
