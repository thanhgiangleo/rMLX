#!/usr/bin/env python3
"""Compare rMLX's real-sidecar DFlash2 hidden block with z-lab's MLX reference.

The Rust opt-in test writes a float32 output after executing the cached local
RadixArk sidecar. This script independently runs the installed reference
implementation on the exact same deterministic BF16 block and conditioning
rows. It checks hidden states (before vocabulary logits / selector), not token
acceptance or target-model quality.

Run both commands serialized under `rmlx claim run` with the local HF cache:
  QWEN4_DFLASH2_CONFIG=.../config.json \\
  QWEN4_DFLASH2_RMLX_OUTPUT=/private/tmp/dflash2_rmlx.bin \\
    cargo test -p rmlx-models --lib \\
      speculative::dflash2::tests::local_qwen4_dflash2_drafter_weights_satisfy_native_loader_contract \\
      -- --ignored --test-threads=1
  HF_HOME=.../huggingface-cache python crates/rmlx-models/tests/dflash2_reference_parity.py \\
      /private/tmp/dflash2_rmlx.bin
"""

from __future__ import annotations

import argparse

import mlx.core as mx
import numpy as np
from dflash.model_mlx import load_draft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rmlx_output", type=str)
    parser.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--atol", type=float, default=3e-2)
    parser.add_argument(
        "--layer-prefix",
        help="prefix of optional rMLX trace files named PREFIX.layerN.bin",
    )
    parser.add_argument(
        "--selector-output",
        help="optional rMLX uint32 chain file produced by the real-sidecar selector",
    )
    args = parser.parse_args()

    # Match the selected Rust execution backend; comparing CPU with Metal can
    # expose backend-specific BF16 accumulation order rather than a port error.
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    model = load_draft(args.model)
    hidden = model.config.hidden_size
    targets = len(model.config.target_layer_ids)
    block_len = model.config.block_size
    context_len = 4
    if hidden != 2048 or targets != 5 or block_len != 8:
        raise SystemExit(
            f"unexpected sidecar geometry hidden={hidden}, targets={targets}, block={block_len}"
        )

    block_np = np.fromiter(
        (((i % 37) - 18) / 64.0 for i in range(block_len * hidden)),
        dtype=np.float32,
        count=block_len * hidden,
    ).reshape(1, block_len, hidden)
    taps_np = np.fromiter(
        (((i % 53) - 26) / 128.0 for i in range(context_len * targets * hidden)),
        dtype=np.float32,
        count=context_len * targets * hidden,
    ).reshape(1, context_len, targets * hidden)
    block = mx.array(block_np).astype(mx.bfloat16)
    target_hidden = mx.array(taps_np).astype(mx.bfloat16)
    h_ctx = model.hidden_norm(model.fc(target_hidden))
    caches = model.make_cache()
    drafted = block
    for index, (layer, cache) in enumerate(zip(model.layers, caches, strict=True)):
        drafted = layer(drafted, h_ctx, model.rope, cache)
        if args.layer_prefix:
            mx.eval(drafted)
            reference_layer = np.asarray(
                drafted.astype(mx.float32).tolist(), dtype=np.float32
            ).reshape(-1)
            rmlx_layer = np.fromfile(
                f"{args.layer_prefix}.layer{index}.bin", dtype="<f4"
            )
            if reference_layer.shape != rmlx_layer.shape:
                raise SystemExit(
                    f"layer {index} shape mismatch: reference={reference_layer.shape}, "
                    f"rMLX={rmlx_layer.shape}"
                )
            layer_diff = np.abs(reference_layer - rmlx_layer)
            print(
                f"layer={index}, max_abs_diff={float(layer_diff.max(initial=0.0))}, "
                f"rmse={float(np.sqrt(np.mean(np.square(layer_diff))))}, "
                f"reference_rms={float(np.sqrt(np.mean(np.square(reference_layer))))}, "
                f"rmlx_rms={float(np.sqrt(np.mean(np.square(rmlx_layer))))}"
            )
    drafted = model.norm(drafted).astype(mx.float32)
    mx.eval(drafted)
    reference = np.asarray(drafted.tolist(), dtype=np.float32).reshape(-1)
    rmlx = np.fromfile(args.rmlx_output, dtype="<f4")
    if reference.shape != rmlx.shape:
        raise SystemExit(f"shape mismatch: reference={reference.shape}, rMLX={rmlx.shape}")
    difference = np.abs(reference - rmlx)
    max_abs = float(difference.max(initial=0.0))
    rmse = float(np.sqrt(np.mean(np.square(difference))))
    exact = bool(np.array_equal(reference, rmlx))
    print(
        f"shape={reference.shape}, max_abs_diff={max_abs}, rmse={rmse}, "
        f"exact={exact}, atol={args.atol}"
    )
    if not np.isfinite(reference).all() or max_abs > args.atol:
        raise SystemExit(1)
    if args.selector_output:
        positions = block_len - 1
        hidden_rows = drafted[:, 1:, :]
        token = mx.arange(model.config.vocab_size, dtype=mx.int32)
        logits = mx.stack(
            [((token * 37 + position * 101) % model.config.vocab_size).astype(mx.float32)
             for position in range(positions)],
            axis=0,
        )[None, :, :]
        selected, _, _ = model.candidate_selector.select(
            hidden_rows, logits, mx.array([1234], dtype=mx.int32), 0.0
        )
        mx.eval(selected)
        reference_chain = np.asarray(selected.tolist(), dtype=np.uint32).reshape(-1)
        rmlx_chain = np.fromfile(args.selector_output, dtype="<u4")
        print(
            f"selector_chain={reference_chain.tolist()}, "
            f"rmlx_chain={rmlx_chain.tolist()}, "
            f"exact={np.array_equal(reference_chain, rmlx_chain)}"
        )
        if not np.array_equal(reference_chain, rmlx_chain):
            raise SystemExit("rMLX candidate selector differs from DFlash2 reference")


if __name__ == "__main__":
    main()
