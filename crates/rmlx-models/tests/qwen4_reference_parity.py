#!/usr/bin/env python3
"""Compare the exported tiny rMLX Qwen4 fixture against mlx_vlm's Qwen4 reference.

Run with the evaluation venv that provides mlx_vlm:
  python crates/rmlx-models/tests/qwen4_reference_parity.py /private/tmp/qwen4_reference_export
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.utils import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[3, 4, 5, 6])
    parser.add_argument(
        "--tap-layers",
        type=int,
        nargs="+",
        default=[0, 1],
        help="ordered Qwen4 layer IDs to compare when rmlx_taps.bin is present",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-3,
        help="maximum absolute logit difference (default: 0.002)",
    )
    parser.add_argument(
        "--rmlx-logits",
        type=Path,
        help="path to rMLX float32 output; defaults to fixture/rmlx_logits.bin",
    )
    parser.add_argument("--rmlx-taps", type=Path, help="optional rMLX float32 hidden-tap output")
    parser.add_argument("--save-reference-logits", type=Path, help="optional reference-logit export")
    parser.add_argument("--save-reference-taps", type=Path, help="optional reference hidden-tap export")
    parser.add_argument("--rmlx-embeddings", type=Path, help="optional rMLX embedding export")
    parser.add_argument("--save-reference-embeddings", type=Path, help="optional reference embedding export")
    args = parser.parse_args()

    # rMLX's test fixture stores PLE in its supported affine-Q4 triplet
    # (packed U32 weight + BF16 scale/bias rows). The reference model expects
    # dense embeddings, so use the exact equivalent BF16 dense table exported
    # by the Rust fixture instead of asking mlx_vlm to reinterpret Q4 tensors.
    reference_dir = args.fixture
    reference_tmp = None
    dense_ple = args.fixture / "ple_reference.safetensors"
    if dense_ple.exists():
        reference_tmp = tempfile.TemporaryDirectory(prefix="qwen4-ple-reference-")
        reference_dir = Path(reference_tmp.name)
        for filename in ("config.json", "model.safetensors"):
            shutil.copy2(args.fixture / filename, reference_dir / filename)
        shutil.copy2(dense_ple, reference_dir / "ple_reference.safetensors")
        index_path = args.fixture / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        ple_weight_keys = [
            key
            for key in weight_map
            if ".ple.ple_embedding.ngram_embedding.shards." in key
            and key.endswith(".weight")
        ]
        if not ple_weight_keys:
            raise SystemExit("dense PLE fixture exists but index has no PLE weight")
        for key in list(weight_map):
            if ".ple.ple_embedding.ngram_embedding.shards." in key:
                del weight_map[key]
        for key in ple_weight_keys:
            weight_map[key] = "ple_reference.safetensors"
        (reference_dir / "model.safetensors.index.json").write_text(
            json.dumps(index)
        )

    model = load_model(reference_dir, lazy=False, strict=False)
    token_ids = mx.array([args.tokens], dtype=mx.uint32)
    if args.save_reference_embeddings:
        embeddings = model.language_model.model.embed_tokens(token_ids)
        mx.eval(embeddings)
        reference_embeddings = np.asarray(
            embeddings.astype(mx.float32).tolist(), dtype=np.float32
        )
        args.save_reference_embeddings.write_bytes(
            reference_embeddings.astype("<f4").tobytes()
        )
        if args.rmlx_embeddings:
            rmlx_embeddings = np.frombuffer(
                args.rmlx_embeddings.read_bytes(), dtype="<f4"
            ).reshape(reference_embeddings.shape)
            embedding_diff = np.abs(reference_embeddings - rmlx_embeddings)
            print(
                f"embedding_shape={reference_embeddings.shape}, "
                f"max_abs_diff={float(embedding_diff.max(initial=0.0))}, "
                f"rmse={float(np.sqrt(np.mean(np.square(embedding_diff))))}"
            )
    compare_taps = args.rmlx_taps is not None
    if compare_taps:
        output = model.language_model(
            token_ids, cache=None, capture_layer_ids=args.tap_layers
        )
        logits = output.logits
        if output.hidden_states is None or len(output.hidden_states) != len(args.tap_layers):
            raise SystemExit(
                f"reference returned {0 if output.hidden_states is None else len(output.hidden_states)} "
                f"hidden taps for {len(args.tap_layers)} requested layers"
            )
        reference_taps = mx.concatenate(output.hidden_states, axis=-1)
        mx.eval(logits, reference_taps)
    else:
        output = model.language_model(token_ids, cache=None)
        logits = output.logits
        mx.eval(logits)
    if reference_tmp is not None:
        reference_tmp.cleanup()
    reference = np.asarray(
        logits[0, -1:, :].astype(mx.float32).tolist(), dtype=np.float32
    ).reshape(-1)
    if args.save_reference_logits:
        args.save_reference_logits.write_bytes(reference.astype("<f4").tobytes())

    rmlx = np.frombuffer(
        (args.rmlx_logits or (args.fixture / "rmlx_logits.bin")).read_bytes(),
        dtype="<f4",
    )
    if reference.shape != rmlx.shape:
        raise SystemExit(
            f"shape mismatch: mlx_vlm={reference.shape}, rMLX={rmlx.shape}"
        )
    difference = np.abs(reference - rmlx)
    max_abs = float(difference.max(initial=0.0))
    exact = bool(np.array_equal(reference, rmlx))
    same_greedy_token = int(reference.argmax()) == int(rmlx.argmax())
    rmse = float(np.sqrt(np.mean(np.square(reference - rmlx))))
    print(
        f"shape={reference.shape}, max_abs_diff={max_abs}, rmse={rmse}, exact={exact}, "
        f"same_greedy_token={same_greedy_token}, "
        f"reference_top1={int(reference.argmax())}, rmlx_top1={int(rmlx.argmax())}, atol={args.atol}"
    )
    logits_pass = max_abs <= args.atol and same_greedy_token
    taps_pass = True
    if compare_taps:
        reference_taps_np = np.asarray(
            reference_taps.astype(mx.float32).tolist(), dtype=np.float32
        )
        if args.save_reference_taps:
            args.save_reference_taps.write_bytes(
                reference_taps_np.astype("<f4").tobytes()
            )
        rmlx_taps = np.frombuffer(args.rmlx_taps.read_bytes(), dtype="<f4").reshape(
            reference_taps_np.shape
        )
        tap_diff = np.abs(reference_taps_np - rmlx_taps)
        tap_max_abs = float(tap_diff.max(initial=0.0))
        hidden_size = int(model.config.text_config.hidden_size)
        print(
            f"tap_shape={reference_taps_np.shape}, tap_max_abs_diff={tap_max_abs}, "
            f"tap_atol={args.atol}"
        )
        if reference_taps_np.shape[-1] != hidden_size * len(args.tap_layers):
            raise SystemExit(
                f"tap width {reference_taps_np.shape[-1]} does not equal "
                f"hidden_size {hidden_size} x tap_count {len(args.tap_layers)}"
            )
        for index, layer_id in enumerate(args.tap_layers):
            start = index * hidden_size
            end = start + hidden_size
            layer_diff = np.abs(reference_taps_np[..., start:end] - rmlx_taps[..., start:end])
            print(
                f"tap_layer={layer_id}, max_abs_diff={float(layer_diff.max(initial=0.0))}, "
                f"rmse={float(np.sqrt(np.mean(np.square(layer_diff))))}"
            )
        taps_pass = tap_max_abs <= args.atol
    if not logits_pass or not taps_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
