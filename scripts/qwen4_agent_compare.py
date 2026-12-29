#!/usr/bin/env python3
"""Validate and compare two qwen4_agent_load.py result files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

MATCH_FIELDS = (
    "prompts_sha256",
    "model",
    "server_build",
    "agents",
    "turns_per_agent",
    "temperature",
    "enable_thinking",
    "seed",
    "max_tokens",
    "memory_poll_ms",
)


def request_map(result: dict[str, Any], label: str) -> dict[tuple[int, int], dict[str, Any]]:
    rows = result.get("requests")
    if not isinstance(rows, list):
        raise ValueError(f"{label}: missing requests array")
    mapped: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or "error" in row:
            continue
        key = (row.get("agent"), row.get("turn"))
        if not all(isinstance(value, int) and value >= 0 for value in key):
            raise ValueError(f"{label}: malformed agent/turn key {key!r}")
        if key in mapped:
            raise ValueError(f"{label}: duplicate agent/turn {key}")
        text = row.get("text")
        digest = row.get("text_sha256")
        if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != digest:
            raise ValueError(f"{label}: missing text or corrupt text hash for {key}")
        mapped[key] = row
    return mapped


def ratio_change(base: float | int | None, variant: float | int | None) -> float | None:
    if not isinstance(base, (float, int)) or not isinstance(variant, (float, int)) or base == 0:
        return None
    return (variant / base - 1.0) * 100.0


def compare(base: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    if base.get("schema") != "rmlx.qwen4_agent_load.v1" or variant.get("schema") != "rmlx.qwen4_agent_load.v1":
        raise ValueError("both files must use schema rmlx.qwen4_agent_load.v1")
    mismatches = {
        field: {"baseline": base.get(field), "variant": variant.get(field)}
        for field in MATCH_FIELDS
        if base.get(field) != variant.get(field)
    }
    if mismatches:
        raise ValueError(f"A/B workload/config mismatch: {json.dumps(mismatches, sort_keys=True)}")
    if base.get("failed_requests") or variant.get("failed_requests"):
        raise ValueError("refusing paired comparison when either run has failed requests")
    expected = int(base["agents"]) * int(base["turns_per_agent"])
    base_rows = request_map(base, "baseline")
    variant_rows = request_map(variant, "variant")
    if len(base_rows) != expected or len(variant_rows) != expected:
        raise ValueError(f"each arm must contain all {expected} successful agent/turn records")
    if base_rows.keys() != variant_rows.keys():
        raise ValueError("baseline and variant have different successful agent/turn sets")

    pairs = []
    for key in sorted(base_rows):
        left, right = base_rows[key], variant_rows[key]
        same = left["text_sha256"] == right["text_sha256"] and left.get("reasoning_sha256") == right.get("reasoning_sha256")
        pairs.append({
            "agent": key[0],
            "turn": key[1],
            "exact_text_match": same,
            "baseline_ttft_s": left.get("ttft_s"),
            "variant_ttft_s": right.get("ttft_s"),
            "baseline_latency_s": left.get("latency_s"),
            "variant_latency_s": right.get("latency_s"),
            "baseline_completion_tokens": left.get("completion_tokens"),
            "variant_completion_tokens": right.get("completion_tokens"),
            "baseline_text": left["text"],
            "variant_text": right["text"],
        })
    exact = sum(pair["exact_text_match"] for pair in pairs)
    base_mem = (base.get("phys_footprint_bytes") or {}).get("sampled_peak")
    variant_mem = (variant.get("phys_footprint_bytes") or {}).get("sampled_peak")
    return {
        "schema": "rmlx.qwen4_agent_compare.v1",
        "baseline_label": base.get("label"),
        "variant_label": variant.get("label"),
        "server_build": base.get("server_build"),
        "baseline_server_settings": base.get("server_settings"),
        "variant_server_settings": variant.get("server_settings"),
        "matched_requests": len(pairs),
        "exact_text_matches": exact,
        "exact_text_match_fraction": exact / len(pairs) if pairs else None,
        "aggregate_completion_tps": {
            "baseline": base.get("aggregate_completion_tps"),
            "variant": variant.get("aggregate_completion_tps"),
            "variant_change_pct": ratio_change(
                base.get("aggregate_completion_tps"), variant.get("aggregate_completion_tps")
            ),
        },
        "ttft_p50_s": {
            "baseline": (base.get("ttft_s") or {}).get("p50"),
            "variant": (variant.get("ttft_s") or {}).get("p50"),
            "variant_change_pct": ratio_change(
                (base.get("ttft_s") or {}).get("p50"), (variant.get("ttft_s") or {}).get("p50")
            ),
        },
        "latency_p50_s": {
            "baseline": (base.get("latency_s") or {}).get("p50"),
            "variant": (variant.get("latency_s") or {}).get("p50"),
            "variant_change_pct": ratio_change(
                (base.get("latency_s") or {}).get("p50"), (variant.get("latency_s") or {}).get("p50")
            ),
        },
        "sampled_peak_phys_footprint_bytes": {
            "baseline": base_mem,
            "variant": variant_mem,
            "variant_change_pct": ratio_change(base_mem, variant_mem),
            "is_lower_bound": True,
        },
        "warnings": [
            "Text hashes measure exact output equality, not semantic quality.",
            "Sampled physical-footprint peaks are lower bounds and are comparable only at the same polling interval.",
            "This report does not correct for thermal/order effects; repeat and alternate arm order.",
        ],
        "requests": pairs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.baseline.read_text(encoding="utf-8")),
            json.loads(args.variant.read_text(encoding="utf-8")),
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
