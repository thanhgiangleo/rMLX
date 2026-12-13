#!/usr/bin/env python3
"""No-network self-test for the paired Qwen4 A/B result comparator."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).with_name("qwen4_agent_compare.py")
spec = importlib.util.spec_from_file_location("qwen4_agent_compare", SCRIPT)
assert spec and spec.loader
compare_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_mod)


def arm(label: str, multiplier: float, second_text: str) -> dict:
    rows = []
    for agent in range(2):
        for turn in range(2):
            text = "same" if (agent, turn) != (1, 1) else second_text
            rows.append({
                "agent": agent,
                "turn": turn + 1,
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "ttft_s": 1.0 * multiplier,
                "latency_s": 2.0 * multiplier,
                "completion_tokens": 4,
                "prompt_tokens": 8,
            })
    return {
        "schema": "rmlx.qwen4_agent_load.v1",
        "label": label,
        "prompts_sha256": "p" * 64,
        "model": "test",
        "server_build": "same-build",
        "server_settings": label,
        "agents": 2,
        "turns_per_agent": 2,
        "temperature": 0.0,
        "seed": 7,
        "max_tokens": 16,
        "memory_poll_ms": 250,
        "failed_requests": 0,
        "aggregate_completion_tps": 10.0 / multiplier,
        "ttft_s": {"p50": multiplier, "p95": multiplier},
        "latency_s": {"p50": 2 * multiplier, "p95": 2 * multiplier},
        "phys_footprint_bytes": {"sampled_peak": int(100 * multiplier)},
        "requests": rows,
    }


def main() -> None:
    baseline = arm("plain", 1.0, "plain answer")
    variant = arm("candidate", 0.8, "different answer")
    result = compare_mod.compare(baseline, variant)
    assert result["matched_requests"] == 4
    assert result["exact_text_matches"] == 3
    assert result["latency_p50_s"]["variant_change_pct"] < 0
    assert result["sampled_peak_phys_footprint_bytes"]["variant_change_pct"] < 0
    bad = dict(variant, prompts_sha256="mismatch")
    try:
        compare_mod.compare(baseline, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("must refuse mismatched workload")
    print("qwen4_agent_compare self-test: PASS (pairing, deltas, mismatch refusal)")


if __name__ == "__main__":
    main()
