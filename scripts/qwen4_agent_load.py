#!/usr/bin/env python3
"""Concurrent, multi-turn OpenAI-compatible load driver for Qwen4 A/B runs.

Input JSON shape (use the same file for baseline and speculative arms):
  {"agents": [["agent 0 turn 1", "agent 0 turn 2"],
               ["agent 1 turn 1", "agent 1 turn 2"]]}

Each agent retains its own chat history. All agents start together and are
released in synchronized turn waves, making queueing under rMLX's serial GPU
scheduler repeatable. This measures server behavior; it does not score answer
quality. The emitted per-turn text/hash supports exact greedy A/B comparison or
external task evaluation. Peak process footprint is a sampled lower bound from
rMLX's Prometheus metric, when available.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * p + 0.5)))]


def read_metrics(url: str, stop: threading.Event, interval: float, samples: list[dict[str, Any]]) -> None:
    while not stop.is_set():
        now = time.time()
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                body = response.read().decode("utf-8", errors="replace")
            for line in body.splitlines():
                if line.startswith("rmlx_process_phys_footprint_bytes "):
                    value = float(line.split()[-1])
                    samples.append({"unix_s": now, "bytes": int(value)})
                    break
        except (OSError, ValueError):
            pass
        stop.wait(interval)


def post_stream(url: str, body: dict[str, Any], timeout: float) -> tuple[str, int | None, int | None, float, float, str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.perf_counter()
    first_token: float | None = None
    chunks: list[str] = []
    reasoning: list[str] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail[:1000]}") from error
    with response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            event = json.loads(data)
            usage = event.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(thought, str) and thought:
                # Thinking models stream their reasoning first; it is real
                # generated output, so it counts for TTFT and is hashed.
                if first_token is None:
                    first_token = time.perf_counter()
                reasoning.append(thought)
            if isinstance(content, str) and content:
                if first_token is None:
                    first_token = time.perf_counter()
                chunks.append(content)
    finished = time.perf_counter()
    return (
        "".join(chunks),
        prompt_tokens,
        completion_tokens,
        (first_token or finished) - started,
        finished - started,
        "".join(reasoning),
    )


def load_prompts(path: Path, agents: int) -> list[list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("agents") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or len(rows) < agents:
        raise ValueError(f"prompt file must contain at least {agents} agent turn arrays")
    selected = rows[:agents]
    if not selected or any(not isinstance(row, list) or not row for row in selected):
        raise ValueError("each agent must have a non-empty array of user turns")
    turns = len(selected[0])
    if any(len(row) != turns or any(not isinstance(text, str) or not text for text in row) for row in selected):
        raise ValueError("each agent must have the same number of non-empty string turns")
    return selected


def run(args: argparse.Namespace) -> dict[str, Any]:
    prompts = load_prompts(args.prompts, args.agents)
    barrier = threading.Barrier(args.agents)
    stop_sampler = threading.Event()
    memory: list[dict[str, Any]] = []
    sampler = threading.Thread(
        target=read_metrics,
        args=(args.base_url.rstrip("/") + "/metrics", stop_sampler, args.memory_poll_ms / 1000, memory),
        daemon=True,
    )
    sampler.start()
    wall_start = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    records_lock = threading.Lock()

    def agent(agent_id: int) -> None:
        messages: list[dict[str, str]] = []
        for turn, prompt in enumerate(prompts[agent_id], start=1):
            messages.append({"role": "user", "content": prompt})
            try:
                barrier.wait(timeout=args.timeout)
            except threading.BrokenBarrierError as error:
                with records_lock:
                    records.append({"agent": agent_id, "turn": turn, "error": f"barrier: {error}"})
                return
            body = {
                "model": args.model,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
            }
            if args.enable_thinking is not None:
                body["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking == "true"}
            try:
                text, prompt_tokens, completion_tokens, ttft, latency, thought = post_stream(
                    args.base_url.rstrip("/") + "/v1/chat/completions", body, args.timeout
                )
                messages.append({"role": "assistant", "content": text})
                record = {
                    "agent": agent_id,
                    "turn": turn,
                    "ttft_s": ttft,
                    "latency_s": latency,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "reasoning_sha256": hashlib.sha256(thought.encode("utf-8")).hexdigest(),
                    "reasoning": thought,
                }
            except Exception as error:  # preserve all agent failures in the artifact
                barrier.abort()
                record = {"agent": agent_id, "turn": turn, "error": str(error)}
                with records_lock:
                    records.append(record)
                return
            with records_lock:
                records.append(record)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.agents) as pool:
            futures = [pool.submit(agent, i) for i in range(args.agents)]
            for future in futures:
                future.result()
    finally:
        elapsed = time.perf_counter() - run_start
        stop_sampler.set()
        sampler.join(timeout=max(2, args.memory_poll_ms / 1000 + 1))

    valid = [row for row in records if "error" not in row]
    total_tokens = sum(row["completion_tokens"] or 0 for row in valid)
    latencies = [row["latency_s"] for row in valid]
    ttfts = [row["ttft_s"] for row in valid]
    per_agent = []
    for agent_id in range(args.agents):
        agent_rows = [row for row in valid if row["agent"] == agent_id]
        per_agent.append({
            "agent": agent_id,
            "completed_requests": len(agent_rows),
            "prompt_tokens": sum(row["prompt_tokens"] or 0 for row in agent_rows),
            "completion_tokens": sum(row["completion_tokens"] or 0 for row in agent_rows),
            "ttft_s_p50": percentile([row["ttft_s"] for row in agent_rows], 0.50),
            "latency_s_p50": percentile([row["latency_s"] for row in agent_rows], 0.50),
        })
    return {
        "schema": "rmlx.qwen4_agent_load.v1",
        "started_at": wall_start,
        "label": args.label,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "base_url": args.base_url,
        "model": args.model,
        "server_build": args.server_build,
        "server_settings": args.server_settings,
        "agents": args.agents,
        "turns_per_agent": len(prompts[0]),
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "memory_poll_ms": args.memory_poll_ms,
        "elapsed_s": elapsed,
        "completed_requests": len(valid),
        "failed_requests": len(records) - len(valid),
        "prompt_tokens": sum(row["prompt_tokens"] or 0 for row in valid),
        "completion_tokens": total_tokens,
        "aggregate_completion_tps": total_tokens / elapsed if elapsed else None,
        "per_agent": per_agent,
        "ttft_s": {"p50": percentile(ttfts, 0.50), "p95": percentile(ttfts, 0.95)},
        "latency_s": {"p50": percentile(latencies, 0.50), "p95": percentile(latencies, 0.95)},
        "phys_footprint_bytes": {
            "samples": memory,
            "sampled_peak": max((row["bytes"] for row in memory), default=None),
            "is_lower_bound": True,
        },
        "requests": sorted(records, key=lambda row: (row["agent"], row["turn"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="JSON file containing per-agent multi-turn prompts")
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True, help="for example plain, dflash2, or ple-cache-off")
    parser.add_argument("--server-build", required=True, help="same binary revision/digest for paired arms")
    parser.add_argument("--server-settings", required=True, help="exact arm flags, including drafter/KV/context settings")
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", choices=("true", "false"), default=None,
                        help="pass chat_template_kwargs.enable_thinking for comparable Qwen4 template behavior")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--memory-poll-ms", type=int, default=250)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.agents < 1 or args.max_tokens < 1 or args.timeout <= 0 or args.memory_poll_ms < 10:
        parser.error("agents/max-tokens must be positive, timeout > 0, and memory poll >= 10 ms")
    try:
        result = run(args)
    except Exception as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "requests"}, ensure_ascii=False, indent=2))
    return 1 if result["failed_requests"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
