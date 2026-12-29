#!/usr/bin/env python3
"""No-network protocol self-test for qwen4_agent_load.py."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

SCRIPT = Path(__file__).with_name("qwen4_agent_load.py")
spec = importlib.util.spec_from_file_location("qwen4_agent_load", SCRIPT)
assert spec and spec.loader
load = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load)


class FakeResponse:
    def __init__(self, lines: list[bytes]):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


def test_sse_reader() -> None:
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    ]
    lines = [b"event: message\n"]
    lines.extend(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    lines.append(b"data: [DONE]\n\n")
    load.urllib.request.urlopen = lambda *_args, **_kwargs: FakeResponse(lines)
    text, prompt_tokens, tokens, ttft, elapsed, _thought = load.post_stream(
        "http://example.invalid", {"stream": True}, 1
    )
    assert text == "hello" and prompt_tokens == 5 and tokens == 2 and 0 <= ttft <= elapsed


def test_multi_agent_turns() -> None:
    prompts_data = {"agents": [["a1", "a2"], ["b1", "b2"]]}
    requests: list[dict] = []
    lock = threading.Lock()

    def fake_post(_url, body, _timeout):
        with lock:
            requests.append(json.loads(json.dumps(body)))
            response_id = len(requests)
        return f"reply-{response_id}", 4, 3, 0.01, 0.02, ""

    load.post_stream = fake_post
    load.read_metrics = lambda _url, _stop, _interval, out: out.append(
        {"unix_s": 1.0, "bytes": 123456789}
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompts.json"
        path.write_text(json.dumps(prompts_data))
        result = load.run(SimpleNamespace(
            prompts=path,
            agents=2,
            base_url="http://localhost:8081",
            memory_poll_ms=10,
            timeout=5,
            model="test",
            server_build="test-build",
            server_settings="tiny fake server",
            label="selftest",
            temperature=0.0,
            enable_thinking=None,
            max_tokens=10,
            seed=7,
        ))
    assert result["completed_requests"] == 4 and result["failed_requests"] == 0
    assert result["completion_tokens"] == 12 and result["prompt_tokens"] == 16
    assert len(result["per_agent"]) == 2
    assert len(result["prompts_sha256"]) == 64
    assert result["phys_footprint_bytes"]["sampled_peak"] == 123456789
    assert len(requests) == 4
    second_turns = [req for req in requests if len(req["messages"]) == 3]
    assert len(second_turns) == 2
    assert all(req["messages"][-2]["role"] == "assistant" for req in second_turns)
    assert all(row["text"].startswith("reply-") for row in result["requests"])


def main() -> None:
    test_sse_reader()
    test_multi_agent_turns()
    print("qwen4_agent_load self-test: PASS (SSE, 2 agents x 2 history turns)")


if __name__ == "__main__":
    main()
