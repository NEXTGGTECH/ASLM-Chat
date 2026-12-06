# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import math
import time
from typing import Any


# Measurements from the model calls that produce a single assistant response.
class GenerationMetrics:
    # Keep one record per inference round so repeated usage updates never add to the total.
    def __init__(self) -> None:
        self.rounds: list[InferenceRound] = []
        self.request_stream_usage = True

    # Summarize metrics reported for the whole turn, omitting totals with unknown contributions.
    def snapshot(self) -> dict[str, int | float | str]:
        if not self.rounds:
            return {}

        result: dict[str, int | float | str] = {}
        for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            if all(key in round_.usage for round_ in self.rounds):
                result[key] = sum(round_.usage[key] for round_ in self.rounds)

        if len(self.rounds) == 1 and self.rounds[0].tokens_per_second:
            result["tokens_per_second"] = self.rounds[0].tokens_per_second
        elif "output_tokens" in result:
            durations = [round_.decode_duration() for round_ in self.rounds]
            if all(durations):
                result["tokens_per_second"] = result["output_tokens"] / sum(durations)

        for round_ in self.rounds:
            timing = round_.ttft()
            if timing is not None:
                seconds, source = timing
                result.update(ttft_ms=round(seconds * 1000), ttft_source=source)
                break
        return result


# Counters and timings for one inference round, independent of tool execution and the chat queue.
class InferenceRound:
    # Start measuring at the request boundary and register the round with its answer if requested.
    def __init__(self, metrics: GenerationMetrics | None, *, stream: bool = True) -> None:
        self.usage: dict[str, int] = {}
        self.decode_seconds = 0.0
        self.tokens_per_second = 0.0
        self.engine_ttft: float | None = None
        self.observed_ttft: float | None = None
        self._started_at = time.perf_counter() if metrics is not None and stream else None
        if metrics is not None:
            metrics.rounds.append(self)

    # Time the first generated fragment even when the stream is later interrupted.
    def observe_output(self) -> None:
        if self._started_at is not None and self.observed_ttft is None:
            self.observed_ttft = time.perf_counter() - self._started_at

    # Keep the latest counters from this round and derive a total when input and output are complete.
    def record_tokens(
        self, *, input_tokens=None, output_tokens=None, reasoning_tokens=None, total_tokens=None,
        derive_total: bool = True,
    ) -> None:
        for key, value in (
            ("input_tokens", input_tokens), ("output_tokens", output_tokens),
            ("reasoning_tokens", reasoning_tokens), ("total_tokens", total_tokens),
        ):
            if type(value) is int and value >= 0:
                self.usage[key] = value
        if derive_total and total_tokens is None and {"input_tokens", "output_tokens"} <= self.usage.keys():
            self.usage["total_tokens"] = self.usage["input_tokens"] + self.usage["output_tokens"]

    # Keep engine-side durations when reported and reject absent or invalid timing values.
    def record_timings(self, *, decode_seconds=None, ttft_seconds=None, tokens_per_second=None) -> None:
        if type(decode_seconds) in (float, int) and math.isfinite(decode_seconds) and decode_seconds > 0:
            self.decode_seconds = decode_seconds
        if type(ttft_seconds) in (float, int) and math.isfinite(ttft_seconds) and ttft_seconds >= 0:
            self.engine_ttft = ttft_seconds
        if type(tokens_per_second) in (float, int) and math.isfinite(tokens_per_second) and tokens_per_second > 0:
            self.tokens_per_second = tokens_per_second

    # Recover the decode duration from an engine-reported rate for a weighted multi-round average.
    def decode_duration(self) -> float:
        if self.decode_seconds:
            return self.decode_seconds
        if self.tokens_per_second:
            return self.usage.get("output_tokens", 0) / self.tokens_per_second
        return 0.0

    # Prefer the engine's first-token timing over the inference client's measurement.
    def ttft(self) -> tuple[float, str] | None:
        if self.engine_ttft is not None:
            return self.engine_ttft, "engine"
        if self.observed_ttft is not None:
            return self.observed_ttft, "aslm"
        return None

    # Read token usage from an OpenAI-compatible response, including usage-only packets.
    def record_openai_usage(self, usage: Any) -> None:
        if usage is None:
            return

        # Read both the SDK's models and dictionary responses through the same fields.
        def field(payload, key):
            return payload.get(key) if isinstance(payload, dict) else getattr(payload, key, None)

        details = field(usage, "completion_tokens_details")
        self.record_tokens(
            input_tokens=field(usage, "prompt_tokens"),
            output_tokens=field(usage, "completion_tokens"),
            reasoning_tokens=field(details, "reasoning_tokens"),
            total_tokens=field(usage, "total_tokens"),
        )
