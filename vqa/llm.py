"""Thin wrapper around the Claude Messages API that records token usage and latency."""
import time
from dataclasses import dataclass, field

import anthropic

from . import config

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, u, seconds: float) -> None:
        self.calls += 1
        self.input_tokens += u.input_tokens
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
        self.output_tokens += u.output_tokens
        self.seconds += seconds

    def cost(self, model: str) -> float:
        p_in, p_out = config.PRICES.get(model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.cache_read * p_in * 0.1
                + self.cache_write * p_in * 1.25 + self.output_tokens * p_out) / 1e6

    def to_dict(self, model: str) -> dict:
        return {**self.__dict__, "seconds": round(self.seconds, 2), "cost_usd": round(self.cost(model), 5)}


@dataclass
class Claude:
    model: str = config.CLAUDE_MODEL
    effort: str = config.CLAUDE_EFFORT
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        self.client = anthropic.Anthropic(max_retries=4)

    def create(self, *, system: str, messages: list, tools: list, max_tokens: int = 8000):
        kwargs = dict(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages, tools=tools,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # the growing agent transcript is re-sent each step
        )
        t0 = time.perf_counter()
        if config.USE_FALLBACKS:
            response = self.client.beta.messages.create(
                betas=[FALLBACK_BETA], extra_body={"fallbacks": "default"}, **kwargs)
        else:
            response = self.client.messages.create(**kwargs)
        self.usage.add(response.usage, time.perf_counter() - t0)
        return response
