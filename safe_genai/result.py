from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.thinking_tokens + other.thinking_tokens,
        )


@dataclass
class GenerationResult:
    text: str  # extracted text from the provider response
    raw_response: Any  # full provider response object (e.g. google.genai GenerateContentResponse)
    usage: Usage


@dataclass
class AgentUsage:
    generator: Usage
    formatter: Usage
    validator: Usage

    @property
    def total(self) -> Usage:
        return self.generator + self.formatter + self.validator


@dataclass
class AgentResult(Generic[T]):
    output: T  # validated Pydantic model instance
    raw_response: Any  # raw provider response object (e.g. google.genai GenerateContentResponse)
    validation_feedback: str  # validator's feedback on the passing run
    attempts: int  # pipeline runs used (1 = succeeded first try)
    usage: AgentUsage  # token usage broken down by pipeline step
