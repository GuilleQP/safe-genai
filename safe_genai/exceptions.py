from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class SafeGenAIError(Exception):
    """Base exception for all safe-genai errors."""


class SafeGenAIValidationError(SafeGenAIError):
    """Raised when the validator never passes within max_retries + 1 attempts."""

    def __init__(self, output: BaseModel, feedback: str, attempts: int, raw_response: Any) -> None:
        self.output = output
        self.feedback = feedback
        self.attempts = attempts
        self.raw_response = raw_response
        super().__init__(f"Validation failed after {attempts} attempt(s). Feedback: {feedback}")


class SafeGenAIFormatterError(SafeGenAIError):
    """Raised when the formatter LLM cannot coerce output into the target schema."""

    def __init__(self, raw_response: str, schema_name: str, cause: Exception) -> None:
        self.raw_response = raw_response
        self.schema_name = schema_name
        self.cause = cause
        super().__init__(f"Formatter failed to coerce output into schema '{schema_name}': {cause}")


class SafeGenAIGenerationError(SafeGenAIError):
    """Raised when the generator step produces no usable text.

    Typically happens when a response is blocked by safety filters, hits
    MAX_TOKENS before emitting any output, or is blocked for recitation.
    """

    def __init__(
        self,
        *,
        finish_reason: str | None = None,
        block_reason: str | None = None,
        safety_ratings: Any = None,
        raw_response: Any = None,
    ) -> None:
        self.finish_reason = finish_reason
        self.block_reason = block_reason
        self.safety_ratings = safety_ratings
        self.raw_response = raw_response
        details = []
        if finish_reason:
            details.append(f"finish_reason={finish_reason}")
        if block_reason:
            details.append(f"block_reason={block_reason}")
        suffix = f" ({', '.join(details)})" if details else ""
        super().__init__(f"Generator returned no text{suffix}")


class SafeGenAIProviderError(SafeGenAIError):
    """Wraps SDK/transport errors from the underlying provider."""

    def __init__(self, provider_name: str, cause: Exception) -> None:
        self.provider_name = provider_name
        self.cause = cause
        super().__init__(f"Provider '{provider_name}' raised an error: {cause}")
