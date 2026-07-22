from __future__ import annotations

import os

from pydantic import BaseModel

from safe_genai.exceptions import SafeGenAIGenerationError
from safe_genai.providers.base import BaseProvider
from safe_genai.result import GenerationResult, Usage


def _extract_usage(response: object) -> Usage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return Usage()
    thinking = getattr(meta, "thoughts_token_count", 0) or 0
    candidates = getattr(meta, "candidates_token_count", 0) or 0
    return Usage(
        input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
        output_tokens=candidates + thinking,
        thinking_tokens=thinking,
    )


def _stringify_reason(value: object) -> str | None:
    """Render a finish_reason / block_reason enum-or-str into a plain string."""
    if value is None:
        return None
    name = getattr(value, "name", None)
    if name:
        return str(name)
    text = str(value)
    return text or None


def _raise_if_empty(response: object) -> None:
    """Raise SafeGenAIGenerationError if the response has no usable text.

    Inspects finish_reason and prompt_feedback so the caller can see *why*
    the model produced nothing (safety block, MAX_TOKENS, recitation, ...).
    """
    if getattr(response, "text", None):
        return

    finish_reason: str | None = None
    safety_ratings = None
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        first = candidates[0]
        finish_reason = _stringify_reason(getattr(first, "finish_reason", None))
        safety_ratings = getattr(first, "safety_ratings", None)

    block_reason: str | None = None
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None:
        block_reason = _stringify_reason(getattr(prompt_feedback, "block_reason", None))
        if safety_ratings is None:
            safety_ratings = getattr(prompt_feedback, "safety_ratings", None)

    raise SafeGenAIGenerationError(
        finish_reason=finish_reason,
        block_reason=block_reason,
        safety_ratings=safety_ratings,
        raw_response=response,
    )


class GoogleGenAIProvider(BaseProvider):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        vertexai: bool = False,
        vertex_project: str | None = None,
        vertex_location: str = "us-central1",
        labels: dict[str, str] | None = None,
    ) -> None:
        try:
            import google.genai as genai
            import google.genai.types as genai_types
        except ImportError as e:
            raise ImportError("google-genai package is required: pip install google-genai") from e

        if vertexai:
            resolved_project = vertex_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not resolved_project:
                raise ValueError(
                    "vertex_project is required for Vertex AI. "
                    "Pass it explicitly or set the GOOGLE_CLOUD_PROJECT environment variable."
                )
            self._client = genai.Client(
                vertexai=True,
                project=resolved_project,
                location=vertex_location,
            )
        else:
            resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
            if not resolved_key:
                raise ValueError(
                    "GEMINI_API_KEY environment variable is not set and no api_key was provided. "
                    "If you want to use Vertex AI with gcloud ADC, set vertexai=True."
                )
            self._client = genai.Client(api_key=resolved_key)

        self._genai = genai
        self._genai_types = genai_types
        self._labels = labels

    def generate_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        enable_grounding: bool = False,
    ) -> GenerationResult:
        config = self._build_text_config(system_prompt, enable_grounding)
        response = self._client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        _raise_if_empty(response)
        return GenerationResult(
            text=response.text,
            raw_response=response,
            usage=_extract_usage(response),
        )

    def generate_structured(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> tuple[BaseModel, Usage]:
        config = self._build_structured_config(system_prompt, output_schema)
        response = self._client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        return output_schema.model_validate_json(response.text), _extract_usage(response)

    async def agenerate_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        enable_grounding: bool = False,
    ) -> GenerationResult:
        config = self._build_text_config(system_prompt, enable_grounding)
        response = await self._client.aio.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        _raise_if_empty(response)
        return GenerationResult(
            text=response.text,
            raw_response=response,
            usage=_extract_usage(response),
        )

    async def agenerate_structured(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> tuple[BaseModel, Usage]:
        config = self._build_structured_config(system_prompt, output_schema)
        response = await self._client.aio.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        return output_schema.model_validate_json(response.text), _extract_usage(response)

    def _build_text_config(self, system_prompt: str, enable_grounding: bool) -> object:
        tools = (
            [self._genai_types.Tool(google_search=self._genai_types.GoogleSearch())]
            if enable_grounding
            else None
        )
        return self._genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools,
            labels=self._labels,
        )

    def _build_structured_config(
        self, system_prompt: str, output_schema: type[BaseModel]
    ) -> object:
        return self._genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=output_schema,
            labels=self._labels,
        )
