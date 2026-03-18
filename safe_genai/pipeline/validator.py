from __future__ import annotations

from pydantic import BaseModel

from safe_genai.providers.base import BaseProvider
from safe_genai.result import Usage

_VALIDATOR_SYSTEM_TEMPLATE = """\
You are a requirements validator. Your ONLY job is to check whether the generated output is a genuine attempt to answer the user prompt — NOT whether the answer is factually correct.

You MUST check:
1. Does the output attempt to address the topic the user asked about?
2. Is it a genuine response, NOT an evasion such as "I couldn't find any information", "No data available", "I'm unable to help", or similar non-answers?
3. Are all required fields populated with meaningful content (not empty, null, or placeholder values)?

You MUST NOT check:
- Whether the facts in the output are correct or up to date
- Whether the output matches your own knowledge
- Formatting details like whitespace, newlines, or indentation in the JSON representation

Respond with a JSON object containing:
- "passed": true if the output is a genuine attempt to answer the prompt with all fields populated, false otherwise
- "feedback": a brief explanation of your decision
{extra}"""

_USER_MESSAGE_TEMPLATE = """\
## Original User Prompt
{user_prompt}

## Generated Output
{output}"""


class _ValidationResult(BaseModel):
    passed: bool
    feedback: str


class Validator:
    def __init__(
        self,
        provider: BaseProvider,
        model: str,
        additional_instructions: str | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._system_prompt = _VALIDATOR_SYSTEM_TEMPLATE.format(
            extra=f"\nAdditional instructions:\n{additional_instructions}"
            if additional_instructions
            else ""
        )

    def validate(self, formatted_output: BaseModel, user_prompt: str) -> tuple[_ValidationResult, Usage]:
        user_message = _USER_MESSAGE_TEMPLATE.format(
            user_prompt=user_prompt,
            output=formatted_output.model_dump_json(indent=2),
        )
        result, usage = self._provider.generate_structured(
            self._model,
            self._system_prompt,
            user_message,
            _ValidationResult,
        )
        return result, usage  # type: ignore[return-value]

    async def avalidate(self, formatted_output: BaseModel, user_prompt: str) -> tuple[_ValidationResult, Usage]:
        user_message = _USER_MESSAGE_TEMPLATE.format(
            user_prompt=user_prompt,
            output=formatted_output.model_dump_json(indent=2),
        )
        result, usage = await self._provider.agenerate_structured(
            self._model,
            self._system_prompt,
            user_message,
            _ValidationResult,
        )
        return result, usage  # type: ignore[return-value]
