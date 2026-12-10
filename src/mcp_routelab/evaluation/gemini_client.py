"""A small Gemini client that returns schema-validated output, retrying transient errors."""

import importlib
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from mcp_routelab.errors import GenerationError, MissingDependencyError
from mcp_routelab.retry import call_with_retries

RETRYABLE_CODES = {429, 500, 502, 503, 504}

M = TypeVar("M", bound=BaseModel)


class StructuredClient(Protocol):
    """Anything that can answer a prompt with an object of the requested schema."""

    def generate(self, prompt: str, schema: type[M]) -> M: ...


def is_retryable(exc: Exception) -> bool:
    return getattr(exc, "code", None) in RETRYABLE_CODES


class GeminiJsonClient:
    def __init__(
        self, api_key: str, model: str, max_attempts: int = 6, base_delay: float = 5.0
    ) -> None:
        try:
            genai = importlib.import_module("google.genai")
            self._types = importlib.import_module("google.genai.types")
        except ImportError as exc:
            raise MissingDependencyError(
                'Query generation needs the optional extra: pip install "mcp-routelab[datagen]"'
            ) from exc
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._max_attempts = max_attempts
        self._base_delay = base_delay

    def generate(self, prompt: str, schema: type[M]) -> M:
        config = self._types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = call_with_retries(
            lambda: self._client.models.generate_content(
                model=self._model, contents=prompt, config=config
            ),
            is_retryable=is_retryable,
            max_attempts=self._max_attempts,
            base_delay=self._base_delay,
        )
        parsed = response.parsed
        if isinstance(parsed, schema):
            return parsed
        try:
            return schema.model_validate_json(response.text or "")
        except ValidationError as exc:
            raise GenerationError("Unusable model output") from exc
