"""Shared synchronous model contract. No robot commands or task-specific policy."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
from pathlib import Path
from threading import TIMEOUT_MAX
from typing import Any, Protocol

JsonObject = dict[str, Any]


class ModelError(RuntimeError):
    """A model request failed. No decision is available for execution."""


class ModelTimeout(ModelError):
    """The deadline expired. The remote outcome may be unknown."""


class ModelConnectionError(ModelError):
    """The connection could not be established or was lost."""


class ModelSessionError(ModelError):
    """The requested session is unknown, closed or busy."""


class InvalidModelOutput(ModelError):
    """The reply is not one valid JSON object matching the supplied schema."""


class ModelProvider(Protocol):
    def create_session(self) -> str: ...

    def resume_session(self, session_id: str) -> str: ...

    def request(
        self, session_id: str, prompt: str, images: Sequence[Path] = (),
        output_schema: JsonObject | None = None, *, timeout_s: float = 60.0,
    ) -> JsonObject: ...

    def close_session(self, session_id: str) -> None: ...


def _unique_object(pairs: list[tuple[str, Any]]) -> JsonObject:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


@contextmanager
def model_session(provider: ModelProvider, session_id: str | None = None) -> Iterator[str]:
    """Open a new or saved conversation and detach even when a module fails."""
    active = provider.create_session() if session_id is None else provider.resume_session(session_id)
    try:
        yield active
    finally:
        provider.close_session(active)


def prepare_request(
    prompt: str, images: Sequence[Path], schema: JsonObject | None, timeout_s: float,
) -> tuple[tuple[Path, ...], Callable[[str], JsonObject]]:
    """Validate caller inputs before sending anything or consuming a mock reply."""
    if not prompt.strip():
        raise ValueError("Expected a non-empty prompt")
    if not 0 < timeout_s <= TIMEOUT_MAX:
        raise ValueError("Expected a positive finite timeout within the platform limit")
    paths = tuple(path.resolve(strict=True) for path in images)
    if any(not path.is_file() for path in paths):
        raise ValueError("Expected local image files")

    validator = None
    if schema is not None:
        try:
            from jsonschema import Draft202012Validator, SchemaError
            from referencing import Registry
            from referencing.exceptions import Unresolvable
        except ImportError as exc:
            raise ModelError("Install controller/models/requirements.txt for JSON Schema") from exc
        json.dumps(schema, allow_nan=False)
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError(f"Invalid output schema: {exc.message}") from exc
        # An empty registry allows local references without fetching network resources.
        validator = Draft202012Validator(schema, registry=Registry())

    def parse(text: str) -> JsonObject:
        try:
            value = json.loads(text, object_pairs_hook=_unique_object)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            json.dumps(value, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise InvalidModelOutput("Expected one JSON object with finite numbers") from exc
        if validator is not None:
            try:
                error = next(validator.iter_errors(value), None)
            except Unresolvable as exc:
                raise ValueError("Unresolved output schema reference") from exc
            if error is not None:
                raise InvalidModelOutput(f"Output violates {error.validator} at {error.json_path}")
        return value

    return paths, parse
