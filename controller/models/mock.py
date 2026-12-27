"""Scripted model replies for offline module integration."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .base import (
    JsonObject,
    ModelConnectionError,
    ModelError,
    ModelSessionError,
    ModelTimeout,
    prepare_request,
)


@dataclass(frozen=True)
class MockRequest:
    session_id: str
    prompt: str
    images: tuple[Path, ...]
    output_schema: JsonObject | None


MockReply = JsonObject | str | ModelError | Callable[[MockRequest], JsonObject]


class MockProvider:
    """Consume scripted replies in order. A callable builds its reply from the current request."""

    def __init__(self, replies: Iterable[MockReply]) -> None:
        self._replies = iter(replies)
        self._sessions: dict[str, bool] = {}
        self.requests: list[MockRequest] = []

    def create_session(self) -> str:
        session_id = uuid4().hex
        self._sessions[session_id] = True
        return session_id

    def resume_session(self, session_id: str) -> str:
        if self._sessions.get(session_id) is not False:
            raise ModelSessionError("Expected a saved, inactive mock session")
        self._sessions[session_id] = True
        return session_id

    def close_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id] = False

    def request(
        self, session_id: str, prompt: str, images: Sequence[Path] = (),
        output_schema: JsonObject | None = None, *, timeout_s: float = 60.0,
    ) -> JsonObject:
        if not self._sessions.get(session_id):
            raise ModelSessionError("No active mock session")
        paths, parse = prepare_request(prompt, images, output_schema, timeout_s)
        request = MockRequest(session_id, prompt, paths, output_schema)
        self.requests.append(request)
        reply = next(self._replies, None)
        if reply is None:
            raise ModelError("No more scripted model replies")
        if isinstance(reply, ModelError):
            if isinstance(reply, (ModelConnectionError, ModelTimeout)):
                self.close_session(session_id)
            raise reply
        if callable(reply):
            reply = reply(request)
        return parse(reply if isinstance(reply, str) else json.dumps(reply))
