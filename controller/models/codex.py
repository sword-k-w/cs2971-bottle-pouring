"""Attach to an existing local Codex App Server. Never launch a CLI or a robot."""

from collections.abc import Sequence
from contextlib import suppress
import json
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .base import (
    InvalidModelOutput, JsonObject, ModelConnectionError, ModelError, ModelSessionError,
    ModelTimeout, prepare_request,
)

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection


def _remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise ModelTimeout("Codex request timed out")
    return seconds


def _connect(endpoint: str, deadline: float) -> "ClientConnection":
    try:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect, unix_connect
    except ImportError as exc:
        raise ModelError("Install controller/models/requirements.txt for Codex") from exc
    try:
        if endpoint.startswith("unix://"):
            return unix_connect(endpoint.removeprefix("unix://"), open_timeout=_remaining(deadline),
                                close_timeout=0.5, proxy=None)
        return connect(endpoint, open_timeout=_remaining(deadline), close_timeout=0.5, proxy=None)
    except TimeoutError as exc:
        raise ModelTimeout("Codex connection timed out") from exc
    except (OSError, WebSocketException) as exc:
        raise ModelConnectionError("Cannot connect to Codex App Server") from exc


class _Channel:
    """One connection per active thread. Only one RPC is outstanding at a time."""

    def __init__(self, endpoint: str, deadline: float) -> None:
        self.socket = _connect(endpoint, deadline)
        self.busy = Lock()
        self.sequence = 0

    def send(self, method: str, params: JsonObject, *, notification: bool = False) -> None:
        from websockets.exceptions import WebSocketException

        message: JsonObject = {"method": method, "params": params}
        if not notification:
            self.sequence += 1
            message["id"] = self.sequence
        try:
            self.socket.send(json.dumps(message, allow_nan=False))
        except (OSError, WebSocketException) as exc:
            raise ModelConnectionError("Codex send failed") from exc

    def receive(self, deadline: float) -> JsonObject:
        from websockets.exceptions import WebSocketException

        try:
            message = json.loads(self.socket.recv(timeout=_remaining(deadline)))
        except TimeoutError as exc:
            raise ModelTimeout("Codex request timed out") from exc
        except (OSError, WebSocketException) as exc:
            raise ModelConnectionError("Codex connection lost") from exc
        except (ValueError, RecursionError) as exc:
            raise ModelError("Malformed Codex response") from exc
        if not isinstance(message, dict):
            raise ModelError("Expected a Codex message object")
        if "method" in message and "id" in message:
            raise ModelError("Cannot handle server request: " + str(message["method"]))
        return message

    def call(self, method: str, params: JsonObject, deadline: float,
             early: list[JsonObject] | None = None) -> JsonObject:
        _remaining(deadline)
        self.send(method, params)
        while True:
            message = self.receive(deadline)
            if message.get("id") == self.sequence:
                if "error" in message:
                    raise ModelError(f"{method} failed: {message['error']}")
                result = message.get("result")
                if not isinstance(result, dict):
                    raise ModelError(f"Invalid {method} response")
                return result
            if early is not None and message.get("method") in ("item/completed", "turn/completed"):
                early.append(message)

    def turn(self, params: JsonObject, deadline: float) -> str:
        events: list[JsonObject] = []
        result = self.call("turn/start", params, deadline, events)
        turn_id = _id(result, "turn")
        answer = None
        try:
            while True:
                message = events.pop(0) if events else self.receive(deadline)
                event = message.get("params")
                if not isinstance(event, dict) or event.get("threadId") != params["threadId"]:
                    continue
                if message.get("method") == "item/completed" and event.get("turnId") == turn_id:
                    item = event.get("item")
                    if (isinstance(item, dict) and item.get("type") == "agentMessage"
                            and item.get("phase") in (None, "final_answer")):
                        answer = item.get("text")
                elif message.get("method") == "turn/completed" and _id(event, "turn") == turn_id:
                    turn = event["turn"]
                    if turn.get("status") != "completed":
                        raise ModelError(f"Turn {turn.get('status')}: {turn.get('error')}")
                    if not isinstance(answer, str):
                        raise InvalidModelOutput("No final agent message")
                    return answer
        except (ModelTimeout, KeyboardInterrupt):
            with suppress(ModelError):
                self.send("turn/interrupt", {"threadId": params["threadId"], "turnId": turn_id})
            raise


def _id(response: JsonObject, key: str) -> str:
    obj = response.get(key)
    if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or not obj["id"]:
        raise ModelError(f"Missing {key} ID")
    return str(obj["id"])


class CodexProvider:
    """Synchronous, single-caller client for a dedicated local planning service."""

    def __init__(self, endpoint: str, *, model: str | None = None, ephemeral: bool = False) -> None:
        url = urlsplit(endpoint)
        if not (endpoint.startswith("unix:///") or
                (url.scheme == "ws" and url.hostname in ("127.0.0.1", "::1") and url.port)):
            raise ValueError("Use unix:///absolute/path or ws://127.0.0.1:PORT")
        self.endpoint = endpoint
        self.model = model
        self.ephemeral = ephemeral
        self._sessions: dict[str, _Channel] = {}

    def create_session(self) -> str:
        return self._open(None)

    def resume_session(self, session_id: str) -> str:
        if self.ephemeral:
            raise ModelSessionError("Ephemeral sessions cannot be resumed")
        if not session_id.strip() or session_id in self._sessions:
            raise ModelSessionError("Expected an inactive thread ID")
        return self._open(session_id)

    def _open(self, session_id: str | None) -> str:
        deadline = monotonic() + 15
        channel = _Channel(self.endpoint, deadline)
        try:
            channel.call("initialize", {"clientInfo": {
                "name": "bottle_controller", "title": "Bottle Controller", "version": "1.0",
            }}, deadline)
            channel.send("initialized", {}, notification=True)
            params: JsonObject = {
                "approvalPolicy": "never", "sandbox": "read-only",
                "developerInstructions": "Return only a JSON object. Do not call tools or run commands.",
            }
            if self.model:
                params["model"] = self.model
            if session_id is not None:
                params["threadId"] = session_id
                result = channel.call("thread/resume", params, deadline)
            else:
                if self.ephemeral:
                    params["ephemeral"] = True
                result = channel.call("thread/start", params, deadline)
            thread_id = _id(result, "thread")
            if session_id is not None and thread_id != session_id:
                raise ModelSessionError("Resumed a different thread")
            status = result["thread"].get("status")
            if thread_id in self._sessions or (isinstance(status, dict) and status.get("type") == "active"):
                raise ModelSessionError("Thread already active")
            self._sessions[thread_id] = channel
            return thread_id
        except BaseException:
            channel.socket.close()
            raise

    def close_session(self, session_id: str) -> None:
        channel = self._sessions.pop(session_id, None)
        if channel is not None:
            # Closing the dedicated socket detaches this client even after a lost reply.
            channel.socket.close()

    def request(
        self, session_id: str, prompt: str, images: Sequence[Path] = (),
        output_schema: JsonObject | None = None, *, timeout_s: float = 60.0,
    ) -> JsonObject:
        channel = self._sessions.get(session_id)
        if channel is None:
            raise ModelSessionError("No active Codex session")
        paths, parse = prepare_request(prompt, images, output_schema, timeout_s)
        params: JsonObject = {
            "threadId": session_id,
            "input": [{"type": "text", "text": prompt},
                      *({"type": "localImage", "path": str(path)} for path in paths)],
        }
        if output_schema is not None:
            params["outputSchema"] = output_schema
        if not channel.busy.acquire(blocking=False):
            raise ModelSessionError("A turn is already running on this thread")
        try:
            text = channel.turn(params, monotonic() + timeout_s)
        except BaseException:
            self.close_session(session_id)
            raise
        finally:
            channel.busy.release()
        return parse(text)
