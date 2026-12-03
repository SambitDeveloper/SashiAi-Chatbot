"""Stop a running question: the registry of /api/query requests in progress, and the two ways to cancel one.

Each question runs as its own asyncio task, registered under (caller key, request_id):
  • explicit stop: POST /api/query/cancel from the SAME caller cancels the task (routes.py);
  • disconnect: the browser aborted the request or closed the tab; a watcher polls for it and cancels the task.
Cancelling raises asyncio.CancelledError at whatever the question is awaiting (a model slot, the Bedrock HTTP call,
snf_mcp, MongoDB), through those libraries' own cancellation. No later step (a model retry, phrasing) starts.
Cancelling the HTTP connection does NOT guarantee that Bedrock stops generating, or does not bill, a request
already sent: only work not yet started is certainly saved.

Races handled here:
  • a stop that arrives before its request registered (the caller was still being resolved) is remembered for
    EARLY_STOP_TTL_S and cancels the request the moment it registers;
  • a stop that arrives after the request finished reports "finished" (for FINISHED_TTL_S);
  • the stop request waits (up to STOP_WAIT_S) until the question has wound down, so the conversation's lock is
    already released when the user sends the next question;
  • repeated stops, and a stop racing the disconnect watcher, cancel once.
Every entry is keyed by the authenticated caller AND the exact request id, so a caller can only ever stop their own
request; for anyone else the answer is "unknown", the same as for a request that does not exist.
Temporary entries expire and the maps are size-bounded.

ONE PROCESS ONLY: the registry lives in memory, so a stop must reach the process running the question. The chatbot
runs as one ECS task (desired count 1, no autoscaling); shared state (Redis) is needed before scaling out (TODO.md).
"""

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, Request

from app.auth.principal import Principal
from app.memory.owner import Owner

log = logging.getLogger(__name__)

CancelState = Literal["cancelled", "finished", "unknown"]
QueryKey = tuple[str, str]  # (caller key, request id)

EARLY_STOP_TTL_S = 30.0  # a stop received before its request registered waits this long for it
FINISHED_TTL_S = 60.0  # a finished request is reported as "finished" for this long
STOP_WAIT_S = 5.0  # the stop request waits this long for the question to wind down
DISCONNECT_POLL_S = 0.5  # how often a running question checks whether its client is still connected
MAX_ENTRIES = 10_000  # bound on each temporary map (early stops, finished requests)


def caller_key(owner: Owner | None, principal: Principal) -> str:
    """Who sent a request, as the registry knows them: the conversation owner (HMAC of the Cognito sub + facility)
    when memory is on, else the principal's kind, id and facility. Never taken from the request body."""
    if owner is not None:
        return f"owner:{owner.user_key}:{owner.facility_id}"
    return f"principal:{principal.kind}:{principal.id}:{principal.facility_id or '*'}"


@dataclass
class QueryRun:
    """The outcome of one registered question: its result, or that it was stopped (and by what)."""

    result: Any = None
    cancelled: bool = False
    source: str | None = None


@dataclass
class _Running:
    task: asyncio.Task
    done: asyncio.Event = field(default_factory=asyncio.Event)
    source: str | None = None  # "user" or "disconnect", once a cancel was requested


class _Expiring:
    """A small map whose entries expire after `ttl_s` and which never holds more than `cap` entries."""

    def __init__(self, ttl_s: float, cap: int):
        self._ttl, self._cap = ttl_s, cap
        self._items: OrderedDict[QueryKey, tuple[float, Any]] = OrderedDict()

    def put(self, key: QueryKey, value: Any) -> None:
        self._prune()
        self._items.pop(key, None)
        self._items[key] = (time.monotonic() + self._ttl, value)
        while len(self._items) > self._cap:
            self._items.popitem(last=False)

    def get(self, key: QueryKey) -> Any:
        self._prune()
        hit = self._items.get(key)
        return hit[1] if hit else None

    def pop(self, key: QueryKey) -> Any:
        self._prune()
        hit = self._items.pop(key, None)
        return hit[1] if hit else None

    def _prune(self) -> None:
        now = time.monotonic()
        while self._items:
            key, (expires, _) = next(iter(self._items.items()))
            if expires > now:
                break
            self._items.popitem(last=False)

    def __len__(self) -> int:
        self._prune()
        return len(self._items)


class QueryRegistry:
    def __init__(self, early_ttl_s: float = EARLY_STOP_TTL_S, finished_ttl_s: float = FINISHED_TTL_S,
                 stop_wait_s: float = STOP_WAIT_S, poll_s: float = DISCONNECT_POLL_S, cap: int = MAX_ENTRIES):  # fmt: skip
        self._running: dict[QueryKey, _Running] = {}
        self._early = _Expiring(early_ttl_s, cap)
        self._finished = _Expiring(finished_ttl_s, cap)
        self._stop_wait_s = stop_wait_s
        self._poll_s = poll_s

    # ------------------------------------------------------------------ running a question
    async def run(self, key: QueryKey, request: Request | None, work: Callable[[], Awaitable[Any]]) -> QueryRun:
        """Run `work` as a cancellable task registered under `key` until it ends. A second request with the same key
        while the first runs (a double submit) is not registered: a stop targets the first."""
        task = asyncio.create_task(work())
        entry = _Running(task)
        registered = key not in self._running
        if registered:
            self._running[key] = entry
            if self._early.pop(key) is not None:  # the stop came first: cancel at once
                self._cancel(entry, "user")
        watcher = asyncio.create_task(self._watch(request, entry)) if request is not None else None
        try:
            result = await task
            return QueryRun(result=result)
        except asyncio.CancelledError:
            if task.cancelled() and entry.source is not None and not _cancelling_self():
                log.info("query stopped", extra={"request_id": key[1], "source": entry.source})
                return QueryRun(cancelled=True, source=entry.source)
            raise  # the endpoint itself is being cancelled (shutdown): never swallow that
        finally:
            if watcher is not None:
                watcher.cancel()
            if registered:
                self._running.pop(key, None)
                self._finished.put(key, "cancelled" if task.cancelled() else "finished")
                entry.done.set()

    # ------------------------------------------------------------------ stopping it
    async def cancel(self, key: QueryKey, source: str = "user") -> CancelState:
        """Stop the request `key` names; returns once it has wound down (bounded). Idempotent."""
        entry = self._running.get(key)
        if entry is not None:
            self._cancel(entry, source)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(entry.done.wait(), self._stop_wait_s)
            return self._finished.get(key) or "cancelled"
        state = self._finished.get(key)
        if state is not None:
            return state
        self._early.put(key, True)  # not registered (yet): cancel it if it arrives soon; else it expires
        return "unknown"

    def _cancel(self, entry: _Running, source: str) -> None:
        if entry.source is None and not entry.task.done():
            entry.source = source
            entry.task.cancel(source)  # the message reaches the pipeline's CancelledError (logged as the source)

    async def _watch(self, request: Request, entry: _Running) -> None:
        with contextlib.suppress(asyncio.CancelledError):
            while not entry.task.done():
                await asyncio.sleep(self._poll_s)
                if await request.is_disconnected():
                    self._cancel(entry, "disconnect")
                    return

    # ------------------------------------------------------------------ for tests and /api/stats
    def counts(self) -> dict[str, int]:
        return {"running": len(self._running), "early_stops": len(self._early), "finished": len(self._finished)}


def _cancelling_self() -> bool:
    task = asyncio.current_task()
    return bool(task is not None and task.cancelling())


def registry_for(app: FastAPI) -> QueryRegistry:
    """The app's registry (one per process), created on first use."""
    registry = getattr(app.state, "query_registry", None)
    if registry is None:
        registry = app.state.query_registry = QueryRegistry()
    return registry
