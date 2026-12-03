"""Stopping a running question: the in-memory registry (api/cancellation.py) and the HTTP API around it.

Covers: stop while running, stop before the request registered (early stop), stop after it finished, repeated stops,
the disconnect watcher, scoping to the authenticated caller AND the exact request id, bounded temporary entries,
and through HTTP: POST /api/query/cancel stops a slow model question, no retry is started, the next question works."""

import asyncio
import contextlib

import httpx
import pytest

from app.api.cancellation import QueryRegistry, caller_key
from app.auth.principal import Principal
from app.data.memory_repository import MemoryResidentRepository
from app.main import create_app
from app.memory.owner import Owner
from tests.conftest import FakeTranslator

A, B = "caller-a", "caller-b"


async def _until(predicate, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


class FakeRequest:
    """Stands in for a Starlette request: only is_disconnected() is used."""

    def __init__(self):
        self.disconnected = False

    async def is_disconnected(self) -> bool:
        return self.disconnected


def _slow(started: list, seconds: float = 5.0, cleanup: list | None = None):
    async def work():
        started.append(True)
        try:
            await asyncio.sleep(seconds)
            return {"answer": 42}
        finally:
            if cleanup is not None:
                await asyncio.shield(asyncio.sleep(0.05))  # like releasing the conversation's lock
                cleanup.append(True)
    return work


# ---------------------------------------------------------------------- registry
async def test_a_question_that_finishes_is_reported_finished_and_cleaned_up():
    reg = QueryRegistry()

    async def work():
        return {"answer": 1}

    run = await reg.run((A, "req-1"), None, work)
    assert run.result == {"answer": 1} and not run.cancelled
    assert reg.counts()["running"] == 0
    assert await reg.cancel((A, "req-1")) == "finished"


async def test_stop_while_running_cancels_and_waits_until_it_has_wound_down():
    reg, started, cleanup = QueryRegistry(), [], []
    running = asyncio.create_task(reg.run((A, "req-1"), None, _slow(started, cleanup=cleanup)))
    await _until(lambda: started)
    assert await reg.cancel((A, "req-1")) == "cancelled"
    assert cleanup == [True]  # the stop returned only after the question had released what it held
    run = await running
    assert run.cancelled and run.source == "user"
    assert reg.counts()["running"] == 0


async def test_a_stop_that_arrives_before_the_request_registered_stops_it_on_arrival():
    reg, started = QueryRegistry(), []
    assert await reg.cancel((A, "req-early")) == "unknown"
    run = await reg.run((A, "req-early"), None, _slow(started))
    assert run.cancelled and run.source == "user" and started == []  # never got to do any work
    assert reg.counts()["early_stops"] == 0  # consumed


async def test_an_early_stop_expires():
    reg, started = QueryRegistry(early_ttl_s=0.05), []
    await reg.cancel((A, "req-late"))
    await asyncio.sleep(0.1)
    run = await reg.run((A, "req-late"), None, _slow(started, seconds=0.01))
    assert not run.cancelled and run.result == {"answer": 42}


async def test_only_the_same_caller_and_the_exact_request_id_can_stop_a_question():
    reg, started = QueryRegistry(), []
    running = asyncio.create_task(reg.run((A, "req-1"), None, _slow(started, seconds=0.2)))
    await _until(lambda: started)
    assert await reg.cancel((B, "req-1")) == "unknown"  # another caller: as if it did not exist
    assert await reg.cancel((A, "req-2")) == "unknown"  # another request of the same caller
    run = await running
    assert not run.cancelled and run.result == {"answer": 42}
    # the other caller's early stop never touches A's requests
    assert (await reg.run((A, "req-1"), None, _slow([], seconds=0.01))).result == {"answer": 42}


async def test_repeated_stops_cancel_once():
    reg, started = QueryRegistry(), []
    running = asyncio.create_task(reg.run((A, "req-1"), None, _slow(started)))
    await _until(lambda: started)
    states = await asyncio.gather(reg.cancel((A, "req-1")), reg.cancel((A, "req-1"), source="disconnect"))
    assert states == ["cancelled", "cancelled"]
    run = await running
    assert run.cancelled and run.source == "user"  # the first stop wins
    assert await reg.cancel((A, "req-1")) == "cancelled"  # later stops: idempotent


async def test_a_disconnect_stops_the_question():
    reg, started, request = QueryRegistry(poll_s=0.01), [], FakeRequest()
    running = asyncio.create_task(reg.run((A, "req-1"), request, _slow(started)))
    await _until(lambda: started)
    request.disconnected = True
    run = await running
    assert run.cancelled and run.source == "disconnect"
    assert await reg.cancel((A, "req-1")) == "cancelled"


async def test_a_double_submit_is_not_registered_twice():
    reg, first, second = QueryRegistry(), [], []
    one = asyncio.create_task(reg.run((A, "req-1"), None, _slow(first)))
    await _until(lambda: first)
    two = asyncio.create_task(reg.run((A, "req-1"), None, _slow(second, seconds=0.05)))
    await _until(lambda: second)
    assert await reg.cancel((A, "req-1")) == "cancelled"
    assert (await one).cancelled and not (await two).cancelled  # the stop targets the first


async def test_temporary_entries_are_bounded():
    reg = QueryRegistry(cap=5)
    for i in range(50):
        await reg.cancel((A, f"req-{i:04d}"))
    assert reg.counts()["early_stops"] == 5


async def test_a_cancel_of_the_endpoint_itself_is_never_swallowed():
    reg, started = QueryRegistry(), []
    outer = asyncio.create_task(reg.run((A, "req-1"), None, _slow(started)))
    await _until(lambda: started)
    outer.cancel()  # e.g. server shutdown, not a stop
    with pytest.raises(asyncio.CancelledError):
        await outer


def test_the_caller_key_comes_from_the_authenticated_identity():
    nurse = Principal(kind="staff", id="c-n", facility_id="FAC-A")
    assert caller_key(None, nurse) == "principal:staff:c-n:FAC-A"
    assert caller_key(Owner("hmac-1", "FAC-A"), nurse) == "owner:hmac-1:FAC-A"
    assert caller_key(Owner("hmac-1", "FAC-B"), nurse) != caller_key(Owner("hmac-1", "FAC-A"), nurse)


# ---------------------------------------------------------------------- HTTP
class SlowModel(FakeTranslator):
    """A model call that takes long enough to be stopped; returns a plan afterwards (if not stopped)."""

    def __init__(self, plans):
        super().__init__(plans)
        self.started = asyncio.Event()

    async def translate(self, request, timeout=None):
        self.calls.append({"question": request.masked_question})
        self.started.set()
        await asyncio.sleep(30)
        raise AssertionError("never reached: the question is stopped")


@contextlib.asynccontextmanager
async def _client(settings, model):
    app = create_app(settings=settings, repo=MemoryResidentRepository(), translator=model, use_default_translator=False)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
            yield client, app


async def test_stop_through_the_api_ends_the_model_question_without_a_retry(settings):
    model = SlowModel({})
    async with _client(settings, model) as (client, app):
        pending = asyncio.create_task(client.post("/api/query", json={"query": "Who needs extra help today?",
                                                                      "request_id": "req-stop-0001"}))  # fmt: skip
        await asyncio.wait_for(model.started.wait(), 5)
        stop = await client.post("/api/query/cancel", json={"request_id": "req-stop-0001"})
        assert stop.status_code == 200 and stop.json() == {"state": "cancelled", "requestId": "req-stop-0001"}
        r = await pending
        assert r.status_code == 200 and r.json() == {"cancelled": True, "requestId": "req-stop-0001"}
        assert len(model.calls) == 1  # no retry, nothing after the stop
        assert app.state.service.stats.cancelled == 1  # (GET /api/stats is broken on main: a separate, known bug)
        again = await client.post("/api/query/cancel", json={"request_id": "req-stop-0001"})
        assert again.json()["state"] == "cancelled"  # idempotent


async def test_the_next_question_is_answered_right_after_a_stop(settings):
    plan = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    model = SlowModel({})
    async with _client(settings, model) as (client, app):
        pending = asyncio.create_task(client.post("/api/query", json={"query": "Who needs extra help today?",
                                                                      "request_id": "req-stop-0002"}))  # fmt: skip
        await asyncio.wait_for(model.started.wait(), 5)
        await client.post("/api/query/cancel", json={"request_id": "req-stop-0002"})
        await pending
        app.state.service.translator = FakeTranslator({"How many residents are active?": plan})
        r = await client.post("/api/query", json={"query": "How many residents are active?", "request_id": "req-next-0001"})
        assert r.status_code == 200 and r.json()["response"]["count"] == 68


async def test_stopping_an_unknown_or_finished_question(settings):
    plan = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    async with _client(settings, FakeTranslator({"How many residents are active?": plan})) as (client, _):
        assert (await client.post("/api/query/cancel", json={"request_id": "req-nobody-01"})).json()["state"] == "unknown"
        await client.post("/api/query", json={"query": "How many residents are active?", "request_id": "req-done-0001"})
        assert (await client.post("/api/query/cancel", json={"request_id": "req-done-0001"})).json()["state"] == "finished"


async def test_the_cancel_endpoint_is_protected_and_validated(settings):
    settings.api_token = "service-token-0123456789"
    async with _client(settings, FakeTranslator({})) as (client, _):
        assert (await client.post("/api/query/cancel", json={"request_id": "req-0000001"})).status_code == 401
        headers = {"x-api-key": "service-token-0123456789"}
        assert (await client.post("/api/query/cancel", json={"request_id": "bad id!"}, headers=headers)).status_code == 400
        assert (await client.post("/api/query/cancel", json={}, headers=headers)).status_code == 400
        ok = await client.post("/api/query/cancel", json={"request_id": "req-0000001"}, headers=headers)
        assert ok.status_code == 200
