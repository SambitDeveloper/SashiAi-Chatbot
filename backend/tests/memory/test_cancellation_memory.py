"""A stopped question and conversation memory (real MongoDB): the conversation's lock is released at once (the next
message is never refused with 409), nothing is saved to history or future context, a resend works, and a stop that
arrives while the answer is being saved is too late (the turn is saved, the request ends normally)."""

import asyncio
import base64
import contextlib
import os
import secrets

import httpx
import pytest
from fastapi import Request
from pymongo import AsyncMongoClient

from app.api.routes import forward_credentials
from app.auth.principal import SYSTEM
from app.data.memory_repository import MemoryResidentRepository
from app.main import create_app
from tests.conftest import FakeTranslator, PinnedDateSettings
from tests.memory.conftest import MONGO_URI, needs_mongo
from tests.memory.test_conversation import PLANS, PRIYA, _memory, ask, rid

pytestmark = needs_mongo


class SlowModel(FakeTranslator):
    def __init__(self):
        super().__init__(PLANS)
        self.started = asyncio.Event()

    async def translate(self, request, timeout=None):
        self.calls.append({"question": request.masked_question})
        self.started.set()
        await asyncio.sleep(30)
        raise AssertionError("never reached: the question is stopped")


@pytest.fixture
async def mem():
    memory, model, name = await _memory()
    yield memory, model
    client = AsyncMongoClient(MONGO_URI)
    await client.drop_database(name)
    await client.close()
    await memory.stop()


async def _stop(task: asyncio.Task, when: asyncio.Event) -> None:
    await asyncio.wait_for(when.wait(), 5)
    task.cancel("user")
    with pytest.raises(asyncio.CancelledError):
        await task


async def _state(memory):
    conversation = await memory.store.find(PRIYA)
    turns = [t async for t in memory.store._turns.find({}, {"status": 1, "payload": 1})]
    return conversation, turns


async def test_a_stop_mid_question_frees_the_lock_and_saves_nothing(mem):
    memory, model = mem
    slow = SlowModel()
    memory.service.translator = slow
    await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?")), slow.started)
    conversation, turns = await _state(memory)
    assert conversation.inflight is None  # released at once, not after the 180 s lease
    assert [t["status"] for t in turns] == ["abandoned"] and turns[0].get("payload") is None  # minimal metadata only
    assert (await memory.history(PRIYA, SYSTEM, None, 20))["turns"] == []  # not in history
    memory.service.translator = model
    r = await ask(memory, "Who is Eleanor Vance?")  # the next message: no 409
    assert r["conversation"]["saved"] is True
    assert [t["question"] for t in (await memory.history(PRIYA, SYSTEM, None, 20))["turns"]] == ["Who is Eleanor Vance?"]


async def test_a_stopped_question_is_never_used_as_context(mem):
    memory, model = mem
    slow = SlowModel()
    memory.service.translator = slow
    await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?")), slow.started)
    memory.service.translator = model
    r = await ask(memory, "What is her room number?")  # "her" would need Eleanor from the stopped question
    assert r["response"]["summaryText"] == "Who do you mean? Please say their name."


async def test_resending_the_same_request_after_a_stop_runs_it_again(mem):
    memory, model = mem
    slow, request_id = SlowModel(), rid()
    memory.service.translator = slow
    await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?", request_id=request_id)), slow.started)
    memory.service.translator = model
    r = await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    assert r["conversation"]["saved"] is True and r["conversation"]["replayed"] is False


async def test_a_stop_while_the_answer_is_being_saved_is_too_late(mem, monkeypatch):
    memory, _ = mem
    committing = asyncio.Event()
    real_commit = memory.store.commit

    async def slow_commit(*args):
        committing.set()
        await asyncio.sleep(0.3)
        return await real_commit(*args)

    monkeypatch.setattr(memory.store, "commit", slow_commit)
    task = asyncio.create_task(ask(memory, "Who is Eleanor Vance?"))
    await asyncio.wait_for(committing.wait(), 5)
    task.cancel("user")
    r = await task  # ends normally: the turn finished saving
    assert r["conversation"]["saved"] is True
    conversation, turns = await _state(memory)
    assert conversation.inflight is None and [t["status"] for t in turns] == ["committed"]


async def test_a_stop_while_taking_the_lock_still_leaves_it_free(mem, monkeypatch):
    memory, model = mem
    leasing = asyncio.Event()
    real_acquire = memory.store.acquire_lease

    async def slow_acquire(*args):
        leasing.set()
        await asyncio.sleep(0.3)
        return await real_acquire(*args)

    monkeypatch.setattr(memory.store, "acquire_lease", slow_acquire)
    await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?")), leasing)
    conversation, _ = await _state(memory)
    assert conversation.inflight is None  # the lease granted after the stop was released
    monkeypatch.setattr(memory.store, "acquire_lease", real_acquire)
    assert (await ask(memory, "Who is Eleanor Vance?"))["conversation"]["saved"] is True


async def test_a_stop_before_the_turn_is_reserved_writes_nothing(mem, monkeypatch):
    memory, _ = mem
    entered = asyncio.Event()
    real = memory.store.get_or_create

    async def slow_get_or_create(*args):
        entered.set()
        await asyncio.sleep(0.3)
        return await real(*args)

    monkeypatch.setattr(memory.store, "get_or_create", slow_get_or_create)
    await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?")), entered)
    _, turns = await _state(memory)
    assert turns == []


async def test_a_stop_without_memory_available():
    memory, _, _ = await _memory(uri="mongodb://127.0.0.1:1", timeout_s=0.3)
    try:
        slow = SlowModel()
        memory.service.translator = slow
        await _stop(asyncio.create_task(ask(memory, "Who is Eleanor Vance?")), slow.started)
        assert memory.service.stats.cancelled == 1
    finally:
        await memory.stop()


# ---------------------------------------------------------------------- through the API, memory on
@contextlib.asynccontextmanager
async def _api(model):
    database = f"memtest_{secrets.token_hex(4)}"
    settings = PinnedDateSettings(
        _env_file=None, environment="test", topic_gate_enabled=False, semantic_router_enabled=False,
        memory_enabled=True, memory_mongodb_uri=MONGO_URI, memory_database=database, memory_user_key_secret="k" * 40,
        memory_master_keys=f"v1:{base64.b64encode(os.urandom(32)).decode()}", memory_key_scope="development",
    )  # fmt: skip
    app = create_app(settings=settings, repo=MemoryResidentRepository(), translator=model, use_default_translator=False)
    token = "h." + base64.urlsafe_b64encode(b'{"sub":"sub-priya"}').decode().rstrip("=") + ".s"

    async def signed_in(request: Request) -> None:
        request.state.credentials = (token, "FAC-A")

    app.dependency_overrides[forward_credentials] = signed_in
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=10) as client:
                yield client, app
    finally:
        mongo = AsyncMongoClient(MONGO_URI)
        await mongo.drop_database(database)
        await mongo.close()


async def test_stop_then_send_again_through_the_api():
    slow = SlowModel()
    async with _api(slow) as (client, app):
        pending = asyncio.create_task(client.post("/api/query", json={"query": "Who is Eleanor Vance?",
                                                                      "request_id": "req-stop-mem-1"}))  # fmt: skip
        await asyncio.wait_for(slow.started.wait(), 5)
        stop = await client.post("/api/query/cancel", json={"request_id": "req-stop-mem-1"})
        assert stop.json()["state"] == "cancelled"
        assert (await pending).json() == {"cancelled": True, "requestId": "req-stop-mem-1"}
        app.state.service.translator = FakeTranslator(PLANS)
        r = await client.post("/api/query", json={"query": "Who is Eleanor Vance?", "request_id": "req-next-mem-1"})
        assert r.status_code == 200 and r.json()["conversation"]["saved"] is True  # no 409 after the stop
        history = (await client.get("/api/conversation")).json()
        assert [t["question"] for t in history["turns"]] == ["Who is Eleanor Vance?"]  # only the answered one
