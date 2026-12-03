"""ConversationMemory end to end: the real QueryService (in-memory test data, a fake model) + a real MongoDB.

What must hold: "her" is bound only to one person of a recent turn, the model never sees names, a retried request is
answered once, nothing old is shown without re-checking access, and without memory stand-alone questions still work
while back-references are asked about."""

import asyncio
import json
import secrets

import pytest
from pymongo import AsyncMongoClient

from app.auth.principal import SYSTEM, Principal
from app.data.memory_repository import MemoryResidentRepository
from app.engine.service import QueryService
from app.memory.conversation import ConversationMemory
from app.memory.errors import ConversationBusy, RequestReused
from app.memory.history import HIDDEN_MESSAGE
from app.memory.keys import DekCache
from app.memory.owner import Owner
from app.memory.references import UNAVAILABLE_MESSAGE
from app.memory.store import ConversationStore
from tests.conftest import FakeTranslator, PinnedDateSettings
from tests.memory.conftest import MONGO_URI, needs_mongo, provider

pytestmark = needs_mongo
PRIYA = Owner("hmac-priya", "FAC-A")
RAVI = Owner("hmac-ravi", "FAC-A")
LOOKUP = {"action": "lookup", "lookup": {"residents": ["resident_1"]}}
PLANS = {
    "Who is resident_1?": LOOKUP,
    "Who are resident_1 and resident_2?": {"action": "lookup", "lookup": {"residents": ["resident_1", "resident_2"]}},
    "What is resident_1's room number?": {"action": "lookup", "lookup": {"residents": ["resident_1"],
                                                                        "attributes": ["room_number"]}},
    "How many residents are active?": {"action": "count", "filters": {"status": {"include": ["active"]}}},
    "How many of them are in memory care?": {"action": "count", "filters": {"status": {"include": ["active"]},
                                                                           "care_type": {"include": ["memory_care"]}}},
}  # fmt: skip


def _settings(**kw):
    return PinnedDateSettings(_env_file=None, environment="test", topic_gate_enabled=False,
                              semantic_router_enabled=False, **kw)  # fmt: skip


async def _memory(uri: str = MONGO_URI, timeout_s: float = 5, **settings_kw):
    settings = _settings(**settings_kw)
    model = FakeTranslator(PLANS)
    service = QueryService(MemoryResidentRepository(), model, settings)
    await service.refresh_vocabulary()
    name = f"memtest_{secrets.token_hex(4)}"
    store = ConversationStore(uri, name, timeout_s=timeout_s, retention_days=5, lease_s=60)
    memory = ConversationMemory(store, DekCache(provider()),
                                service, settings)  # fmt: skip
    await memory.start()
    return memory, model, name


@pytest.fixture
async def mem():
    memory, model, name = await _memory()
    yield memory, model
    client = AsyncMongoClient(MONGO_URI)
    await client.drop_database(name)
    await client.close()
    await memory.stop()


def rid() -> str:
    return f"req_{secrets.token_hex(6)}"


async def ask(memory, question, owner=PRIYA, principal=SYSTEM, request_id=None):
    return await memory.ask(owner, request_id or rid(), question, principal)


# ---------------------------------------------------------------------- back-references
async def test_her_is_bound_to_the_resident_of_the_previous_turn(mem):
    memory, model = mem
    await ask(memory, "Who is Eleanor Vance?")
    r = await ask(memory, "What is her room number?")
    assert r["userQuery"] == "What is her room number?"  # the user's own words, never the rewrite
    assert r["conversation"]["resolved"] == [{"kind": "resident", "label": "Eleanor Vance"}]
    assert "MC-101" in json.dumps(r["response"])
    assert model.calls[-1]["question"] == "What is resident_1's room number?"  # the model sees a placeholder only
    assert all("Eleanor" not in c["question"] for c in model.calls)


async def test_two_people_mean_the_user_is_asked(mem):
    memory, model = mem
    await ask(memory, "Who are Eleanor Vance and Arthur Pendleton?")
    calls = len(model.calls)
    r = await ask(memory, "What is her room number?")
    assert r["response"]["needsClarification"] is True
    assert r["response"]["summaryText"] == "Who do you mean: Eleanor Vance or Arthur Pendleton?"
    assert [o["query"] for o in r["response"]["clarificationOptions"]] == [
        "What is Eleanor Vance's room number?", "What is Arthur Pendleton's room number?"]
    assert len(model.calls) == calls  # nothing ran


async def test_another_users_conversation_is_never_used(mem):
    memory, _ = mem
    await ask(memory, "Who is Eleanor Vance?", owner=PRIYA)
    r = await ask(memory, "What is her room number?", owner=RAVI)
    assert r["response"]["summaryText"] == "Who do you mean? Please say their name."


async def test_the_look_back_window_has_a_time_limit():
    memory, _, name = await _memory(memory_lookback_hours=0.0001)  # 0.36 s
    try:
        await ask(memory, "Who is Eleanor Vance?")
        await asyncio.sleep(0.6)
        r = await ask(memory, "What is her room number?")
        assert r["response"]["summaryText"] == "Who do you mean? Please say their name."
    finally:
        client = AsyncMongoClient(MONGO_URI)
        await client.drop_database(name)
        await client.close()
        await memory.stop()


async def test_list_follow_ups_still_build_on_the_previous_plan(mem):
    memory, model = mem
    await ask(memory, "How many residents are active?")
    await ask(memory, "How many of them are in memory care?")
    assert model.calls[-1]["previous"] is not None  # today's behaviour, now from the stored conversation


# ---------------------------------------------------------------------- exactly once
async def test_a_retried_request_is_answered_once(mem):
    memory, model = mem
    request_id = rid()
    first = await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    calls = len(model.calls)
    again = await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    assert len(model.calls) == calls and again["conversation"]["replayed"] is True
    assert again["response"] == first["response"]
    history = await memory.history(PRIYA, SYSTEM, None, 20)
    assert len(history["turns"]) == 1


async def test_a_reused_request_id_with_another_question_is_refused(mem):
    memory, _ = mem
    request_id = rid()
    await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    with pytest.raises(RequestReused):
        await ask(memory, "How many residents are active?", request_id=request_id)


async def test_a_message_while_another_holds_the_lease_is_busy(mem):
    memory, _ = mem
    conversation = await memory.store.get_or_create(PRIYA, memory.deks)
    other, _ = await memory.store.reserve(conversation, "req-other-1", "h")
    assert await memory.store.acquire_lease(conversation.id, other.id) is not None
    with pytest.raises(ConversationBusy):
        await ask(memory, "Who is Eleanor Vance?")


class ProcessDied(BaseException):
    """Test-only crash signal: the process dies mid-turn. Not an Exception (no error handler runs) and not
    asyncio.CancelledError (a cancel is a handled stop since feature/stop-query, not a crash)."""


def _fail_commit_once(memory, monkeypatch, exc: BaseException) -> None:
    real_commit = memory.store.commit
    failed = []

    async def commit(*args):
        if not failed:
            failed.append(True)
            raise exc
        return await real_commit(*args)

    monkeypatch.setattr(memory.store, "commit", commit)


async def test_an_error_mid_turn_releases_it_and_a_retry_runs_it_again(mem, monkeypatch):
    memory, model = mem
    _fail_commit_once(memory, monkeypatch, RuntimeError("database error after prepare"))
    request_id = rid()
    with pytest.raises(RuntimeError):
        await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    calls = len(model.calls)  # the failed attempt released its lease and abandoned the turn
    r = await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    assert r["conversation"]["saved"] is True and len(model.calls) == calls + 1
    assert len((await memory.history(PRIYA, SYSTEM, None, 20))["turns"]) == 1


async def test_a_crash_after_prepare_is_committed_on_retry_without_running_again(mem, monkeypatch):
    """The process dies between prepare and commit (no error handler runs): the turn stays prepared, holding a lease
    that expires. The retry with the same request_id commits the prepared answer; nothing is executed again."""
    memory, model = mem
    _fail_commit_once(memory, monkeypatch, ProcessDied())  # a crash, not a stop: no handler runs
    memory.store.lease_ms = 50
    request_id = rid()
    with pytest.raises(ProcessDied):
        await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    await asyncio.sleep(0.1)  # the dead process's lease expires
    memory.store.lease_ms = 60_000
    calls = len(model.calls)
    r = await ask(memory, "Who is Eleanor Vance?", request_id=request_id)
    assert len(model.calls) == calls  # recovered, not re-run
    assert r["conversation"]["saved"] is True and "Eleanor Vance" in r["response"]["summaryText"]
    assert len((await memory.history(PRIYA, SYSTEM, None, 20))["turns"]) == 1


# ---------------------------------------------------------------------- history and access
async def test_history_pages_newest_first_returned_in_order(mem):
    memory, _ = mem
    for q in ("Who is Eleanor Vance?", "How many residents are active?", "What is her room number?"):
        await ask(memory, q)
    page = await memory.history(PRIYA, SYSTEM, None, 2)
    assert [t["question"] for t in page["turns"]] == ["How many residents are active?", "What is her room number?"]
    assert page["hasMore"] is True
    older = await memory.history(PRIYA, SYSTEM, page["before"], 2)
    assert [t["question"] for t in older["turns"]] == ["Who is Eleanor Vance?"] and older["hasMore"] is False


async def test_stored_answers_are_hidden_after_access_is_lost(mem):
    memory, _ = mem
    await ask(memory, "Who is Eleanor Vance?")
    nobody = Principal(kind="staff", id="s-x", facility_id="FAC-A", scope_key="s-x", modules=frozenset())
    turn = (await memory.history(PRIYA, nobody, None, 20))["turns"][0]
    assert turn["hidden"] is True and turn["result"]["response"]["summaryText"] == HIDDEN_MESSAGE
    assert turn["question"] == "Who is [name hidden]?"
    assert "MC-101" not in json.dumps(turn)


async def test_nothing_readable_is_stored(mem):
    memory, _ = mem
    await ask(memory, "Who is Eleanor Vance?")
    client = AsyncMongoClient(MONGO_URI)
    try:
        db = client[memory.store._turns.database.name]
        docs = [d async for d in db["turns"].find({})] + [d async for d in db["conversations"].find({})]
    finally:
        await client.close()
    text = json.dumps(docs, default=str)
    assert "Eleanor" not in text and "RES-1001" not in text and "MC-101" not in text
    assert "hmac-priya" in text  # only the owner key identifies the user


# ---------------------------------------------------------------------- memory unavailable
async def test_without_memory_stand_alone_questions_work_and_back_references_are_asked():
    memory, model, _ = await _memory(uri="mongodb://127.0.0.1:1", timeout_s=0.3)
    try:
        assert memory.available is False
        r = await ask(memory, "Who is Eleanor Vance?")
        assert r["conversation"] == {"memory": "unavailable", "saved": False, "seq": None, "replayed": False,
                                     "resolved": []}  # fmt: skip
        assert "Eleanor Vance" in r["response"]["summaryText"]
        calls = len(model.calls)
        r = await ask(memory, "What is her room number?")
        assert r["response"]["summaryText"] == UNAVAILABLE_MESSAGE and len(model.calls) == calls
    finally:
        await memory.stop()
