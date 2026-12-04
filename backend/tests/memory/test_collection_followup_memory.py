"""Collection follow-ups through conversation memory (app/memory) and a real, isolated MongoDB: a collection fast-path
answer is stored with the turn (encrypted) and built on by the next turn; another user's conversation is never used;
and a follow-up is authorised again under the caller of THAT turn — the stored state never grants anything, even for
the same user whose permissions changed."""

import secrets

import pytest
from pymongo import AsyncMongoClient

from app.auth.policy import norm_module
from app.auth.principal import Principal
from app.engine.service import QueryService
from app.memory.conversation import ConversationMemory
from app.memory.keys import DekCache
from app.memory.owner import Owner
from app.memory.store import ConversationStore
from tests.conftest import FakeTranslator
from tests.engine.collection_data import PENDING, PENDING_ROUND_TRIPS, CollectionRepo, settings
from tests.memory.conftest import MONGO_URI, needs_mongo, provider

pytestmark = needs_mongo
PRIYA, RAVI = Owner("hmac-priya", "FAC-A"), Owner("hmac-ravi", "FAC-A")
ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")
TRANSPORT = Principal(kind="staff", id="s-1", facility_id="FAC-A", scope_key="s-1",
                      modules=frozenset(norm_module(m) for m in ["Transport", "transport-requests"]))  # fmt: skip
NO_TRANSPORT = Principal(kind="staff", id="s-1", facility_id="FAC-A", scope_key="s-1",
                         modules=frozenset(norm_module(m) for m in ["Residents", "residents-list"]))  # fmt: skip


@pytest.fixture
async def mem():
    s = settings()
    # a model asked "those …" with no earlier turn answers over every ride; grounding must ask instead
    service = QueryService(CollectionRepo(), FakeTranslator({"and how many of those are round trips?": {"action": "count", "entity": "ride"}}), s)
    await service.refresh_vocabulary()
    name = f"memtest_{secrets.token_hex(4)}"
    store = ConversationStore(MONGO_URI, name, timeout_s=5, retention_days=5, lease_s=60)
    memory = ConversationMemory(store, DekCache(provider()), service, s)
    await memory.start()
    yield memory, name
    client = AsyncMongoClient(MONGO_URI)
    await client.drop_database(name)
    await client.close()
    await memory.stop()


async def ask(memory, question, owner=PRIYA, principal=ADMIN):
    return await memory.ask(owner, f"req_{secrets.token_hex(6)}", question, principal)


async def test_a_collection_fast_path_answer_is_stored_and_built_on(mem):
    memory, _ = mem
    first = await ask(memory, "How many rides are pending?")
    assert first["response"]["count"] == PENDING and first["conversation"]["saved"]
    follow = await ask(memory, "and how many of those are round trips?")
    assert follow["response"]["count"] == PENDING_ROUND_TRIPS


async def test_the_stored_follow_up_state_is_encrypted(mem):
    memory, name = mem
    await ask(memory, "How many rides does Eleanor Vance have?")
    client = AsyncMongoClient(MONGO_URI)
    try:
        raw = [doc async for doc in client[name]["turns"].find({})]
    finally:
        await client.close()
    text = repr(raw)
    assert raw and "Eleanor" not in text and "ride_resident" not in text  # the payload is ciphertext


async def test_another_users_conversation_is_never_built_on(mem):
    memory, _ = mem
    await ask(memory, "How many rides are pending?", owner=PRIYA)
    other = await ask(memory, "and how many of those are round trips?", owner=RAVI)
    assert other["response"].get("count") != PENDING_ROUND_TRIPS
    assert other["response"].get("needsClarification") and "those" in other["response"]["summaryText"]


async def test_a_follow_up_is_authorised_again_after_permissions_change(mem):
    """The same user's conversation (same owner) after the Transport module was withdrawn: the stored rides query is
    never answered from memory; the plan guard refuses it under the current permissions."""
    memory, _ = mem
    first = await ask(memory, "How many rides are pending?", principal=TRANSPORT)
    assert first["response"]["count"] == PENDING
    follow = await ask(memory, "and how many of those are round trips?", principal=NO_TRANSPORT)
    assert follow["response"].get("count") in (None, 0)
    assert (follow.get("authorization") or {}).get("decision") == "deny"
