"""Master keys over a real MongoDB: what is stored, restarts, several instances, environment isolation, rotation with
the key tool, and conversations written before structured keys (legacy) — with the real QueryService answering."""

import base64
import json
import os
import secrets

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pymongo import AsyncMongoClient

from app.auth.principal import SYSTEM
from app.core.config import Settings
from app.data.memory_repository import MemoryResidentRepository
from app.engine.service import QueryService
from app.memory.conversation import ConversationMemory
from app.memory.crypto import encrypt_payload
from app.memory.keys import DekCache
from app.memory.owner import Owner
from app.memory.store import ConversationStore
from scripts import memory_keys
from tests.conftest import FakeTranslator, PinnedDateSettings
from tests.memory.conftest import MONGO_URI, needs_mongo, provider, random_key

pytestmark = needs_mongo
PRIYA, RAVI = Owner("hmac-priya", "FAC-A"), Owner("hmac-ravi", "FAC-A")
PLANS = {"Who is resident_1?": {"action": "lookup", "lookup": {"residents": ["resident_1"]}},
         "What is resident_1's room number?": {"action": "lookup", "lookup": {"residents": ["resident_1"],
                                                                             "attributes": ["room_number"]}}}  # fmt: skip


@pytest.fixture
async def db_name():
    name = f"memtest_{secrets.token_hex(4)}"
    yield name
    client = AsyncMongoClient(MONGO_URI)
    await client.drop_database(name)
    await client.close()


async def instance(db: str, spec: str, active: str | None = None, scope: str = "development") -> ConversationMemory:
    """One application instance (its own service, store, key cache) configured with `spec`."""
    settings = PinnedDateSettings(_env_file=None, environment="test", topic_gate_enabled=False,
                                  semantic_router_enabled=False)  # fmt: skip
    service = QueryService(MemoryResidentRepository(), FakeTranslator(PLANS), settings)
    await service.refresh_vocabulary()
    store = ConversationStore(MONGO_URI, db, timeout_s=5, retention_days=5, lease_s=60)
    memory = ConversationMemory(store, DekCache(provider(spec, active, scope)), service, settings)
    await memory.start()
    return memory


async def ask(memory, question, owner=PRIYA):
    return await memory.ask(owner, f"req_{secrets.token_hex(6)}", question, SYSTEM)


async def raw_docs(db: str) -> list[dict]:
    client = AsyncMongoClient(MONGO_URI)
    try:
        d = client[db]
        return [x async for x in d["conversations"].find({})] + [x async for x in d["turns"].find({})]
    finally:
        await client.close()


async def test_created_conversations_store_only_ciphertext_and_wrapped_keys(db_name):
    spec = f"v1:{random_key()}"
    memory = await instance(db_name, spec, scope="staging")
    await ask(memory, "Who is Eleanor Vance?")
    await memory.stop()
    docs = await raw_docs(db_name)
    conversation = next(d for d in docs if "wrappedDek" in d)
    assert {k: conversation["wrappedDek"][k] for k in ("alg", "kv", "scope")} == {
        "alg": "AES-256-GCM", "kv": "v1", "scope": "staging"}
    turn = next(d for d in docs if d.get("payload"))
    assert turn["payload"]["alg"] == "AES-256-GCM"
    text = json.dumps(docs, default=str)
    for plaintext in ("Eleanor", "RES-1001", "MC-101", spec.split(":", 1)[1]):
        assert plaintext not in text  # no names, ids, answers, nor the master key


async def test_conversations_survive_a_restart(db_name):
    spec = f"v1:{random_key()}"
    first = await instance(db_name, spec)
    await ask(first, "Who is Eleanor Vance?")
    await first.stop()  # the process ends: every unwrapped key in memory is gone
    second = await instance(db_name, spec)  # a new process with the same environment key
    try:
        history = await second.history(PRIYA, SYSTEM, None, 20)
        assert [t["question"] for t in history["turns"]] == ["Who is Eleanor Vance?"]
        r = await ask(second, "What is her room number?")
        assert r["conversation"]["resolved"] == [{"kind": "resident", "label": "Eleanor Vance"}]
    finally:
        await second.stop()


async def test_several_instances_share_the_environment_key(db_name):
    spec = f"v1:{random_key()}"
    a, b = await instance(db_name, spec), await instance(db_name, spec)
    try:
        await ask(a, "Who is Eleanor Vance?")  # instance A creates the conversation and its data key
        r = await ask(b, "What is her room number?")  # instance B reads it with its own key cache
        assert r["conversation"]["saved"] is True and r["conversation"]["resolved"][0]["label"] == "Eleanor Vance"
        assert len((await a.history(PRIYA, SYSTEM, None, 20))["turns"]) == 2
    finally:
        await a.stop()
        await b.stop()


async def test_another_environment_can_never_read_the_conversations(db_name):
    k = random_key()
    staging = await instance(db_name, f"v1:{k}", scope="staging")
    await ask(staging, "Who is Eleanor Vance?")
    await staging.stop()
    production = await instance(db_name, f"v1:{k}", scope="production")  # same database AND same key by mistake
    try:
        history = await production.history(PRIYA, SYSTEM, None, 20)
        assert history["available"] is False and history["turns"] == []  # fail closed
        r = await ask(production, "What is her room number?")  # answered without memory, nothing guessed or stored
        assert r["conversation"]["memory"] == "unavailable" and r["conversation"]["resolved"] == []
    finally:
        await production.stop()


async def test_rotation_with_the_key_tool(db_name, capsys):
    k1, k2 = random_key(), random_key()
    old = await instance(db_name, f"v1:{k1}", scope="staging")
    await ask(old, "Who is Eleanor Vance?", PRIYA)
    await old.stop()
    rotating = await instance(db_name, f"v2:{k2},v1:{k1}", "v2", scope="staging")  # step 1: add v2 as active
    try:
        assert len((await rotating.history(PRIYA, SYSTEM, None, 20))["turns"]) == 1  # old conversation readable
        await ask(rotating, "Who is Eleanor Vance?", RAVI)  # a new conversation is wrapped with v2
    finally:
        await rotating.stop()
    settings = Settings(_env_file=None, memory_enabled=True, memory_mongodb_uri=MONGO_URI, memory_database=db_name,
                        memory_user_key_secret="k" * 40, memory_master_keys=f"v2:{k2},v1:{k1}",
                        memory_master_key_version="v2", memory_key_scope="staging")  # fmt: skip
    await memory_keys.status(settings)
    assert "1 conversation(s) not on the active version" in capsys.readouterr().out
    await memory_keys.rewrap(settings, dry_run=False)  # step 2: re-wrap everything to v2
    assert "re-wrapped 1" in capsys.readouterr().out
    after = await instance(db_name, f"v2:{k2}", scope="staging")  # step 3: retire v1
    try:
        for owner in (PRIYA, RAVI):
            assert len((await after.history(owner, SYSTEM, None, 20))["turns"]) == 1
        assert (await ask(after, "What is her room number?", PRIYA))["conversation"]["resolved"]
    finally:
        await after.stop()


async def test_conversations_written_before_structured_keys_stay_readable(db_name):
    """A conversation as the first builds stored it: a 'local:' wrapped key and a payload without 'alg'."""
    k = random_key()
    dek, nonce = os.urandom(32), os.urandom(12)
    legacy = "local:" + base64.b64encode(nonce + AESGCM(base64.b64decode(k)).encrypt(nonce, dek, b"conv_old")).decode()
    payload = encrypt_payload(dek, "conv_old", "turn_old", {
        "question": "Who is Eleanor Vance?", "result": {"response": {"summaryText": "Eleanor Vance …"}},
        "mentions": [{"kind": "resident", "key": "RES-1001", "label": "Eleanor Vance"}],
        "mentionCounts": {"resident": 1}, "disclosures": ["residents"], "followup": None, "bound": []})  # fmt: skip
    payload.pop("alg")
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    client = AsyncMongoClient(MONGO_URI)
    try:
        d = client[db_name]
        await d["conversations"].insert_one({"_id": "conv_old", "owner": PRIYA.as_doc(), "wrappedDek": legacy,
                                             "version": 1, "fence": 1, "nextSeq": 2, "inflight": None,
                                             "lastCommitted": {"turnId": "turn_old", "seq": 1, "finalized": True},
                                             "createdAt": now, "lastActivityAt": now, "expiresAt": now + timedelta(days=5)})
        await d["turns"].insert_one({"_id": "turn_old", "conversationId": "conv_old", "requestId": "req-old-1",
                                     "requestHash": "h", "status": "committed", "seq": 1, "createdAt": now,
                                     "expiresAt": now + timedelta(days=5), "payload": payload})  # fmt: skip
    finally:
        await client.close()
    memory = await instance(db_name, f"v1:{k}", scope="development")
    try:
        assert [t["question"] for t in (await memory.history(PRIYA, SYSTEM, None, 20))["turns"]] == ["Who is Eleanor Vance?"]
        r = await ask(memory, "What is her room number?")
        assert r["conversation"]["resolved"] == [{"kind": "resident", "label": "Eleanor Vance"}]
    finally:
        await memory.stop()
