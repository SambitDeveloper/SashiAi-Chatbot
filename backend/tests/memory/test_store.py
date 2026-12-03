"""The storage protocol against a real MongoDB: one conversation per owner, one turn per request_id, the fenced lease,
the commit point and recovery (exactly one committed turn, never a lost or doubled one)."""

import asyncio
from datetime import UTC, datetime, timedelta

from app.memory.owner import Owner
from app.memory.sweeper import sweep_once
from tests.memory.conftest import needs_mongo

pytestmark = needs_mongo
PRIYA = Owner("hmac-priya", "FAC-A")
RAVI = Owner("hmac-ravi", "FAC-A")


async def test_one_conversation_per_owner_and_facility(store, deks):
    a, b = await asyncio.gather(store.get_or_create(PRIYA, deks), store.get_or_create(PRIYA, deks))
    assert a.id == b.id  # two simultaneous first messages collapse into one conversation
    assert (await store.get_or_create(RAVI, deks)).id != a.id
    assert (await store.get_or_create(Owner("hmac-priya", "FAC-B"), deks)).id != a.id


async def test_reserve_is_idempotent_per_request(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    first, created = await store.reserve(conv, "req-0001", "hash-a")
    again, created_again = await store.reserve(conv, "req-0001", "hash-a")
    assert created and not created_again and again.id == first.id


async def test_lease_writes_one_fence_to_both_fields(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    turn, _ = await store.reserve(conv, "req-0001", "h")
    leased = await store.acquire_lease(conv.id, turn.id)
    assert leased.fence == conv.fence + 1 == leased.inflight["fence"]
    assert leased.inflight["turnId"] == turn.id


async def test_a_second_turn_waits_for_the_live_lease(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    t1, _ = await store.reserve(conv, "req-0001", "h1")
    t2, _ = await store.reserve(conv, "req-0002", "h2")
    assert await store.acquire_lease(conv.id, t1.id) is not None
    assert await store.acquire_lease(conv.id, t2.id) is None  # busy → 409
    assert await store.acquire_lease(conv.id, t1.id) is not None  # the same turn may re-acquire (higher fence)


async def _commit_turn(store, conv_id, request_id):
    conv = await store.conversation(conv_id)
    turn, _ = await store.reserve(conv, request_id, "h-" + request_id)
    await store.finalize_predecessor(conv)
    leased = await store.acquire_lease(conv_id, turn.id)
    await store.prepare(turn.id, leased.fence, leased.version, {"v": 1, "nonce": "", "ciphertext": ""})
    seq = await store.commit(conv_id, leased.version, turn.id, leased.fence)
    return turn, leased, seq


async def test_commit_then_finalize(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    turn, leased, seq = await _commit_turn(store, conv.id, "req-0001")
    assert seq == 1
    after = await store.conversation(conv.id)
    assert after.version == leased.version + 1 and after.inflight is None
    assert after.last_committed == {"turnId": turn.id, "seq": 1, "finalized": False}
    await store.finalize(conv.id, turn.id, seq)
    assert (await store.conversation(conv.id)).last_committed["finalized"] is True
    assert [t.seq for t in await store.page(conv.id, None, 10)] == [1]


async def test_a_stale_fence_or_version_commits_nothing(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    turn, _ = await store.reserve(conv, "req-0001", "h")
    old = await store.acquire_lease(conv.id, turn.id)
    new = await store.acquire_lease(conv.id, turn.id)  # taken over: higher fence
    assert await store.commit(conv.id, old.version, turn.id, old.fence) is None
    assert await store.commit(conv.id, new.version + 1, turn.id, new.fence) is None
    assert await store.commit(conv.id, new.version, turn.id, new.fence) == 1


async def test_an_expired_lease_commits_nothing(store, deks):
    store.lease_ms = 1
    conv = await store.get_or_create(PRIYA, deks)
    turn, _ = await store.reserve(conv, "req-0001", "h")
    leased = await store.acquire_lease(conv.id, turn.id)
    await asyncio.sleep(0.05)
    assert await store.commit(conv.id, leased.version, turn.id, leased.fence) is None


async def test_an_unfinalized_commit_blocks_the_next_lease_until_finalized(store, deks):
    """Recovery invariant: a crash between commit and finalize loses nothing — the next turn finalizes it first."""
    conv = await store.get_or_create(PRIYA, deks)
    t1, _, seq = await _commit_turn(store, conv.id, "req-0001")  # committed, never finalized (crash)
    conv = await store.conversation(conv.id)
    t2, _ = await store.reserve(conv, "req-0002", "h2")
    assert await store.acquire_lease(conv.id, t2.id) is None
    await store.finalize_predecessor(conv)
    assert await store.acquire_lease(conv.id, t2.id) is not None
    assert [t.id for t in await store.page(conv.id, None, 10)] == [t1.id]


async def test_sweeper_abandons_uncommitted_and_finalizes_committed(store, deks):
    conv = await store.get_or_create(PRIYA, deks)
    committed, _, _ = await _commit_turn(store, conv.id, "req-0001")  # never finalized
    conv = await store.conversation(conv.id)
    stray, _ = await store.reserve(conv, "req-0002", "h2")  # reserved, never leased (closed browser)
    assert await sweep_once(store, lease_s=-1) == 2  # everything counts as old
    statuses = {t.id: t.status for t in await store.stale(datetime.now(UTC) + timedelta(days=1))}
    assert stray.id not in statuses  # abandoned
    assert (await store.page(conv.id, None, 10))[0].id == committed.id
    assert (await store.conversation(conv.id)).last_committed["finalized"] is True


async def test_turns_and_conversations_expire_by_ttl_index(store):
    indexes = {i["name"]: i async for i in await store._turns.list_indexes()}
    assert indexes["ttl"]["expireAfterSeconds"] == 0
    conv_indexes = {i["name"]: i async for i in await store._conversations.list_indexes()}
    assert conv_indexes["one_per_owner"]["unique"] is True
