"""MongoDB storage of conversations and turns, and the protocol that writes each turn exactly once.

Collections (dedicated database MEMORY_DATABASE, its own credential):
  conversations  one per owner (unique index on owner.userKey + owner.facilityId); TTL on expiresAt
  turns          one per message; unique (conversationId, requestId); TTL on expiresAt

Writing one turn (the conversation coordinator calls these in order):
  reserve          insert the turn once per request_id (a retry finds the same turn)
  acquire_lease    fenced lock: `fence` is incremented and copied into `inflight.fence` in ONE atomic update; granted
                   only when the previous committed turn is finalized (finalize_predecessor first)
  prepare          the encrypted payload is written on the turn (status prepared)
  commit           the single commit point: a fenced, versioned update of the conversation, only inside a live lease
                   (judged by the DATABASE clock, $$NOW); it names the turn in lastCommitted (finalized: false)
  finalize         the turn becomes committed with its seq; then lastCommitted.finalized = true
Invariant: at most one committed-but-unfinalized turn per conversation, and it is the one named in lastCommitted; a
new lease waits for it to be finalized. So a prepared turn that is not lastCommitted was never committed (sweeper).

Every write uses w: majority, j: true; reads use majority read concern.
"""

import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError
from pymongo.read_concern import ReadConcern
from pymongo.write_concern import WriteConcern

from app.memory.errors import MemoryUnavailable
from app.memory.keys import DekCache
from app.memory.models import Conversation, StoredTurn
from app.memory.owner import Owner


def _now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}"


class ConversationStore:
    def __init__(self, uri: str, database: str, timeout_s: float, retention_days: float, lease_s: float,
                 client: AsyncMongoClient | None = None):  # fmt: skip
        ms = int(timeout_s * 1000)
        self._client = client or AsyncMongoClient(
            uri, serverSelectionTimeoutMS=ms, connectTimeoutMS=ms, socketTimeoutMS=ms, appname="sashiai-memory",
            tz_aware=True,
        )  # fmt: skip
        db = self._client.get_database(
            database, write_concern=WriteConcern(w="majority", j=True), read_concern=ReadConcern("majority")
        )
        self._conversations = db["conversations"]
        self._turns = db["turns"]
        self.retention = timedelta(days=retention_days)
        self.lease_ms = int(lease_s * 1000)

    # ------------------------------------------------------------------ setup
    async def connect(self) -> None:
        """Ping, then create the indexes (idempotent). TTL indexes: MongoDB deletes expired documents about once a
        minute."""
        try:
            await self._client.admin.command("ping")
            await self._conversations.create_index(
                [("owner.userKey", ASCENDING), ("owner.facilityId", ASCENDING)], unique=True, name="one_per_owner"
            )
            await self._conversations.create_index("expiresAt", expireAfterSeconds=0, name="ttl")
            await self._turns.create_index(
                [("conversationId", ASCENDING), ("requestId", ASCENDING)], unique=True, name="one_per_request"
            )
            await self._turns.create_index([("conversationId", ASCENDING), ("seq", DESCENDING)], name="by_seq")
            await self._turns.create_index([("status", ASCENDING), ("createdAt", ASCENDING)], name="by_status")
            await self._turns.create_index("expiresAt", expireAfterSeconds=0, name="ttl")
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database not reachable ({type(exc).__name__})") from None

    async def close(self) -> None:
        await self._client.close()

    # ------------------------------------------------------------------ 01 the owner's conversation
    async def get_or_create(self, owner: Owner, deks: DekCache) -> Conversation:
        """The owner's one conversation; created on the first message with a fresh data key. Two simultaneous first
        messages collapse into one conversation (unique owner index); the losing key is never used."""
        query = {"owner.userKey": owner.user_key, "owner.facilityId": owner.facility_id}
        try:
            doc = await self._conversations.find_one(query)
            if doc is None:
                conversation_id = _new_id("conv")
                key, wrapped = await deks.provider.new_key(conversation_id)
                now = _now()
                try:
                    await self._conversations.insert_one({
                        "_id": conversation_id, "owner": owner.as_doc(), "wrappedDek": wrapped, "version": 0,
                        "fence": 0, "nextSeq": 1, "inflight": None, "lastCommitted": None, "createdAt": now,
                        "lastActivityAt": now, "expiresAt": now + self.retention,
                    })  # fmt: skip
                    deks.remember(conversation_id, wrapped, key)
                except DuplicateKeyError:
                    pass  # created concurrently by another request of the same owner
                doc = await self._conversations.find_one(query)
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        if doc is None:
            raise MemoryUnavailable("conversation could not be created")
        return Conversation.from_doc(doc)

    async def find(self, owner: Owner) -> Conversation | None:
        try:
            doc = await self._conversations.find_one(
                {"owner.userKey": owner.user_key, "owner.facilityId": owner.facility_id}
            )
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        return Conversation.from_doc(doc) if doc else None

    # ------------------------------------------------------------------ 02 reserve
    async def reserve(self, conversation: Conversation, request_id: str, request_hash: str) -> tuple[StoredTurn, bool]:
        """(turn, created). A request_id already used in this conversation returns its existing turn."""
        now = _now()
        doc = {
            "_id": _new_id("turn"), "conversationId": conversation.id, "requestId": request_id,
            "requestHash": request_hash, "status": "reserved", "seq": None, "createdAt": now,
            "expiresAt": now + self.retention,
        }  # fmt: skip
        try:
            try:
                await self._turns.insert_one(doc)
                await self._conversations.update_one(
                    {"_id": conversation.id},
                    {"$set": {"lastActivityAt": now, "expiresAt": now + self.retention}},
                )
                return StoredTurn.from_doc(doc), True
            except DuplicateKeyError:
                existing = await self._turns.find_one({"conversationId": conversation.id, "requestId": request_id})
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        if existing is None:
            raise MemoryUnavailable("reserved turn disappeared")
        return StoredTurn.from_doc(existing), False

    async def reopen(self, turn: StoredTurn) -> None:
        """An abandoned turn retried with the same request: reserved again."""
        await self._write(self._turns.update_one({"_id": turn.id, "status": "abandoned"},
                                                 {"$set": {"status": "reserved"}}))  # fmt: skip

    # ------------------------------------------------------------------ 03 lease
    async def finalize_predecessor(self, conversation: Conversation) -> None:
        """Recovery step: the previous committed turn may have crashed before it was finalized. Finalize it first, so
        no committed turn is ever lost (the invariant above)."""
        last = conversation.last_committed
        if not last or last.get("finalized"):
            return
        await self._write(self._turns.update_one(
            {"_id": last["turnId"], "status": {"$in": ["prepared", "committed"]}},
            {"$set": {"status": "committed", "seq": last["seq"], "committedAt": _now()}},
        ))  # fmt: skip
        await self._write(self._conversations.update_one(
            {"_id": conversation.id, "lastCommitted.turnId": last["turnId"]}, {"$set": {"lastCommitted.finalized": True}}
        ))  # fmt: skip

    async def acquire_lease(self, conversation_id: str, turn_id: str) -> Conversation | None:
        """The fenced lease for `turn_id`, or None when another turn holds a live lease. The new fence is written to
        `fence` and `inflight.fence` in one atomic update (update pipeline stages apply in order)."""
        query = {
            "_id": conversation_id,
            "$and": [
                {"$or": [
                    {"inflight": None},
                    {"$expr": {"$lt": ["$inflight.leaseUntil", "$$NOW"]}},
                    {"inflight.turnId": turn_id},
                ]},
                {"$or": [{"lastCommitted": None}, {"lastCommitted.finalized": True}]},
            ],
        }  # fmt: skip
        update = [
            {"$set": {"fence": {"$add": [{"$ifNull": ["$fence", 0]}, 1]}}},
            {"$set": {"inflight": {"turnId": turn_id, "fence": "$fence",
                                   "leaseUntil": {"$add": ["$$NOW", self.lease_ms]}}}},
        ]  # fmt: skip
        try:
            doc = await self._conversations.find_one_and_update(query, update, return_document=ReturnDocument.AFTER)
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        return Conversation.from_doc(doc) if doc else None

    async def release(self, conversation_id: str, turn: StoredTurn, fence: int) -> None:
        """A turn that failed mid-way: give the lease back and mark the turn abandoned (a retry may run it again)."""
        await self._write(self._conversations.update_one(
            {"_id": conversation_id, "inflight.turnId": turn.id, "inflight.fence": fence}, {"$set": {"inflight": None}}
        ))  # fmt: skip
        await self._write(self._turns.update_one(
            {"_id": turn.id, "status": {"$in": ["reserved", "prepared"]}}, {"$set": {"status": "abandoned"}}
        ))  # fmt: skip

    # ------------------------------------------------------------------ 10 prepare · 11 commit + finalize
    async def prepare(self, turn_id: str, fence: int, from_version: int, payload: dict[str, Any]) -> None:
        await self._write(self._turns.update_one(
            {"_id": turn_id, "status": {"$in": ["reserved", "prepared"]}},
            {"$set": {"status": "prepared", "fence": fence, "fromVersion": from_version, "payload": payload,
                      "preparedAt": _now()}},
        ))  # fmt: skip

    async def commit(self, conversation_id: str, version: int, turn_id: str, fence: int) -> int | None:
        """The commit point. Returns the turn's seq, or None when the lease was lost (another fence) or expired, or the
        conversation moved on (another version): nothing is written then."""
        query = {
            "_id": conversation_id, "version": version, "inflight.turnId": turn_id, "inflight.fence": fence,
            "$expr": {"$gte": ["$inflight.leaseUntil", "$$NOW"]},
        }  # fmt: skip
        retention_ms = int(self.retention.total_seconds() * 1000)
        update = [{"$set": {
            "lastCommitted": {"turnId": turn_id, "seq": "$nextSeq", "finalized": False},
            "inflight": None, "lastActivityAt": "$$NOW", "expiresAt": {"$add": ["$$NOW", retention_ms]},
            "version": {"$add": ["$version", 1]}, "nextSeq": {"$add": ["$nextSeq", 1]},
        }}]  # fmt: skip
        try:
            before = await self._conversations.find_one_and_update(query, update, return_document=ReturnDocument.BEFORE)
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        return int(before["nextSeq"]) if before else None

    async def finalize(self, conversation_id: str, turn_id: str, seq: int) -> None:
        await self._write(self._turns.update_one(
            {"_id": turn_id, "status": "prepared"}, {"$set": {"status": "committed", "seq": seq, "committedAt": _now()}}
        ))  # fmt: skip
        await self._write(self._conversations.update_one(
            {"_id": conversation_id, "lastCommitted.turnId": turn_id}, {"$set": {"lastCommitted.finalized": True}}
        ))  # fmt: skip

    # ------------------------------------------------------------------ reads
    async def recent(self, conversation_id: str, since: datetime, limit: int) -> list[StoredTurn]:
        """The look-back window: committed turns created since `since`, newest first, at most `limit`."""
        cursor = self._turns.find(
            {"conversationId": conversation_id, "status": "committed", "createdAt": {"$gte": since}},
            sort=[("seq", DESCENDING)], limit=limit,
        )  # fmt: skip
        return await self._list(cursor)

    async def page(self, conversation_id: str, before_seq: int | None, limit: int) -> list[StoredTurn]:
        """History for the chat page: committed turns, newest first, older than `before_seq`."""
        query: dict[str, Any] = {"conversationId": conversation_id, "status": "committed"}
        if before_seq is not None:
            query["seq"] = {"$lt": before_seq}
        return await self._list(self._turns.find(query, sort=[("seq", DESCENDING)], limit=limit))

    async def stale(self, older_than: datetime, limit: int = 200) -> list[StoredTurn]:
        """Turns still reserved or prepared long after they started (sweeper.py)."""
        cursor = self._turns.find(
            {"status": {"$in": ["reserved", "prepared"]}, "createdAt": {"$lt": older_than}}, limit=limit
        )
        return await self._list(cursor)

    async def conversation(self, conversation_id: str) -> Conversation | None:
        try:
            doc = await self._conversations.find_one({"_id": conversation_id})
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
        return Conversation.from_doc(doc) if doc else None

    # ------------------------------------------------------------------ master-key rotation (scripts/memory_keys.py)
    async def wrapped_keys(self) -> list[tuple[str, Any]]:
        """(conversation id, wrapped data key) of every conversation: the rotation tool re-wraps the old ones."""
        cursor = self._conversations.find({}, {"wrappedDek": 1})
        try:
            return [(d["_id"], d["wrappedDek"]) async for d in cursor]
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None

    async def rewrap(self, conversation_id: str, old: Any, new: dict[str, Any]) -> bool:
        """Replace a conversation's wrapped data key only if it is still `old` (a concurrent change wins)."""
        result = await self._write(self._conversations.update_one({"_id": conversation_id, "wrappedDek": old},
                                                                  {"$set": {"wrappedDek": new}}))  # fmt: skip
        return result.modified_count == 1

    async def abandon(self, turn_id: str) -> None:
        await self._write(self._turns.update_one(
            {"_id": turn_id, "status": {"$in": ["reserved", "prepared"]}}, {"$set": {"status": "abandoned"}}
        ))  # fmt: skip

    async def delete_turn(self, turn_id: str) -> None:
        await self._write(self._turns.delete_one({"_id": turn_id}))

    # ------------------------------------------------------------------ helpers
    async def _list(self, cursor) -> list[StoredTurn]:
        try:
            return [StoredTurn.from_doc(d) async for d in cursor]
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None

    @staticmethod
    async def _write(op) -> Any:
        try:
            return await op
        except PyMongoError as exc:
            raise MemoryUnavailable(f"memory database error ({type(exc).__name__})") from None
