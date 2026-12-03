"""ConversationMemory: the steps of one message around the existing question pipeline, and the chat page's history.

ask(owner, request_id, question, principal):
  01 the owner's conversation (created on the first message)
  02 reserve the turn; a retry of the same request_id: replay a committed answer (re-checked), recover a prepared
     one, or refuse a different question under a reused id (RequestReused)
  03 fenced lease (finalizing a crashed predecessor first); none free → ConversationBusy (client retries)
  04-08 look-back window → the previous plan for list follow-ups + the binder for "her" / "that resident"
  09 QueryService.handle with a TurnRecord (the engine never imports this package)
  10 prepare: question, answer, mentions, disclosures and follow-up state, encrypted with the conversation's key
  11 commit (fenced, inside the lease), then finalize
Memory unavailable before step 09: the question is still answered, unsaved; a back-reference is asked about instead.
Memory unavailable after the answer exists: the answer is returned, marked unsaved.
Stopped (api/cancellation.py): before or during the pipeline the lock is released at once and nothing is saved
(the turn is only marked abandoned); once saving has started it completes, and the request ends as "finished".
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import secrets
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Any

from app.auth.principal import Principal
from app.core.config import Settings
from app.engine.service import QueryService
from app.engine.turn import TurnRecord
from app.memory.crypto import decrypt_payload, encrypt_payload
from app.memory.errors import ConversationBusy, MemoryUnavailable, RequestReused, TamperedData
from app.memory.history import shown
from app.memory.keys import DekCache
from app.memory.mentions import disclosures_of, mentions_of
from app.memory.models import Conversation, RecentTurn, StoredTurn, TurnPayload
from app.memory.owner import Owner
from app.memory.references import BackReferenceResolver
from app.memory.store import ConversationStore

log = logging.getLogger(__name__)


def request_hash(question: str) -> str:
    """Fingerprint of what was asked: a reused request_id with another question is refused."""
    canonical = json.dumps({"query": unicodedata.normalize("NFC", question.strip())}, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def new_request_id() -> str:
    return f"req_{secrets.token_urlsafe(12)}"


class ConversationMemory:
    def __init__(self, store: ConversationStore, deks: DekCache, service: QueryService, settings: Settings):
        self.store = store
        self.deks = deks
        self.service = service
        self.settings = settings
        self.resolver = BackReferenceResolver(service.routes)
        self.available = False  # set by start(); a failed connect keeps answering without memory

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        try:
            await self.store.connect()
            self.available = True
            log.info("conversation memory connected", extra={"key_provider": self.deks.provider.name})
        except MemoryUnavailable as exc:
            log.warning("conversation memory not reachable at startup: %s", exc)

    async def stop(self) -> None:
        await self.store.close()

    # ------------------------------------------------------------------ one message
    async def ask(self, owner: Owner, request_id: str, question: str, principal: Principal) -> dict[str, Any]:
        digest = request_hash(question)
        try:
            conversation = await self.store.get_or_create(owner, self.deks)  # 01
            turn, created = await self.store.reserve(conversation, request_id, digest)  # 02
        except MemoryUnavailable as exc:
            return await self._without_memory(question, principal, exc)
        if not created:
            if turn.request_hash != digest:
                raise RequestReused("this request_id was already used for another question")
            if turn.status == "committed":
                return await self._replay(conversation, turn, principal)
            if turn.status == "abandoned":
                await self.store.reopen(turn)
        try:
            leased = await self._lease_releasing_if_stopped(conversation, turn)  # 03
        except MemoryUnavailable as exc:
            return await self._without_memory(question, principal, exc)
        try:
            if turn.status == "prepared" and turn.from_version == leased.version and turn.payload is not None:
                return await self._commit_prepared(leased, turn, principal)  # a crash after prepare: no re-run
            return await self._answer(leased, turn, question, principal)
        except asyncio.CancelledError:  # stopped (api/cancellation.py): free the lock now, save nothing, let it through
            await asyncio.shield(self._release(leased, turn))
            raise
        except (ConversationBusy, RequestReused):
            raise
        except (MemoryUnavailable, TamperedData) as exc:  # key service, or the look-back, failed before the pipeline
            await self._release(leased, turn)
            return await self._without_memory(question, principal, exc)
        except Exception:
            await self._release(leased, turn)
            raise

    async def _release(self, leased: Conversation, turn: StoredTurn) -> None:
        try:
            await self.store.release(leased.id, turn, leased.fence)
        except MemoryUnavailable:
            pass  # the sweeper abandons it later

    async def _lease_releasing_if_stopped(self, conversation: Conversation, turn: StoredTurn) -> Conversation:
        """Step 03, completed even when the question is stopped meanwhile: a lease granted to a stopped question is
        released at once, so the user's next message never waits for it to expire (409)."""
        lease = asyncio.ensure_future(self._lease(conversation, turn))
        try:
            return await asyncio.shield(lease)
        except asyncio.CancelledError:
            leased = None
            with contextlib.suppress(Exception):  # busy / unavailable: nothing was granted, nothing to release
                leased = await lease
            if leased is not None:
                await self._release(leased, turn)
            raise

    async def _lease(self, conversation: Conversation, turn: StoredTurn) -> Conversation:
        for _ in range(2):  # once more after finalizing a predecessor another request committed meanwhile
            await self.store.finalize_predecessor(conversation)
            leased = await self.store.acquire_lease(conversation.id, turn.id)
            if leased is not None:
                return leased
            fresh = await self.store.conversation(conversation.id)
            if fresh is None or (fresh.last_committed or {}).get("finalized", True):
                break
            conversation = fresh
        raise ConversationBusy("another message of this conversation is being answered")

    async def _answer(self, conversation: Conversation, turn: StoredTurn, question: str,
                      principal: Principal) -> dict[str, Any]:  # fmt: skip
        key = await self.deks.key(conversation.id, conversation.wrapped_dek)
        window = await self._window(conversation, key)  # 04-06
        previous = next((t.payload.followup for t in window if t.payload.followup), None)
        record = TurnRecord(previous=previous, bind=lambda q, probe, index: self.resolver.bind(q, probe, index, window))
        result = await self.service.handle(question, principal=principal, record=record)  # 07-09
        mentions, counts = mentions_of(record)
        payload = TurnPayload(
            question=question, result={**result, "userQuery": question}, mentions=mentions, mention_counts=counts,
            disclosures=disclosures_of(record), followup=record.followup,
            bound=[{"kind": b["kind"], "label": b["label"]} for b in record.bound],
        )  # fmt: skip
        # Once the answer exists, saving it runs to completion: a stop arriving now is too late (the request ends as
        # "finished"), and a turn is never left half-written.
        save = asyncio.ensure_future(self._save(conversation, turn, key, payload))
        try:
            return await asyncio.shield(save)
        except asyncio.CancelledError:
            _absorb_stop()
            return await save

    async def _save(self, conversation: Conversation, turn: StoredTurn, key: bytes,
                    payload: TurnPayload) -> dict[str, Any]:  # fmt: skip
        """Steps 10-11: prepare (encrypted), commit (fenced, inside the lease), finalize."""
        try:
            await self.store.prepare(turn.id, conversation.fence, conversation.version,
                                     encrypt_payload(key, conversation.id, turn.id, payload.as_dict()))  # 10 fmt: skip
            seq = await self.store.commit(conversation.id, conversation.version, turn.id, conversation.fence)  # 11
        except MemoryUnavailable as exc:
            log.warning("turn not saved: %s", exc)
            return _annotated(payload.result, memory="unavailable", saved=False, bound=payload.bound)
        if seq is None:  # the lease expired or was taken over: the retry with this request_id commits the prepared turn
            raise ConversationBusy("the answer took longer than the conversation lock; send the message again")
        try:
            await self.store.finalize(conversation.id, turn.id, seq)
        except MemoryUnavailable:
            pass  # committed; the next lease (or the sweeper) finalizes it
        return _annotated(payload.result, memory="on", saved=True, bound=payload.bound, seq=seq)

    async def _commit_prepared(self, conversation: Conversation, turn: StoredTurn,
                               principal: Principal) -> dict[str, Any]:  # fmt: skip
        """Recovery: the earlier attempt prepared this answer and crashed before committing. The stored answer is
        re-checked against the caller's current access, then committed; nothing is executed again."""
        key = await self.deks.key(conversation.id, conversation.wrapped_dek)
        payload = TurnPayload.from_dict(decrypt_payload(key, conversation.id, turn.id, turn.payload or {}))

        async def commit() -> int:
            seq = await self.store.commit(conversation.id, conversation.version, turn.id, conversation.fence)
            if seq is None:
                raise ConversationBusy("another message of this conversation is being answered")
            await self.store.finalize(conversation.id, turn.id, seq)
            return seq

        committing = asyncio.ensure_future(commit())  # like _save: once committing, it completes
        try:
            seq = await asyncio.shield(committing)
        except asyncio.CancelledError:
            _absorb_stop()
            seq = await committing
        return await self._shown(conversation, payload, principal, turn.created_at, seq)

    async def _replay(self, conversation: Conversation, turn: StoredTurn, principal: Principal) -> dict[str, Any]:
        """A retry of an answered request: the stored answer, after the same access re-check as history."""
        key = await self.deks.key(conversation.id, conversation.wrapped_dek)
        payload = TurnPayload.from_dict(decrypt_payload(key, conversation.id, turn.id, turn.payload or {}))
        return await self._shown(conversation, payload, principal, turn.created_at, turn.seq)

    async def _shown(self, conversation: Conversation, payload: TurnPayload, principal: Principal,
                     at: datetime, seq: int | None) -> dict[str, Any]:  # fmt: skip
        index = await self._caller_index(principal)
        _, result, hidden = shown(payload, principal, index, at)
        return _annotated(result, memory="on", saved=True, bound=[] if hidden else payload.bound, seq=seq,
                          replayed=True)  # fmt: skip

    async def _window(self, conversation: Conversation, key: bytes) -> list[RecentTurn]:
        since = datetime.now(UTC) - timedelta(hours=self.settings.memory_lookback_hours)
        recent = []
        for turn in await self.store.recent(conversation.id, since, self.settings.memory_lookback_turns):
            try:
                data = decrypt_payload(key, conversation.id, turn.id, turn.payload or {})
            except TamperedData:
                log.warning("stored turn failed authentication; left out of the look-back", extra={"turn": turn.id})
                continue
            recent.append(RecentTurn(seq=turn.seq or 0, created_at=turn.created_at, payload=TurnPayload.from_dict(data)))
        return recent

    async def _without_memory(self, question: str, principal: Principal, exc: Exception) -> dict[str, Any]:
        log.warning("conversation memory unavailable; answering without it: %s", exc)
        record = TurnRecord(bind=lambda q, probe, index: self.resolver.bind(q, probe, index, None))
        result = await self.service.handle(question, principal=principal, record=record)
        return _annotated({**result, "userQuery": question}, memory="unavailable", saved=False, bound=[])

    async def _caller_index(self, principal: Principal):
        try:
            return await self.service.caller_index(principal)
        except Exception as exc:  # fail closed: without the caller's current view nothing old is shown
            log.warning("caller's names unavailable; stored answers hidden: %s", type(exc).__name__)
            return None

    # ------------------------------------------------------------------ history (the chat page)
    async def history(self, owner: Owner, principal: Principal, before: int | None, limit: int) -> dict[str, Any]:
        """The caller's conversation, newest page first (returned oldest → newest), every answer re-checked."""
        try:
            conversation = await self.store.find(owner)
            if conversation is None:
                return {"enabled": True, "available": True, "turns": [], "hasMore": False, "before": None}
            turns = await self.store.page(conversation.id, before, limit + 1)
            key = await self.deks.key(conversation.id, conversation.wrapped_dek) if turns else b""
        except MemoryUnavailable as exc:
            log.warning("conversation history unavailable: %s", exc)
            return {"enabled": True, "available": False, "turns": [], "hasMore": False, "before": None}
        except TamperedData as exc:  # wrong or missing master key for this conversation: show nothing old (fail closed)
            log.error("conversation key cannot be unwrapped; history hidden: %s", exc)
            return {"enabled": True, "available": False, "turns": [], "hasMore": False, "before": None}
        has_more = len(turns) > limit
        turns = turns[:limit]
        index = await self._caller_index(principal) if turns else None
        items = []
        for turn in reversed(turns):
            try:
                payload = TurnPayload.from_dict(decrypt_payload(key, conversation.id, turn.id, turn.payload or {}))
            except TamperedData:
                continue
            question, result, hidden = shown(payload, principal, index, turn.created_at)
            items.append({"seq": turn.seq, "at": turn.created_at.isoformat(), "question": question, "result": result,
                          "hidden": hidden})  # fmt: skip
        return {"enabled": True, "available": True, "turns": items, "hasMore": has_more,
                "before": turns[-1].seq if turns and has_more else None}  # fmt: skip


def _absorb_stop() -> None:
    """A stop that arrived while a turn was being saved: the save completes and the request ends normally ("finished").
    Only a stop of THIS task is absorbed; a failure raised inside the save still propagates when it is awaited."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        task.uncancel()


def _annotated(result: dict[str, Any], *, memory: str, saved: bool, bound: list[dict[str, str]],
               seq: int | None = None, replayed: bool = False) -> dict[str, Any]:  # fmt: skip
    """What the chat page learns about memory for this answer: labels only, never record ids."""
    return {**result, "conversation": {"memory": memory, "saved": saved, "seq": seq, "replayed": replayed,
                                       "resolved": [{"kind": b["kind"], "label": b["label"]} for b in bound]}}  # fmt: skip
