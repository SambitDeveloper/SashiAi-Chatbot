"""Background recovery of turns interrupted mid-way (a crash, a closed browser, a lost lease).

Every minute, turns still reserved or prepared well after their lease would have ended are settled:
  • the conversation is gone (expired)                      → the turn is deleted;
  • it is the conversation's lastCommitted, not finalized   → finalized (it WAS committed);
  • it still holds a live lease                             → left alone;
  • otherwise                                               → abandoned: it was never committed (store.py invariant),
                                                              and a retry with the same request_id may run it again.
"""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from app.memory.errors import MemoryUnavailable
from app.memory.store import ConversationStore

log = logging.getLogger(__name__)


async def sweep_once(store: ConversationStore, lease_s: float) -> int:
    now = datetime.now(UTC)
    settled = 0
    for turn in await store.stale(now - timedelta(seconds=lease_s)):
        conversation = await store.conversation(turn.conversation_id)
        if conversation is None:
            await store.delete_turn(turn.id)
        elif (conversation.last_committed or {}).get("turnId") == turn.id:
            await store.finalize_predecessor(conversation)
        elif (conversation.inflight or {}).get("turnId") == turn.id and _alive(conversation.inflight, now):
            continue
        else:
            await store.abandon(turn.id)
        settled += 1
    return settled


def _alive(inflight: dict, now: datetime) -> bool:
    until = inflight.get("leaseUntil")
    if isinstance(until, datetime) and until.tzinfo is None:
        until = until.replace(tzinfo=UTC)
    return isinstance(until, datetime) and until > now


async def run_sweeper(store: ConversationStore, lease_s: float, every_s: float = 60.0) -> None:
    while True:
        await asyncio.sleep(every_s)
        try:
            settled = await sweep_once(store, lease_s)
            if settled:
                log.info("interrupted turns settled", extra={"turns": settled})
        except MemoryUnavailable as exc:
            log.warning("sweeper skipped: %s", exc)
        except Exception:  # never let recovery stop the app
            log.exception("sweeper failed")
