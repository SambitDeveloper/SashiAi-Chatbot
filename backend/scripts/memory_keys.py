"""Conversation-memory master keys: generate, inspect, rotate (backend/README.md, "Conversation memory").

  uv run python -m scripts.memory_keys generate [--version v2]   print a new random key entry (nothing is stored)
  uv run python -m scripts.memory_keys status                     how many conversations each key version wraps
  uv run python -m scripts.memory_keys rewrap [--dry-run]         re-wrap every conversation with the ACTIVE version

`status` and `rewrap` use this environment's settings (MEMORY_MONGODB_URI, MEMORY_DATABASE, MEMORY_MASTER_KEYS,
MEMORY_MASTER_KEY_VERSION, MEMORY_KEY_SCOPE). They print identifiers only, never key material. Re-wrapping changes
only the wrapped data key on each conversation; turn payloads are not touched, and conversations stay readable
throughout (old and new versions are both configured while it runs).
"""

import argparse
import asyncio
import base64
import os
import sys
from collections import Counter

from app.core.config import Settings
from app.memory.errors import TamperedData
from app.memory.keys import KEY_BYTES, build_key_provider
from app.memory.store import ConversationStore


def generate(version: str) -> None:
    print(f"{version}:{base64.b64encode(os.urandom(KEY_BYTES)).decode()}")
    print("Store it ONLY in this environment's secret store (and its backup). Never reuse it in another environment.",
          file=sys.stderr)  # fmt: skip


def _store(settings: Settings) -> ConversationStore:
    if not settings.memory_enabled:
        sys.exit("MEMORY_ENABLED is not true for this environment")
    return ConversationStore(settings.memory_mongodb_uri.get_secret_value(), settings.memory_database, 20,
                             settings.memory_retention_days, settings.memory_lease_seconds)  # fmt: skip


def _label(wrapped) -> str:
    if isinstance(wrapped, str):
        return f"legacy ({wrapped.split(':', 1)[0]})"
    return f"scope={wrapped.get('scope')} version={wrapped.get('kv')} key_id={wrapped.get('kid')}"


async def status(settings: Settings) -> None:
    provider, store = build_key_provider(settings), _store(settings)
    try:
        rows = await store.wrapped_keys()
    finally:
        await store.close()
    print(f"configured: scope={provider.master.scope} active={provider.master.active} "
          f"versions={sorted(provider.master.keys)} active_key_id={provider.active_key_id}")  # fmt: skip
    for label, n in sorted(Counter(_label(w) for _, w in rows).items()):
        print(f"  {n:6d} conversations  {label}")
    old = sum(1 for _, w in rows if provider.needs_rewrap(w))
    print(f"{old} conversation(s) not on the active version" + (": run `rewrap`" if old else ""))


async def rewrap(settings: Settings, dry_run: bool) -> None:
    provider, store = build_key_provider(settings), _store(settings)
    done = failed = skipped = 0
    try:
        for conversation_id, wrapped in await store.wrapped_keys():
            if not provider.needs_rewrap(wrapped):
                continue
            try:
                new = await provider.rewrap(conversation_id, wrapped)
            except TamperedData as exc:  # not this environment's, or its key version is not configured: left as is
                print(f"  cannot re-wrap {conversation_id}: {exc}")
                failed += 1
                continue
            if dry_run:
                done += 1
            elif await store.rewrap(conversation_id, wrapped, new):
                done += 1
            else:
                skipped += 1  # changed meanwhile; the next run picks it up
    finally:
        await store.close()
    verb = "would re-wrap" if dry_run else "re-wrapped"
    print(f"{verb} {done}, changed meanwhile {skipped}, failed {failed} (active version {provider.master.active})")
    if failed:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--version", default="v1")
    sub.add_parser("status")
    rw = sub.add_parser("rewrap")
    rw.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.version)
    elif args.command == "status":
        asyncio.run(status(Settings()))
    else:
        asyncio.run(rewrap(Settings(), args.dry_run))


if __name__ == "__main__":
    main()
