"""Per-conversation data keys (DEKs) and the master keys that wrap them: application-managed envelope encryption.

Every conversation has its own random AES-256 data key. Only the WRAPPED data key is stored (on the conversation
document); unwrapping it needs the environment's master key:

  MasterKeyProvider   AES-256-GCM key wrapping under versioned 32-byte master keys injected by the deployment's
                      secret mechanism (MEMORY_MASTER_KEYS). New conversations use the active version; older versions
                      stay configured until every conversation wrapped with them has been re-wrapped or has expired.

A wrapped data key records how it was made (all non-secret):
  {"alg": "AES-256-GCM", "kv": "<key version>", "scope": "<development|staging|production>", "kid": "<key id>",
   "nonce": "<base64>", "ct": "<base64>"}
The key's scope, version and conversation are the associated data of the wrap: a wrapped key copied to another
conversation, or read with another environment's key (even an identical one by mistake), fails to unwrap.
`kid` is a fingerprint of the master key (HMAC, not reversible) so a wrong key is reported as such.

Unwrapped data keys live in process memory only, for a few minutes (DekCache), and are never written anywhere.
Another provider (for example AWS KMS) can be added later behind the same KeyProvider interface.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.memory.errors import TamperedData

ALGORITHM = "AES-256-GCM"
KEY_BYTES = 32
SCOPES = ("development", "staging", "production")
_VERSION = re.compile(r"^[A-Za-z0-9_-]{1,16}$")

Wrapped = dict[str, Any] | str  # a structured wrapped key, or the legacy "local:<base64>" text of the first test builds


class KeyProvider(Protocol):
    name: str

    async def new_key(self, conversation_id: str) -> tuple[bytes, Wrapped]:
        """A fresh data key: (plaintext key, wrapped key as stored)."""

    async def unwrap(self, conversation_id: str, wrapped: Wrapped) -> bytes:
        """The plaintext data key of a stored wrapped key; TamperedData when it cannot be authenticated."""


# ---------------------------------------------------------------------- master keys
@dataclass(frozen=True)
class MasterKeys:
    """The environment's master keys by version, the active version, and the environment (scope) they belong to."""

    keys: dict[str, bytes]
    active: str
    scope: str

    def key_id(self, version: str) -> str:
        return key_id(self.keys[version])


def key_id(master: bytes) -> str:
    """A non-secret fingerprint of a master key (to tell keys apart in logs and stored metadata)."""
    return hmac.new(master, b"sashiai-memory-key-id", hashlib.sha256).hexdigest()[:16]


def parse_master_keys(spec: str, active: str | None, scope: str) -> MasterKeys:
    """'v2:<base64>,v1:<base64>' → MasterKeys. Raises ValueError with a message naming what is wrong (never the key)."""
    if scope not in SCOPES:
        raise ValueError(f"MEMORY_KEY_SCOPE must be one of {', '.join(SCOPES)}")
    keys: dict[str, bytes] = {}
    for entry in [e.strip() for e in (spec or "").split(",") if e.strip()]:
        version, sep, encoded = entry.partition(":")
        version = version.strip()
        if not sep or not _VERSION.match(version):
            raise ValueError("MEMORY_MASTER_KEYS entries must look like '<version>:<base64 key>', e.g. 'v1:…'")
        if version in keys:
            raise ValueError(f"MEMORY_MASTER_KEYS lists version {version!r} twice")
        try:
            raw = base64.b64decode(encoded.strip(), validate=True)
        except ValueError:
            raise ValueError(f"MEMORY_MASTER_KEYS version {version!r} is not valid base64") from None
        if len(raw) != KEY_BYTES:
            raise ValueError(f"MEMORY_MASTER_KEYS version {version!r} must decode to exactly 32 bytes (got {len(raw)})")
        if len(set(raw)) < 16:  # all zeros, repeated patterns, typed text: not a randomly generated key
            raise ValueError(f"MEMORY_MASTER_KEYS version {version!r} does not look randomly generated")
        if raw in keys.values():
            raise ValueError(f"MEMORY_MASTER_KEYS version {version!r} repeats another version's key")
        keys[version] = raw
    if not keys:
        raise ValueError("MEMORY_MASTER_KEYS is empty")
    if active is None:
        if len(keys) > 1:
            raise ValueError("several MEMORY_MASTER_KEYS: set MEMORY_MASTER_KEY_VERSION to the one new data is wrapped with")
        active = next(iter(keys))
    if active not in keys:
        raise ValueError(f"MEMORY_MASTER_KEY_VERSION {active!r} is not in MEMORY_MASTER_KEYS")
    return MasterKeys(keys=keys, active=active, scope=scope)


def _wrap_aad(scope: str, version: str, conversation_id: str) -> bytes:
    return f"sashiai-memory-dek|{ALGORITHM}|{scope}|{version}|{conversation_id}".encode()


class MasterKeyProvider:
    """Envelope encryption with application-managed master keys (no external service)."""

    name = "master-key"

    def __init__(self, master: MasterKeys):
        self.master = master

    @property
    def active_key_id(self) -> str:
        return self.master.key_id(self.master.active)

    def wrap(self, conversation_id: str, key: bytes) -> dict[str, Any]:
        version, scope = self.master.active, self.master.scope
        nonce = os.urandom(12)
        ct = AESGCM(self.master.keys[version]).encrypt(nonce, key, _wrap_aad(scope, version, conversation_id))
        return {"alg": ALGORITHM, "kv": version, "scope": scope, "kid": self.master.key_id(version),
                "nonce": base64.b64encode(nonce).decode(), "ct": base64.b64encode(ct).decode()}  # fmt: skip

    async def new_key(self, conversation_id: str) -> tuple[bytes, dict[str, Any]]:
        key = os.urandom(KEY_BYTES)
        return key, self.wrap(conversation_id, key)

    async def unwrap(self, conversation_id: str, wrapped: Wrapped) -> bytes:
        if isinstance(wrapped, str):
            return self._unwrap_legacy(conversation_id, wrapped)
        if wrapped.get("alg") != ALGORITHM:
            raise TamperedData(f"conversation key uses an unsupported algorithm ({wrapped.get('alg')!r})")
        scope, version = wrapped.get("scope"), wrapped.get("kv")
        if scope != self.master.scope:
            raise TamperedData(f"conversation key belongs to the {scope!r} environment, this server is {self.master.scope!r}")
        if version not in self.master.keys:
            raise TamperedData(f"conversation key was wrapped with master key version {version!r}, which is not configured")
        if wrapped.get("kid") != self.master.key_id(version):
            raise TamperedData(f"master key version {version!r} configured here is not the key this conversation used")
        try:
            return AESGCM(self.master.keys[version]).decrypt(
                base64.b64decode(wrapped["nonce"]), base64.b64decode(wrapped["ct"]),
                _wrap_aad(scope, version, conversation_id),
            )  # fmt: skip
        except (InvalidTag, KeyError, ValueError):
            raise TamperedData("conversation key failed to unwrap") from None

    def _unwrap_legacy(self, conversation_id: str, wrapped: str) -> bytes:
        """'local:<base64>' keys written by the first development builds (associated data: the conversation id).
        Readable with whichever configured master key wrapped them; re-wrap them (scripts/memory_keys.py rewrap)."""
        if not wrapped.startswith("local:"):
            raise TamperedData("conversation key has an unknown format (written by another key provider)")
        raw = base64.b64decode(wrapped[len("local:"):])
        for master in self.master.keys.values():
            try:
                return AESGCM(master).decrypt(raw[:12], raw[12:], conversation_id.encode())
            except InvalidTag:
                continue
        raise TamperedData("legacy conversation key failed to unwrap with every configured master key")

    def needs_rewrap(self, wrapped: Wrapped) -> bool:
        return isinstance(wrapped, str) or wrapped.get("kv") != self.master.active

    async def rewrap(self, conversation_id: str, wrapped: Wrapped) -> dict[str, Any]:
        """The same data key, wrapped with the ACTIVE master key (rotation). Turn payloads are untouched."""
        return self.wrap(conversation_id, await self.unwrap(conversation_id, wrapped))


# ---------------------------------------------------------------------- unwrapped keys in memory
def _slot(conversation_id: str, wrapped: Wrapped) -> str:
    return f"{conversation_id}|{wrapped if isinstance(wrapped, str) else json.dumps(wrapped, sort_keys=True)}"


class DekCache:
    """Unwrapped data keys in process memory only, for `ttl_s` seconds, keyed by conversation and wrapped key."""

    def __init__(self, provider: KeyProvider, ttl_s: float = 300.0, max_entries: int = 1000):
        self.provider = provider
        self._ttl = ttl_s
        self._max = max_entries
        self._keys: OrderedDict[str, tuple[float, bytes]] = OrderedDict()

    async def key(self, conversation_id: str, wrapped: Wrapped) -> bytes:
        slot = _slot(conversation_id, wrapped)
        hit = self._keys.get(slot)
        if hit is not None and time.monotonic() - hit[0] < self._ttl:
            return hit[1]
        key = await self.provider.unwrap(conversation_id, wrapped)
        self.remember(conversation_id, wrapped, key)
        return key

    def remember(self, conversation_id: str, wrapped: Wrapped, key: bytes) -> None:
        slot = _slot(conversation_id, wrapped)
        self._keys[slot] = (time.monotonic(), key)
        self._keys.move_to_end(slot)
        while len(self._keys) > self._max:
            self._keys.popitem(last=False)


def build_key_provider(settings) -> MasterKeyProvider:
    """The environment's master keys from Settings. Raises ValueError (the app does not start) when they are missing
    or invalid: memory never runs without a valid key, and nothing is ever stored unencrypted."""
    spec = settings.memory_master_keys.get_secret_value() if settings.memory_master_keys is not None else ""
    return MasterKeyProvider(parse_master_keys(spec, settings.memory_master_key_version, settings.memory_key_scope))
