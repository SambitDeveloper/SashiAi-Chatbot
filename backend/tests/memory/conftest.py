"""Fixtures for memory tests that need MongoDB. Set MEMORY_TEST_MONGODB_URI (e.g. mongodb://127.0.0.1:27019) to run
them; each test gets its own database, dropped afterwards. Without it they are skipped."""

import base64
import os
import secrets

import pytest
from pymongo import AsyncMongoClient

from app.memory.keys import DekCache, MasterKeyProvider, parse_master_keys
from app.memory.store import ConversationStore

MONGO_URI = os.environ.get("MEMORY_TEST_MONGODB_URI")
needs_mongo = pytest.mark.skipif(not MONGO_URI, reason="MEMORY_TEST_MONGODB_URI not set (no MongoDB for memory tests)")


def random_key() -> str:
    return base64.b64encode(os.urandom(32)).decode()


def provider(spec: str | None = None, active: str | None = None, scope: str = "development") -> MasterKeyProvider:
    """A master-key provider; `spec` like 'v2:<key>,v1:<key>' (default: one fresh random v1 key)."""
    return MasterKeyProvider(parse_master_keys(spec or f"v1:{random_key()}", active, scope))


@pytest.fixture
def deks() -> DekCache:
    return DekCache(provider())


@pytest.fixture
async def store():
    name = f"memtest_{secrets.token_hex(4)}"
    s = ConversationStore(MONGO_URI, name, timeout_s=5, retention_days=5, lease_s=60)
    await s.connect()
    yield s
    client = AsyncMongoClient(MONGO_URI)
    await client.drop_database(name)
    await client.close()
    await s.close()
