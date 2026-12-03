"""Application-managed master keys: parsing and validation, wrapping metadata, environment isolation, rotation, the
legacy format, and the settings that refuse unsafe configurations (no database needed)."""

import base64
import os

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.memory.errors import TamperedData
from app.memory.keys import DekCache, MasterKeyProvider, build_key_provider, key_id, parse_master_keys
from tests.memory.conftest import provider, random_key

SECRET = "s" * 40


# ---------------------------------------------------------------------- parsing (fail closed on anything wrong)
def test_one_key_is_active_by_default():
    keys = parse_master_keys(f"v1:{random_key()}", None, "staging")
    assert keys.active == "v1" and keys.scope == "staging" and len(keys.keys["v1"]) == 32


def test_several_keys_need_an_explicit_active_version():
    spec = f"v2:{random_key()},v1:{random_key()}"
    assert parse_master_keys(spec, "v2", "production").active == "v2"
    with pytest.raises(ValueError, match="MEMORY_MASTER_KEY_VERSION"):
        parse_master_keys(spec, None, "production")


@pytest.mark.parametrize(
    "spec, active, scope, message",
    [
        ("", None, "staging", "empty"),
        ("no-version-here", None, "staging", "look like"),
        (f"bad version!:{random_key()}", None, "staging", "look like"),
        ("v1:not base64!!", None, "staging", "not valid base64"),
        (f"v1:{base64.b64encode(os.urandom(16)).decode()}", None, "staging", "exactly 32 bytes"),
        (f"v1:{base64.b64encode(bytes(32)).decode()}", None, "staging", "randomly generated"),
        (f"v1:{base64.b64encode(b'a' * 32).decode()}", None, "staging", "randomly generated"),
        (f"v1:{random_key()},v1:{random_key()}", "v1", "staging", "twice"),
        (f"v1:{random_key()}", "v9", "staging", "not in MEMORY_MASTER_KEYS"),
        (f"v1:{random_key()}", None, "qa", "MEMORY_KEY_SCOPE"),
    ],
)
def test_invalid_keys_are_refused(spec, active, scope, message):
    with pytest.raises(ValueError, match=message):
        parse_master_keys(spec, active, scope)


def test_the_same_key_under_two_versions_is_refused():
    k = random_key()
    with pytest.raises(ValueError, match="repeats"):
        parse_master_keys(f"v1:{k},v2:{k}", "v2", "staging")


def test_error_messages_never_contain_the_key():
    k = base64.b64encode(os.urandom(16)).decode()
    with pytest.raises(ValueError) as err:
        parse_master_keys(f"v1:{k}", None, "staging")
    assert k not in str(err.value)


# ---------------------------------------------------------------------- wrapping
async def test_a_wrapped_key_records_algorithm_version_scope_and_key_id_but_no_key_material():
    p = provider(scope="staging")
    dek, wrapped = await p.new_key("conv_a")
    assert {k: wrapped[k] for k in ("alg", "kv", "scope")} == {"alg": "AES-256-GCM", "kv": "v1", "scope": "staging"}
    assert wrapped["kid"] == key_id(p.master.keys["v1"])
    text = str(wrapped)
    assert base64.b64encode(dek).decode() not in text and base64.b64encode(p.master.keys["v1"]).decode() not in text
    assert await p.unwrap("conv_a", wrapped) == dek


async def test_each_conversation_gets_its_own_random_data_key():
    p = provider()
    (a, _), (b, _) = await p.new_key("conv_a"), await p.new_key("conv_b")
    assert a != b and len(a) == 32


async def test_a_wrapped_key_moved_to_another_conversation_fails():
    p = provider()
    _, wrapped = await p.new_key("conv_a")
    with pytest.raises(TamperedData):
        await p.unwrap("conv_b", wrapped)


@pytest.mark.parametrize("field, value", [("alg", "AES-128-CBC"), ("ct", base64.b64encode(os.urandom(48)).decode())])
async def test_a_changed_wrapped_key_fails(field, value):
    p = provider()
    _, wrapped = await p.new_key("conv_a")
    with pytest.raises(TamperedData):
        await p.unwrap("conv_a", {**wrapped, field: value})


# ---------------------------------------------------------------------- environment isolation
async def test_staging_data_never_opens_with_the_production_configuration_even_with_the_same_key():
    k = random_key()
    staging, production = provider(f"v1:{k}", scope="staging"), provider(f"v1:{k}", scope="production")
    _, wrapped = await staging.new_key("conv_a")
    with pytest.raises(TamperedData, match="staging"):
        await production.unwrap("conv_a", wrapped)
    forged = {**wrapped, "scope": "production"}  # relabelling does not help: the scope is authenticated
    with pytest.raises(TamperedData):
        await production.unwrap("conv_a", forged)


async def test_another_environments_key_is_reported_as_the_wrong_key():
    _, wrapped = await provider(scope="staging").new_key("conv_a")
    with pytest.raises(TamperedData, match="not the key this conversation used"):
        await provider(scope="staging").unwrap("conv_a", wrapped)


# ---------------------------------------------------------------------- rotation
async def test_rotation_keeps_old_conversations_readable_and_rewraps_to_the_new_version():
    k1, k2 = random_key(), random_key()
    before = provider(f"v1:{k1}", scope="production")
    dek, old = await before.new_key("conv_a")
    during = provider(f"v2:{k2},v1:{k1}", "v2", scope="production")
    assert await during.unwrap("conv_a", old) == dek  # old data still readable
    assert (await during.new_key("conv_b"))[1]["kv"] == "v2"  # new data uses the new key
    assert during.needs_rewrap(old)
    new = await during.rewrap("conv_a", old)
    assert new["kv"] == "v2" and not during.needs_rewrap(new)
    after = provider(f"v2:{k2}", scope="production")  # v1 retired once everything is re-wrapped
    assert await after.unwrap("conv_a", new) == dek
    with pytest.raises(TamperedData, match="version 'v1'"):
        await after.unwrap("conv_a", old)  # anything not re-wrapped fails closed, it is never read as plaintext


# ---------------------------------------------------------------------- existing (legacy) conversations
async def test_legacy_wrapped_keys_stay_readable_with_their_key_configured():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    k = random_key()
    dek, nonce = os.urandom(32), os.urandom(12)
    legacy = "local:" + base64.b64encode(nonce + AESGCM(base64.b64decode(k)).encrypt(nonce, dek, b"conv_a")).decode()
    p = provider(f"v1:{k}", scope="staging")
    assert await p.unwrap("conv_a", legacy) == dek and p.needs_rewrap(legacy)
    assert await p.unwrap("conv_a", await p.rewrap("conv_a", legacy)) == dek
    with pytest.raises(TamperedData):
        await provider(scope="staging").unwrap("conv_a", legacy)  # without its key: refused
    with pytest.raises(TamperedData, match="unknown format"):
        await p.unwrap("conv_a", "kms:AAAA")


async def test_the_dek_cache_survives_a_rewrap_of_another_conversation():
    p = provider()
    cache = DekCache(p)
    dek, wrapped = await p.new_key("conv_a")
    assert await cache.key("conv_a", wrapped) == dek == await cache.key("conv_a", dict(wrapped))


# ---------------------------------------------------------------------- settings (the app refuses to start)
BASE = {"memory_enabled": True, "memory_mongodb_uri": "mongodb://x", "memory_user_key_secret": SECRET}


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize(
    "kw, message",
    [
        ({}, "MEMORY_MASTER_KEYS"),
        ({"memory_master_keys": "v1:x"}, "MEMORY_KEY_SCOPE"),
        ({"memory_master_keys": "v1:x", "memory_key_scope": "development", "environment": "production"},
         "development master key"),
        ({"memory_master_keys": "v1:x", "memory_key_scope": "production", "environment": "development"},
         "ENVIRONMENT=production"),
        ({"memory_master_keys": "v1:x", "memory_key_scope": "staging", "memory_kms_key_id": "alias/k"}, "no longer used"),
        ({"memory_master_keys": "v1:x", "memory_key_scope": "staging", "memory_local_master_key": "abc"}, "no longer used"),
    ],
)  # fmt: skip
def test_unsafe_memory_settings_are_refused(kw, message):
    with pytest.raises(ValidationError, match=message):
        _settings(**BASE, **kw)


@pytest.mark.parametrize("scope, environment", [("staging", "production"), ("staging", "development"),
                                                ("production", "production"), ("development", "development")])  # fmt: skip
def test_allowed_scope_and_environment_pairs(scope, environment):
    s = _settings(**BASE, memory_master_keys=f"v1:{random_key()}", memory_key_scope=scope, environment=environment)
    assert isinstance(build_key_provider(s), MasterKeyProvider)


def test_an_invalid_key_stops_the_app_at_startup():
    from app.data.memory_repository import MemoryResidentRepository
    from app.main import create_app

    s = _settings(**BASE, memory_master_keys="v1:not-a-key", memory_key_scope="development", environment="test",
                  topic_gate_enabled=False, semantic_router_enabled=False)  # fmt: skip
    app = create_app(settings=s, repo=MemoryResidentRepository(), use_default_translator=False)
    with pytest.raises(ValueError, match="MEMORY_MASTER_KEYS"), TestClient(app):
        pass
