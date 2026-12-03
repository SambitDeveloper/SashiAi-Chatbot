"""The API with conversation memory on: the owner comes from the access token (never the browser), POST /api/query
stores each message once per request_id, GET /api/conversation returns the caller's own conversation."""

import base64
import json
import os
import secrets

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pymongo import MongoClient

from app.api.routes import forward_credentials
from app.data.memory_repository import MemoryResidentRepository
from app.main import create_app
from tests.conftest import FakeTranslator, PinnedDateSettings
from tests.memory.conftest import MONGO_URI, needs_mongo

pytestmark = needs_mongo
PLANS = {"Who is resident_1?": {"action": "lookup", "lookup": {"residents": ["resident_1"]}},
         "What is resident_1's room number?": {"action": "lookup", "lookup": {"residents": ["resident_1"],
                                                                             "attributes": ["room_number"]}}}  # fmt: skip


def _jwt(sub: str) -> str:
    part = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"h.{part}.s"


@pytest.fixture
def api():
    database = f"memtest_{secrets.token_hex(4)}"
    settings = PinnedDateSettings(
        _env_file=None, environment="test", topic_gate_enabled=False, semantic_router_enabled=False,
        memory_enabled=True, memory_mongodb_uri=MONGO_URI, memory_database=database, memory_user_key_secret="k" * 40,
        memory_master_keys=f"v1:{base64.b64encode(os.urandom(32)).decode()}", memory_key_scope="development",
    )  # fmt: skip
    app = create_app(settings=settings, repo=MemoryResidentRepository(), translator=FakeTranslator(PLANS),
                     use_default_translator=False)  # fmt: skip
    user = {"sub": "sub-priya"}

    async def signed_in(request: Request) -> None:  # what the UI sends; snf_mcp has verified it in production
        request.state.credentials = (_jwt(user["sub"]), "FAC-A")

    app.dependency_overrides[forward_credentials] = signed_in
    with TestClient(app) as client:
        yield client, user
    MongoClient(MONGO_URI).drop_database(database)


def test_a_conversation_through_the_api(api):
    client, _ = api
    r = client.post("/api/query", json={"query": "Who is Eleanor Vance?", "request_id": "req-00000001"})
    assert r.status_code == 200 and r.json()["conversation"]["saved"] is True
    r = client.post("/api/query", json={"query": "What is her room number?", "request_id": "req-00000002"})
    assert r.json()["conversation"]["resolved"] == [{"kind": "resident", "label": "Eleanor Vance"}]
    history = client.get("/api/conversation").json()
    assert [t["question"] for t in history["turns"]] == ["Who is Eleanor Vance?", "What is her room number?"]
    assert history["enabled"] is True and history["hasMore"] is False


def test_retry_and_reuse_of_a_request_id(api):
    client, _ = api
    first = client.post("/api/query", json={"query": "Who is Eleanor Vance?", "request_id": "req-00000001"}).json()
    again = client.post("/api/query", json={"query": "Who is Eleanor Vance?", "request_id": "req-00000001"})
    assert again.status_code == 200 and again.json()["response"] == first["response"]
    reused = client.post("/api/query", json={"query": "How many residents?", "request_id": "req-00000001"})
    assert reused.status_code == 422
    assert len(client.get("/api/conversation").json()["turns"]) == 1


def test_each_user_sees_only_their_own_conversation(api):
    client, user = api
    client.post("/api/query", json={"query": "Who is Eleanor Vance?", "request_id": "req-00000001"})
    user["sub"] = "sub-ravi"  # another login on the same browser
    assert client.get("/api/conversation").json()["turns"] == []
    r = client.post("/api/query", json={"query": "What is her room number?", "request_id": "req-00000002"})
    assert r.json()["response"]["summaryText"] == "Who do you mean? Please say their name."


def test_request_id_format_is_validated(api):
    client, _ = api
    assert client.post("/api/query", json={"query": "hi", "request_id": "bad id!"}).status_code == 400
