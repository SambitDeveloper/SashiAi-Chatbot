"""A stopped question inside the pipeline: cancelling the task stops whatever it awaits (the model, a model slot, a
data read), no later model call (retry, phrasing) starts, and the stop is counted and logged without question text.
Bedrock is replaced by an httpx MockTransport: the existing httpx cancellation is what stops the HTTP call."""

import asyncio
import logging

import httpx
import pytest

from app.data.memory_repository import MemoryResidentRepository
from app.engine.service import QueryService
from app.llm.bedrock_translator import BedrockTranslator
from app.llm.translator import TranslationRequest
from tests.conftest import FakeTranslator
from tests.llm.test_bedrock_translator import CTX, ok_response
from tests.llm.test_bedrock_translator import settings as bedrock_settings

QUESTION = "Which residents in Garden Terrace need extra help today?"


class SlowModel(FakeTranslator):
    def __init__(self):
        super().__init__({})
        self.started = asyncio.Event()

    async def translate(self, request, timeout=None):
        self.calls.append({"question": request.masked_question})
        self.started.set()
        await asyncio.sleep(30)
        raise AssertionError("never reached: the question is stopped")


async def _service(settings, model, repo=None) -> QueryService:
    svc = QueryService(repo or MemoryResidentRepository(), model, settings)
    await svc.refresh_vocabulary()
    return svc


async def test_a_stop_during_the_model_call_starts_no_retry_and_is_counted_and_logged(settings, caplog):
    model = SlowModel()
    svc = await _service(settings, model)
    with caplog.at_level(logging.INFO, logger="app.engine.service"):
        task = asyncio.create_task(svc.handle(QUESTION))
        await asyncio.wait_for(model.started.wait(), 5)
        task.cancel("user")
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(model.calls) == 1  # no retry, no phrasing call
    assert svc.stats.cancelled == 1
    cancelled = [r for r in caplog.records if r.getMessage() == "query cancelled"]
    assert len(cancelled) == 1
    rec = cancelled[0]
    assert rec.source == "user" and rec.stage == "local_model" and rec.model_calls_attempted == 0
    steps = [r for r in caplog.records if getattr(r, "step_name", None) == "finished"]
    assert steps and steps[-1].status == "cancelled"
    for r in caplog.records:  # never the question text, in any line
        assert "Garden Terrace" not in r.getMessage() and "Garden Terrace" not in str(r.__dict__)


async def test_a_stop_while_waiting_for_a_model_slot_never_calls_the_model():
    sent: list = []
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        await release.wait()
        return ok_response('{"action": "count"}')

    s = bedrock_settings(llm_max_concurrency=1)
    client = httpx.AsyncClient(base_url=s.bedrock_endpoint, transport=httpx.MockTransport(handler))
    translator = BedrockTranslator(s, client=client)
    req = TranslationRequest("how many active residents", "2026-11-19", CTX)
    first = asyncio.create_task(translator._post({"messages": []}, 10))  # holds the only slot
    while not sent:
        await asyncio.sleep(0.01)
    second = asyncio.create_task(translator.translate(req, timeout=10))  # waits for the slot
    await asyncio.sleep(0.05)
    second.cancel("user")
    with pytest.raises(asyncio.CancelledError):
        await second
    assert len(sent) == 1  # the stopped question never reached the model
    release.set()
    await first
    assert translator._slots._value == 1  # no slot leaked


async def test_a_stop_during_the_bedrock_http_call_releases_the_slot():
    entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.sleep(30)
        return ok_response('{"action": "count"}')

    s = bedrock_settings(llm_max_concurrency=1)
    client = httpx.AsyncClient(base_url=s.bedrock_endpoint, transport=httpx.MockTransport(handler))
    translator = BedrockTranslator(s, client=client)
    task = asyncio.create_task(translator.translate(TranslationRequest("q", "2026-11-19", CTX), timeout=60))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel("user")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert translator._slots._value == 1


class SlowRepo(MemoryResidentRepository):
    def __init__(self):
        super().__init__()
        self.reading = asyncio.Event()

    async def count(self, *args, **kwargs):
        self.reading.set()
        await asyncio.sleep(30)
        raise AssertionError("never reached: the question is stopped")


async def test_a_stop_during_the_data_read_stops_it(settings, caplog):
    plan = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    repo = SlowRepo()
    svc = await _service(settings, FakeTranslator({"How many residents are active?": plan}), repo)
    with caplog.at_level(logging.INFO, logger="app.engine.service"):
        task = asyncio.create_task(svc.handle("How many residents are active?"))
        await asyncio.wait_for(repo.reading.wait(), 5)
        task.cancel("disconnect")
        with pytest.raises(asyncio.CancelledError):
            await task
    rec = next(r for r in caplog.records if r.getMessage() == "query cancelled")
    assert rec.source == "disconnect" and rec.stage == "execute_query"
    assert rec.model_calls_attempted == 1 and rec.tokens_consumed > 0  # the completed model call is reported
    assert svc.stats.cancelled == 1


async def test_an_unstopped_question_is_unaffected(settings):
    plan = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    svc = await _service(settings, FakeTranslator({"How many residents are active?": plan}))
    r = await svc.handle("How many residents are active?")
    assert r["response"]["count"] == 68 and svc.stats.cancelled == 0
