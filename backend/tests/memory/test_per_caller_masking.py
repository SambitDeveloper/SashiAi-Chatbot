"""Per-user data (snf_mcp): the shared name index is EMPTY (names load per caller with their first request), so
masking and back-reference detection must use the caller's own names. Regression for "When was he admitted?" sending
"Jon Smith" to the model in plain text, and for "his" being bound to an earlier person although the same question
names someone. The fake model fails on any question it has no plan for: a real name reaching it fails the test."""

from datetime import UTC, datetime

import pytest
import yaml

from app.data.memory_repository import MemoryResidentRepository
from app.data.repository import Vocabulary
from app.engine.service import QueryService
from app.engine.turn import TurnRecord
from app.memory.models import Mention, RecentTurn, TurnPayload
from app.memory.references import BackReferenceResolver
from app.schema import INTENT_ROUTES_FILE
from tests.conftest import FakeTranslator

ELEANOR = Mention("resident", "RES-1001", "Eleanor Vance")
ARTHUR = Mention("resident", "RES-1002", "Arthur Pendleton")
ADMITTED = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["admission_date"]}}
ROOM_AND_AGE = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["room_number", "age"]}}


class PerCallerRepo(MemoryResidentRepository):
    """Like SnfMcpRepository: every user's data is their own, and outside a request there are no names at all."""

    per_caller = True
    serving = False

    async def vocabulary(self) -> Vocabulary:
        return await super().vocabulary() if self.serving else Vocabulary()


@pytest.fixture
async def service(settings):
    model = FakeTranslator({"When was resident_1 admitted?": ADMITTED,
                            "What is resident_1's room and her age?": ROOM_AND_AGE})  # fmt: skip
    repo = PerCallerRepo()
    svc = QueryService(repo, model, settings)
    await svc.refresh_vocabulary()  # at startup: no request, so no names
    assert svc._index.display_by_id == {}  # the situation that hid the bug
    repo.serving = True
    return svc, model


def _binder(window):
    resolver = BackReferenceResolver(yaml.safe_load(INTENT_ROUTES_FILE.read_text(encoding="utf-8")))
    return lambda q, probe, index: resolver.bind(q, probe, index, window)


def _turn(*mentions):
    counts = {}
    for m in mentions:
        counts[m.kind] = counts.get(m.kind, 0) + 1
    return RecentTurn(seq=1, created_at=datetime.now(UTC),
                      payload=TurnPayload(question="q", result={}, mentions=list(mentions), mention_counts=counts))  # fmt: skip


async def test_typed_names_are_masked_with_the_callers_own_names(service):
    svc, model = service
    await svc.handle("When was Eleanor Vance admitted?")
    assert model.calls and all("Eleanor" not in c["question"] for c in model.calls)
    assert model.calls[0]["question"] == "When was resident_1 admitted?"


async def test_a_bound_pronoun_reaches_the_model_as_a_placeholder(service):
    svc, model = service
    record = TurnRecord(bind=_binder([_turn(ELEANOR)]))
    await svc.handle("When was he admitted?", record=record)
    assert record.bound == [ELEANOR.as_dict()]
    assert model.calls[0]["question"] == "When was resident_1 admitted?"  # never "Eleanor Vance"
    assert all("Eleanor" not in c["question"] for c in model.calls)
    assert ("resident", "RES-1001") in record.named  # the placeholder stands for exactly the bound resident


async def test_a_pronoun_after_a_name_in_the_same_question_is_not_bound_to_an_earlier_person(service):
    svc, model = service
    record = TurnRecord(bind=_binder([_turn(ARTHUR)]))  # the earlier turn was about Arthur Pendleton
    await svc.handle("What is Eleanor Vance's room and her age?", record=record)
    assert record.bound == []  # "her" is Eleanor Vance, named in this question
    asked = model.calls[-1]["question"]
    assert asked == "What is resident_1's room and her age?" and "Arthur" not in asked
