"""Golden snapshot (schema-driven refactor, phase 0): what the chatbot answers TODAY, recorded once before the refactor
and compared on every run, so each phase can prove it changed no answer.

Recorded with the REAL fast path (the local intent encoder in .models) and, for questions it routes to the model, a
stand-in model that returns the gold plan of that question (so the model-plan path is covered without Bedrock):
- every gold-benchmark question (tests/data/gold_questions.py, every paraphrase) through the whole service, as admin;
- every gold plan executed directly against the test data (the data layer alone);
- staff questions (assigned residents only, permission gates) and the bed and transport questions.

Regenerate ONLY when a change of answer is intended and reviewed:  GOLDEN_UPDATE=1 pytest tests/test_golden_snapshot.py
"""

import dataclasses
import json
import os
from pathlib import Path

import pytest

from app.auth.policy import norm_module
from app.auth.principal import Principal
from app.data.memory_repository import MemoryResidentRepository
from app.engine.executor import execute
from app.engine.service import QueryService
from app.llm.translator import TranslatorUnavailable
from app.nlu.intent_router import SemanticIntentRouter
from app.schema.plan import QueryPlan
from tests.conftest import FakeTranslator
from tests.data.gold_questions import GOLD
from tests.engine.test_collections import Repo as CollectionRepo

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "golden_snapshot.json"
MODELS_DIR = Path(__file__).resolve().parents[2] / ".models"
pytestmark = pytest.mark.skipif(not MODELS_DIR.exists(), reason="intent encoder not downloaded (.models)")
_ROUTER = None


def _router() -> SemanticIntentRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = SemanticIntentRouter(cache_dir=str(MODELS_DIR))
        _ROUTER.load()
    return _ROUTER
ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")
ALL = ["Residents", "residents-list", "resident-details", "Contact Management", "Staff", "Access Management",
       "Transport", "transport-requests"]  # fmt: skip
NURSE = Principal(kind="staff", id="s-nurse", facility_id="FAC-A", scope_key="s-nurse",
                  modules=frozenset(norm_module(m) for m in ALL))  # fmt: skip
LIST_ONLY = Principal(kind="staff", id="s-list", facility_id="FAC-A", scope_key="s-nurse",
                      modules=frozenset(norm_module(m) for m in ["Residents", "residents-list"]))  # fmt: skip
STAFF_QUESTIONS = [
    "How many residents are active?", "List all residents", "Residents by status", "Residents by care type",
    "Who is the oldest resident?", "What is the average age of residents?", "Tell me about Eleanor Vance",
    "What is Eleanor Vance's room number?", "Who is on Harold Finch's care team?", "How many nurses are there?",
    "List the residents in memory care", "How many residents were admitted last month?",
]  # fmt: skip
BED_QUESTIONS = [
    "How many beds are there?", "How many beds are available?", "What is the bed occupancy?",
    "Occupancy rate", "List available beds", "Available beds by room", "Rooms with an available bed",
    "How many Medicare beds are occupied?", "Is room 101 occupied?", "How many beds in room 102?",
    "Which rooms have more than one available bed?",
]  # fmt: skip
TRANSPORT_QUESTIONS = [  # no relative days: the transport path reads the real clock
    "How many rides are pending?", "How many transport requests?", "Rides by status", "Rides by destination",
    "Unassigned rides", "How many round trip rides?", "How many rides does Eleanor Vance have?",
    "List rides for Eleanor Vance", "Which drivers have rides?", "How many rides were cancelled?",
]  # fmt: skip
VOLATILE = {"queryId", "timestamp", "pipelineLatencyMs", "executionTimeMs", "id"}


def _stable(value):
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


class SnapshotRepo(MemoryResidentRepository):
    """The 88 test residents (all in FAC-A, s-nurse assigned to RES-1001 and RES-1004) plus beds and rides."""

    collection_documents = CollectionRepo.collection_documents  # beds and rides, as the Care App stores them

    def __init__(self):
        super().__init__()
        for r in self._records:
            r["facilityId"] = "FAC-A"
            r["assignedStaff"] = ["s-nurse"] if r["residentId"] in ("RES-1001", "RES-1004") else []


class GoldModel(FakeTranslator):
    """The gold plan for a question it knows; any other question: the model is unavailable (never an error)."""

    async def translate(self, request, timeout=None):
        if request.masked_question.lower() not in self.plans:
            raise TranslatorUnavailable("connection")
        return await super().translate(request)


async def _answers(settings, principal, questions, plans: dict[str, dict] | None = None) -> dict:
    """`plans`: question → the plan the stand-in model returns for it (masked as the service masks it); a question
    without one gets the model-unavailable answer."""
    probe = QueryService(SnapshotRepo(), None, settings)
    await probe.refresh_vocabulary()
    masked = {probe.index.mask(q).text: plan for q, plan in (plans or {}).items()}
    model = GoldModel(masked)
    service = QueryService(SnapshotRepo(), model, settings, intent_router=_router())
    await service.refresh_vocabulary()
    out = {}
    for q in questions:
        r = await service.handle(q, principal=principal)
        out[q] = _stable({k: r.get(k) for k in ("tier", "interpretation", "response", "policy", "intent", "authorization")})
    return out


async def _snapshot(settings) -> dict:
    gold_plans = {q: item["plan"] for item in GOLD for q in item["q"]}
    questions = list(gold_plans)
    repo = SnapshotRepo()
    plans = {}
    for item in GOLD:
        data = await execute(QueryPlan.model_validate(item["plan"]), repo)
        recorded = {k: v for k, v in dataclasses.asdict(data).items() if v is not None}  # a new optional field is no change
        plans[str(item["id"])] = json.loads(json.dumps(recorded, default=str))
    return {
        "gold_answers_admin": await _answers(settings, ADMIN, questions, gold_plans),
        "gold_plans_executed": plans,
        "staff_answers": await _answers(settings, NURSE, STAFF_QUESTIONS),
        "staff_list_only_answers": await _answers(settings, LIST_ONLY, STAFF_QUESTIONS),
        "bed_answers": await _answers(settings, ADMIN, BED_QUESTIONS),
        "transport_answers_admin": await _answers(settings, ADMIN, TRANSPORT_QUESTIONS),
        "transport_answers_staff": await _answers(settings, LIST_ONLY, TRANSPORT_QUESTIONS[:2]),  # no permission
    }


async def test_answers_match_the_golden_snapshot(settings):
    current = json.loads(json.dumps(await _snapshot(settings), default=str))
    if os.environ.get("GOLDEN_UPDATE") == "1" or not SNAPSHOT.exists():
        SNAPSHOT.write_text(json.dumps(current, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        pytest.skip("golden snapshot written")
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    changed = [f"{part}: {key}" for part in recorded for key in recorded[part]
               if recorded[part][key] != current.get(part, {}).get(key)]  # fmt: skip
    missing = [part for part in current if part not in recorded]
    assert not changed and not missing, f"{len(changed)} answers changed: {changed[:20]} {missing}"
