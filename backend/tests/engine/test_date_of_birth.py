"""Date of birth (decision 2026-12-04): a resident detail, one resident at a time, for callers with resident details.

Also the generic answer for a shown field without code of its own, and the "can't answer <the user's words>" reply when
the model declines without listing what it cannot answer."""

import json

import pytest

from app.auth.guard import AccessDenied, check_plan, use_principal
from app.data.memory_repository import MemoryResidentRepository
from app.data.repository import list_view
from app.data.resident_view import ResidentView
from app.engine.executor import ExecutionData
from app.engine.responder import build_response
from app.engine.service import QueryService
from app.schema.plan import QueryPlan
from tests.auth.test_auth import LIST_ONLY, NURSE
from tests.conftest import FakeTranslator
from tests.repositories.test_lookup_efficiency import RESIDENT, RecordingRepository

DOB_PLAN = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["date_of_birth"]}}


def _repo(dob: str | None = "1943-05-12", staff_scoped: bool = False) -> MemoryResidentRepository:
    records = json.load(open("tests/data/residents.json", encoding="utf-8"))
    for r in records:
        if r["residentId"] == "RES-1001" and dob is not None:
            r["dateOfBirth"] = dob
        if r["residentId"] == "RES-1002":
            r["dateOfBirth"] = "1938-11-02"
        if staff_scoped:  # as in tests/auth: s-nurse is assigned RES-1001 and RES-1004 only
            r["facilityId"] = "FAC-A"
            r["assignedStaff"] = ["s-nurse"] if r["residentId"] in ("RES-1001", "RES-1004") else []
    return MemoryResidentRepository(records=records)


async def _service(settings, plans: dict | None = None, **repo_kwargs):
    fake = FakeTranslator(plans or {})
    service = QueryService(_repo(**repo_kwargs), fake, settings)
    await service.refresh_vocabulary()
    return service, fake


# ---------------------------------------------------------------- the schema maps birthDate → dateOfBirth
async def test_view_maps_birth_date_to_a_date_of_birth_text():
    expr = ResidentView().fields["dateOfBirth"]["$switch"]
    assert {"$eq": [{"$type": "$birthDate"}, "date"]} in [b["case"] for b in expr["branches"]]
    assert expr["default"] is None  # anything that is not a date is "not recorded", never a guess
    repo = RecordingRepository()
    await repo.find_by_ids(["RES-1001"])
    assert "dateOfBirth" in json.dumps(repo.pipelines[0])


# ---------------------------------------------------------------- answers
@pytest.mark.parametrize("question", ["What is Eleanor Vance's date of birth?", "what is the dob of Eleanor Vance",
                                      "When is Eleanor Vance's birthday?"])  # fmt: skip
async def test_date_of_birth_is_answered_for_one_resident(settings, question):
    service, fake = await _service(settings, {q: DOB_PLAN for q in [question.replace("Eleanor Vance", "resident_1")]})
    r = await service.handle(question)
    spot = r["response"]["attributeSpotlight"]
    assert spot["attribute"] == "date_of_birth" and spot["label"] == "Date of Birth" and spot["value"] == "1943-05-12"


async def test_unrecorded_date_of_birth_says_so(settings):
    service, _ = await _service(settings, {"What is resident_1's date of birth?": DOB_PLAN}, dob=None)
    r = await service.handle("What is Eleanor Vance's date of birth?")
    assert r["response"]["attributeSpotlight"]["value"] == "not recorded"


def test_a_shown_field_without_code_of_its_own_is_answered_from_the_schema():
    """The generic answer: label and value from the registry (date of birth has no hand-written branch)."""
    row = {**RESIDENT, "dateOfBirth": "1943-05-12"}
    plan = QueryPlan.model_validate({"action": "lookup", "lookup": {"residents": ["RES-1001"], "attributes": ["date_of_birth"]}})
    r = build_response(plan, ExecutionData(total=88, matched=1, rows=[row], looked_up=[row]))
    assert r["attributeSpotlight"] == {"attribute": "date_of_birth", "label": "Date of Birth", "value": "1943-05-12",
                                       "supportingDetail": "Date of Birth of Eleanor Vance."}  # fmt: skip
    assert "555-0192" not in str(r)  # only the asked fact


# ---------------------------------------------------------------- one resident at a time
def test_date_of_birth_never_appears_in_a_bulk_row():
    assert "dateOfBirth" not in list_view({**RESIDENT, "dateOfBirth": "1943-05-12"})


async def test_a_list_of_dates_of_birth_is_refused(settings):
    plan = {"action": "list", "filters": {"care_type": {"include": ["memory_care"]}}, "fields": ["date_of_birth"]}
    service, _ = await _service(settings, {"list memory care residents with their date of birth": plan})
    r = await service.handle("list memory care residents with their date of birth")
    assert r["response"]["needsClarification"] and r["mcpCall"] is None
    assert "1943-05-12" not in json.dumps(r) and "one resident at a time" in r["response"]["summaryText"]


# ---------------------------------------------------------------- who may see it
def test_date_of_birth_needs_resident_details():
    plan = QueryPlan.model_validate({"action": "lookup", "lookup": {"residents": ["RES-1001"], "attributes": ["date_of_birth"]}})
    with use_principal(LIST_ONLY), pytest.raises(AccessDenied) as exc:
        check_plan(plan)
    assert exc.value.capability == "resident_details"
    with use_principal(NURSE):
        check_plan(plan)


async def test_a_residents_list_user_is_refused_before_the_model(settings):
    service, fake = await _service(settings, staff_scoped=True)
    r = await service.handle("What is Eleanor Vance's date of birth?", principal=LIST_ONLY)
    assert fake.calls == [] and r["authorization"]["capability"] == "resident_details"
    assert "1943" not in json.dumps(r)


async def test_staff_see_only_their_residents_date_of_birth(settings):
    plans = {"What is resident_1's date of birth?": DOB_PLAN}
    service, _ = await _service(settings, plans, staff_scoped=True)
    mine = await service.handle("What is Eleanor Vance's date of birth?", principal=NURSE)  # assigned
    other = await service.handle("What is Arthur Pendleton's date of birth?", principal=NURSE)  # not assigned
    assert mine["response"]["attributeSpotlight"]["value"] == "1943-05-12"
    assert "1938-11-02" not in json.dumps(other)


# ---------------------------------------------------------------- the model declines without diagnostics
async def test_model_decline_without_diagnostics_names_the_users_words(settings):
    declined = {"request_ir": {
        "action": "unsupported", "action_status": "supported", "action_evidence": "preferred language",
        "where": None, "unsupported": [], "unresolved": [], "ambiguous": [], "message": "not stored",
    }}  # fmt: skip
    service, fake = await _service(settings, {"What is resident_1's preferred language?": declined})
    r = await service.handle("What is Eleanor Vance's preferred language?")
    assert len(fake.calls) == 1 and r["response"]["needsClarification"]
    assert r["response"]["summaryText"].startswith('The resident records can\'t answer "preferred language"')
    assert "not stored" not in r["response"]["summaryText"]  # the model's own wording never reaches the user
