"""Authorization guardrails (app/auth; design "SashiAI Chatbot — Authorization Guardrails", threat matrix).

Fixture: the 88 fictional residents, all moved to facility FAC-A; the staff member "s-nurse" is assigned to
RES-1001 (Eleanor Vance) and RES-1004 (Harold Finch) only. Model plans come from FakeTranslator: a question that
must be refused before the model has NO fake plan, so any model call fails the test.
"""

import asyncio
import inspect
from datetime import date

import pytest
import yaml

from app.auth.gate import check_question
from app.auth.guard import AccessDenied, check_plan, required_capabilities, use_principal
from app.auth.identity import AuthError, principal_from_caller
from app.auth.policy import access_policy, norm_module, resolve_ref
from app.auth.principal import SYSTEM, Principal, readable_modules
from app.data.memory_repository import MemoryResidentRepository
from app.domain import scope
from app.engine.grounding import check_plan as ground_plan
from app.engine.grounding import scan_question
from app.engine.resolver import resolve_plan
from app.engine.service import QueryService, _session_cache_key
from app.nlu.intent_router import DEFAULT_ROUTES_FILE
from app.nlu.projection import ProjectionDetector
from app.nlu.references import ReferenceResolver
from app.nlu.request_ir import request_ir_from_plan
from app.nlu.vocabulary import EntityIndex
from app.schema.plan import Filters, QueryPlan
from tests.conftest import FakeTranslator

ALL = ["Residents", "residents-list", "resident-details", "Contact Management", "Staff", "Access Management"]
NURSE = Principal(kind="staff", id="s-nurse", facility_id="FAC-A", scope_key="s-nurse",
                  modules=frozenset(norm_module(m) for m in ALL))  # fmt: skip
LIST_ONLY = Principal(kind="staff", id="s-list", facility_id="FAC-A", scope_key="s-nurse",
                      modules=frozenset(norm_module(m) for m in ["Residents", "residents-list"]))  # fmt: skip
NOTHING = Principal(kind="staff", id="s-none", facility_id="FAC-A", scope_key="s-nurse")
NO_RESIDENTS = Principal(kind="staff", id="s-new", facility_id="FAC-A", scope_key="s-new",
                         modules=frozenset(norm_module(m) for m in ALL))  # fmt: skip
ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")


def _repo() -> MemoryResidentRepository:
    repo = MemoryResidentRepository()
    for r in repo._records:
        r["facilityId"] = "FAC-A"
        r["assignedStaff"] = ["s-nurse"] if r["residentId"] in ("RES-1001", "RES-1004") else []
    return repo


async def _service(settings, plans=None) -> tuple[QueryService, FakeTranslator]:
    fake = FakeTranslator(plans or {})
    service = QueryService(_repo(), fake, settings)
    await service.refresh_vocabulary()
    return service, fake


def _ids(r) -> set[str]:
    return {x["residentId"] for x in r["response"].get("residentsSample") or []}


# ======================================================================== D. row scope (R3, R4)


async def test_a_staff_member_counts_and_lists_only_their_residents(settings):
    count = {"action": "count"}
    service, _ = await _service(settings, {"How many residents are there?": count,
                                          "List all residents": {"action": "list"}})  # fmt: skip
    assert (await service.handle("How many residents are there?", principal=ADMIN))["response"]["count"] == 88
    assert (await service.handle("How many residents are there?", principal=NURSE))["response"]["count"] == 2
    listed = await service.handle("List all residents", principal=NURSE)
    assert _ids(listed) == {"RES-1001", "RES-1004"}  # R4: "all" = their assigned residents


async def test_a_resident_outside_scope_is_not_found_before_any_model_call(settings):
    service, fake = await _service(settings)  # no fake plan: a model call fails the test
    r = await service.handle("What room is Arthur Pendleton in?", principal=NURSE)  # RES-1002: not assigned
    assert fake.calls == [] and r["tokensConsumed"] == 0
    assert r["response"]["summaryText"] == access_policy().message("resident_not_in_scope")
    assert "MC-104" not in str(r)  # never the resident's data


async def test_their_own_resident_is_answered(settings):
    room = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["room_number"]}}
    service, _ = await _service(settings, {"What room is resident_1 in?": room})
    r = await service.handle("What room is Eleanor Vance in?", principal=NURSE)
    assert r["response"]["headline"].startswith("MC-101")


async def test_no_assigned_residents(settings):
    service, fake = await _service(settings)
    r = await service.handle("How many residents are there?", principal=NO_RESIDENTS)
    assert fake.calls == [] and r["response"]["summaryText"] == access_policy().message("no_residents")


def test_mongo_row_scope_is_facility_and_assignment():
    with scope.facility_scope({"FAC-A"}), scope.assignment_scope(NURSE.assignment()):
        assert scope.mongo_match() == {"$match": {"facilityId": {"$in": ["FAC-A"]}, "assignedStaff": "s-nurse"}}
        assert scope.record_in_scope({"facilityId": "FAC-A", "assignedStaff": ["x", "s-nurse"]})
        assert not scope.record_in_scope({"facilityId": "FAC-A", "assignedStaff": ["x"]})
        assert not scope.record_in_scope({"facilityId": "FAC-B", "assignedStaff": ["s-nurse"]})
    assert scope.mongo_match() is None  # unrestricted again after the request


async def test_the_data_browser_is_scoped(settings):
    service, _ = await _service(settings)
    rows = await service.browse(Filters(), None, 500, NURSE)
    assert {r["residentId"] for r in rows} == {"RES-1001", "RES-1004"}
    with pytest.raises(AccessDenied):
        await service.browse(Filters(), None, 500, NOTHING)


# ======================================================================== E. pre-model gate (0 tokens)


async def test_family_without_resident_details_is_refused_before_the_model(settings):
    service, fake = await _service(settings)
    r = await service.handle("How many residents have a daughter listed?", principal=LIST_ONLY)
    assert fake.calls == [] and r["tokensConsumed"] == 0
    assert r["policy"]["policyCategory"] == "ACCESS_DENIED" and r["authorization"]["layer"] == "gate"
    assert r["response"]["summaryText"] == "You don't have access to family members in Shashi Care, so I can't answer that."


@pytest.mark.parametrize("question", ["What is the room number of Eleanor Vance?", "Who are Eleanor Vance's family members?",
                                      "Is Eleanor Vance active?"])  # fmt: skip
async def test_one_resident_needs_resident_details(settings, question):
    """Decision 2026-11-24: residents-list alone = counts, lists and groupings; anything about ONE resident (even the
    room, a list-page field) needs resident-details — refused before any model call."""
    service, fake = await _service(settings)
    r = await service.handle(question, principal=LIST_ONLY)
    assert fake.calls == [] and r["authorization"]["capability"] == "resident_details"
    assert "MC-101" not in str(r)


async def test_lists_and_counts_need_only_the_residents_list(settings):
    service, _ = await _service(settings, {"List residents in memory care": {"action": "list",
                                           "filters": {"care_type": {"include": ["memory_care"]}}}})  # fmt: skip
    r = await service.handle("List residents in memory care", principal=LIST_ONLY)
    assert "authorization" not in r and r["response"]["count"] == 2


def test_a_lookup_plan_needs_resident_details():
    plan = QueryPlan.model_validate({"action": "lookup", "lookup": {"residents": ["RES-1001"], "attributes": ["room_number"]}})
    assert required_capabilities(plan) == ["residents", "resident_details"]


async def test_nothing_readable_refuses_resident_questions_before_the_model(settings):
    service, fake = await _service(settings)
    r = await service.handle("How many residents are in memory care?", principal=NOTHING)
    assert fake.calls == [] and r["authorization"]["capability"] == "residents"


async def test_app_permission_questions_need_access_management(settings):
    service, fake = await _service(settings)
    r = await service.handle("Can Priya Raman access the transport calendar?", principal=LIST_ONLY)
    assert fake.calls == [] and r["authorization"]["capability"] == "staff_permissions"


def test_portal_access_is_a_family_word_not_an_app_permission():
    gate = check_question("Which residents have a family member with portal access?", LIST_ONLY)
    assert gate.denied is not None and gate.denied.capability == "family"  # not staff_permissions


# ======================================================================== C. plan policy (every path)


NO_STAFF = Principal(kind="staff", id="s-cm", facility_id="FAC-A", scope_key="s-nurse",
                     modules=frozenset(norm_module(m) for m in ["Residents", "residents-list", "resident-details"]))  # fmt: skip


async def test_a_staff_directory_question_is_refused_before_the_model(settings):
    service, fake = await _service(settings)
    r = await service.handle("How many physicians are there?", principal=NO_STAFF)  # speaks of no resident
    assert fake.calls == [] and r["authorization"]["capability"] == "staff_directory"


async def test_a_plan_the_gate_could_not_place_is_refused_before_execution(settings):
    """A gate miss: the words allow a care-team reading, the model wrote a staff plan → refused at the plan check."""
    q = "Which physicians look after residents in memory care?"
    plan = {"action": "list", "entity": "staff", "filters": {"staff_role": {"include": ["physician"]},
                                                              "care_type": {"include": ["memory_care"]}}}  # fmt: skip
    service, fake = await _service(settings, {q: plan})
    r = await service.handle(q, principal=NO_STAFF)
    assert len(fake.calls) == 1 and r["authorization"] == {"decision": "deny", "layer": "plan", "capability": "staff_directory"}


@pytest.mark.parametrize(
    ("plan", "needed"),
    [
        ({"action": "count"}, ["residents"]),
        # decision 2026-11-26: age and the dates are list fields (residents-list), not resident details
        ({"action": "list", "filters": {"age": {"min": 80}}}, ["residents"]),
        ({"action": "count", "filters": {"family_relation": {"include": ["daughter"]}}}, ["residents", "family"]),
        ({"action": "count", "filters": {"staff_role": {"include": ["physician"]}}}, ["residents", "care_team"]),
        ({"action": "count", "entity": "staff"}, ["staff_directory"]),
        ({"action": "list", "entity": "staff", "fields": ["staff_resident_count"]}, ["staff_directory", "residents"]),
        ({"action": "count", "entity": "staff", "filters": {"care_type": {"include": ["memory_care"]}}},
         ["staff_directory", "residents"]),
        ({"action": "clarify", "message": "?"}, []),
    ],
)  # fmt: skip
def test_required_capabilities(plan, needed):
    assert required_capabilities(QueryPlan.model_validate(plan)) == needed


def test_check_plan_uses_the_request_principal():
    plan = QueryPlan.model_validate({"action": "count", "entity": "staff"})
    with use_principal(LIST_ONLY), pytest.raises(AccessDenied) as exc:
        check_plan(plan)
    assert exc.value.capability == "staff_directory" and exc.value.layer == "plan"
    with use_principal(ADMIN):
        check_plan(plan)  # R1: an admin needs no module


# ======================================================================== caches, sessions, policy integrity


async def test_caches_and_sessions_are_bound_to_the_caller(settings):
    service, _ = await _service(settings)
    contexts = set()
    for p in (SYSTEM, ADMIN, NURSE, LIST_ONLY):
        with use_principal(p):
            contexts.add(service.cache_context)
    assert len(contexts) == 4  # failure cache and conversation memory never cross callers


def test_every_plan_field_belongs_to_a_capability():
    policy = access_policy()
    names = set(Filters.model_fields) | set(QueryPlan.model_fields["fields"].annotation.__args__[0].__args__)
    for name in names:
        assert policy.capability_for_field(name, "resident") in policy.capabilities


def test_policy_references_resolve_and_link_the_resident_scope():
    assert resolve_ref("@schema:relations.staff.resident_link") == "assignedStaff"
    assert access_policy().gate  # every "@..." word list resolved at load


def test_readable_modules_need_read_and_the_parent():
    perms = [{"name": "Transport", "allowed": True, "isRead": True, "isWrite": False, "children": [
                 {"name": "transport-calendar", "allowed": True, "isRead": True},
                 {"name": "transport-requests", "allowed": True, "isRead": False, "isWrite": True}]},
             {"name": "Staff", "allowed": False, "isRead": True, "children": [{"name": "x", "allowed": True, "isRead": True}]}]  # fmt: skip
    assert readable_modules(perms, ("allowed", "isRead")) == {"transport", "transport calendar"}  # write grants nothing


# ======================================================================== identity (the SNF_MCP_TOKEN user)

PERMS = [  # the app's accessPermissions shape (GET /api/staff/profile)
    {"name": "Residents", "allowed": True, "isRead": True, "children": [
        {"name": "residents-list", "allowed": True, "isRead": True},
        {"name": "resident-details", "allowed": True, "isRead": True}]},
    {"name": "Staff", "allowed": False, "isRead": False, "children": []},
]  # fmt: skip


def _caller(groups=("STAFF",), **profile) -> dict:
    """snf_mcp get_facility_snapshot `caller` + the configured facility, as SnfMcpRepository.caller() returns it."""
    return {"c_name": "c-jone", "groups": list(groups), "facility_id": "S101",
            "profile": {"name": "Jone", "active": True, "access_permissions": PERMS, **profile}}  # fmt: skip


def test_a_staff_token_user_gets_their_permissions_and_assigned_residents():
    staff = principal_from_caller(_caller())
    assert (staff.kind, staff.id, staff.facility_id, staff.scope_key, staff.name) == ("staff", "c-jone", "S101", "c-jone", "Jone")
    assert staff.can("residents") and staff.can("resident_details") and staff.can("family")
    assert not staff.can("staff_directory") and not staff.can("family_contacts") and not staff.can("staff_permissions")
    assert staff.assignment().staff_key == "c-jone" and staff.facilities() == {"S101"}


@pytest.mark.parametrize("groups", [("ADMIN",), ("SUPER_ADMIN",), ("STAFF", "SUPER_ADMIN"), ("STAFF", "ADMIN")])
def test_an_admin_group_wins_and_is_unrestricted(groups):
    admin = principal_from_caller(_caller(groups, access_permissions=[]))
    assert admin.kind == "admin" and admin.unrestricted and admin.facilities() is None  # R1 (admin_facility_scope all)


def test_an_admin_without_a_staff_record_is_still_an_admin():
    assert principal_from_caller({"c_name": "a-1", "groups": ["ADMIN"], "facility_id": "S101", "profile": None}).kind == "admin"


def test_a_staff_member_without_a_staff_record_reads_nothing():
    staff = principal_from_caller({"c_name": "c-x", "groups": ["STAFF"], "facility_id": "S101", "profile": None})
    assert staff.kind == "staff" and staff.modules == frozenset() and not staff.can("residents")


@pytest.mark.parametrize(
    ("caller", "status"),
    [
        (_caller(("RESIDENT",)), 401),  # not a role the policy knows
        (_caller(()), 401),
        ({**_caller(), "c_name": ""}, 401),
        ({**_caller(), "facility_id": None}, 401),  # a staff member needs an active facility
        (_caller(active=False), 403),
    ],
)
def test_unknown_incomplete_or_inactive_token_users_are_refused(caller, status):
    with pytest.raises(AuthError) as exc:
        principal_from_caller(caller)
    assert exc.value.status == status


async def test_every_answer_says_who_asked_and_staff_answers_are_marked_as_scoped(settings):
    service, _ = await _service(settings, {"How many residents are there?": {"action": "count"}})
    staff = await service.handle("How many residents are there?", principal=NURSE)
    assert staff["caller"] == {"role": "staff", "name": None, "facilityId": "FAC-A", "residentScope": "assigned"}
    assert staff["response"]["summaryText"].endswith(access_policy().message("scoped_note"))
    assert "census" not in staff["response"]["summaryText"]
    admin = await service.handle("How many residents are there?", principal=ADMIN)
    assert admin["caller"]["residentScope"] == "all" and access_policy().message("scoped_note") not in str(admin)
    off = await service.handle("How many residents are there?")
    assert off["caller"] == {"role": "system", "name": None, "facilityId": None, "residentScope": "all"}


async def test_a_value_none_of_their_residents_has_is_still_understood(settings):
    """Staging: "How many residents are in memory care?" for a staff member whose 10 residents are in other care
    types answered 10 — their view of the names had lost "memory care", so the condition was dropped. Only names are
    narrowed; values (care types, statuses, ...) stay shared, and the answer is 0."""
    q = "How many residents are in skilled nursing?"  # NURSE's two residents are both in memory care
    plan = {"action": "count", "filters": {"care_type": {"include": ["skilled_nursing"]}}}
    service, _ = await _service(settings, {q: plan})
    r = await service.handle(q, principal=NURSE)
    assert r["response"]["count"] == 0
    assert "skilled_nursing" in service.index.care_types  # the shared index (outside a request)


async def test_a_callers_index_narrows_names_only(settings):
    service, _ = await _service(settings)
    caller = NURSE.caller(service_caller := __import__("app.domain.caller", fromlist=["CallerContext"]).CallerContext())
    with scope.facility_scope(caller.facilities), scope.assignment_scope(NURSE.assignment()):
        mine = await service._index_for(NURSE, caller)
    assert set(mine.display_by_id) == {"RES-1001", "RES-1004"}  # names: their residents only
    assert set(mine.care_types) == set(service._index.care_types)  # values: shared
    assert set(mine.statuses) == set(service._index.statuses) and mine.wings == service._index.wings
    assert service_caller.facilities is None


@pytest.mark.parametrize("question", ["How many residents are in skilled nursing?", "List residents in memory care",
                                      "How many residents are on leave?"])  # fmt: skip
def test_care_types_and_statuses_are_not_staff_words(question):
    """Staging: "skilled nursing" was refused as the staff role "nurse" (care teams) for a residents-list user."""
    assert check_question(question, LIST_ONLY).denied is None


def test_the_api_asks_as_the_token_user_and_never_falls_back_to_unrestricted(settings):
    from fastapi.testclient import TestClient

    from app.data.repository import DataUnavailable
    from app.main import create_app

    class TokenRepo(MemoryResidentRepository):  # SnfMcpRepository's caller() over the fixture
        who: dict | Exception = {**_caller(), "c_name": "s-nurse", "facility_id": "FAC-A"}

        async def caller(self) -> dict:
            if isinstance(self.who, Exception):
                raise self.who
            return self.who

    repo = _repo()
    repo.__class__ = TokenRepo
    fake = FakeTranslator({"How many residents are there?": {"action": "count"}})
    with TestClient(create_app(settings=settings, repo=repo, translator=fake, use_default_translator=False)) as c:
        r = c.post("/api/query", json={"query": "How many residents are there?"}).json()
        assert r["caller"]["role"] == "staff" and r["response"]["count"] == 2  # only s-nurse's two residents
        TokenRepo.who = DataUnavailable("the MCP server has no 'get_facility_snapshot' tool")
        r = c.post("/api/query", json={"query": "How many residents are there?"})
        assert r.status_code == 503 and "isn't supported" in r.json()["error"]


# ======================================================================== an unknown person: 0 tokens, nothing leaked


@pytest.mark.parametrize("question", ["Who is Sagar Dodia?", "In which room is Sagar staying?",
                                      "What is Sagar Dodia's room number?"])  # fmt: skip
@pytest.mark.parametrize("principal", [NURSE, ADMIN])
async def test_a_question_about_a_person_nobody_has_is_answered_without_the_model(settings, question, principal):
    service, fake = await _service(settings)  # no fake plans: any model call fails the test
    r = await service.handle(question, principal=principal)
    assert r["tier"] == "direct" and r["response"]["headline"] == "Not found"
    assert "in the records you can see" in r["response"]["summaryText"] and fake.calls == []


@pytest.mark.parametrize(
    "question",
    ["Who is admitted today?", "Who is in Memory Care?", "Who is Away?", "who is sagar dodia",
     "Who is admitted in March?", "Residents in Oak Court", "Show residents of Maple House", "Who lives in North Wing?"],
)  # fmt: skip
async def test_questions_that_only_look_like_a_name_keep_their_normal_path(settings, question):
    service, fake = await _service(settings, {question: {"action": "count"}})
    r = await service.handle(question, principal=NURSE)
    assert r["response"]["headline"] != "Not found"


async def test_a_typo_of_a_known_name_is_not_unknown():
    from app.nlu.vocabulary import EntityIndex

    index = EntityIndex(await _repo().vocabulary())
    assert not index.name_is_unknown("Eleanor Vanse")  # Eleanor Vance, misspelt: the usual matching decides
    assert not index.name_is_unknown("Vance")
    assert index.name_is_unknown("Sagar Dodia")


# ======================================================================== age and dates are list fields (2026-11-26)


@pytest.mark.parametrize("plan", [
    {"action": "list", "filters": {"age": {"min": 50}}},
    {"action": "list", "filters": {"admission_date": {"start": "2025-11-01"}}},
    {"action": "count", "filters": {"created_date": {"start": "2025-11-01"}, "discharge_date": {"missing": True}}},
    {"action": "aggregate", "aggregate": {"op": "avg", "field": "age"}},
])  # fmt: skip
def test_lists_by_age_and_dates_need_only_the_residents_list(plan):
    with use_principal(LIST_ONLY):
        check_plan(QueryPlan.model_validate(plan))  # no AccessDenied


@pytest.mark.parametrize("plan", [
    {"action": "lookup", "lookup": {"residents": ["RES-1001"], "attributes": ["age"]}},  # ONE resident's details
    {"action": "list", "filters": {"gender": {"include": ["Female"]}}},  # gender stays a detail
])  # fmt: skip
def test_one_residents_details_and_gender_still_need_resident_details(plan):
    with use_principal(LIST_ONLY), pytest.raises(AccessDenied):
        check_plan(QueryPlan.model_validate(plan))


# ======================================================================== model evidence never grants a field
def _evidence_proven_plan(question: str, plan: dict, evidence: dict):
    """Ground one plan with and without the model's display evidence."""
    routes = yaml.safe_load(DEFAULT_ROUTES_FILE.read_text())
    index = EntityIndex(asyncio.run(MemoryResidentRepository().vocabulary()))
    mask = index.mask(question)
    resolved = resolve_plan(plan, index, mask, question).plan

    def run(ev):
        return ground_plan(resolved, question, mask, index, scan_question(mask.text, date(2026, 11, 9)),
                           routes["direct"]["date_fields"], reference_resolver=ReferenceResolver(routes),
                           projection_detector=ProjectionDetector(routes), display_evidence=ev)  # fmt: skip

    return run(evidence), run(None)


def test_evidence_proven_display_field_still_needs_its_capability():
    """'team' ties care_team to the question through the schema label, so grounding accepts it — and the plan guard
    still refuses it to a residents-list user: evidence decides relevance, never permission."""
    q = "List the memory care residents with their team"
    plan = {"action": "list", "filters": {"care_type": {"include": ["memory_care"]}}, "fields": ["care_team"]}
    with_evidence, without = _evidence_proven_plan(q, plan, {"care_team": ["their team"]})
    assert with_evidence.ok and with_evidence.display_proof == {"care_team": "evidence:'their team'"}
    assert not without.ok  # accepted only because of the evidence
    with use_principal(LIST_ONLY), pytest.raises(AccessDenied) as exc:
        check_plan(with_evidence.plan)
    assert exc.value.capability == "care_team"
    with use_principal(NURSE):
        check_plan(with_evidence.plan)  # the caller with the module is allowed


def test_plan_guard_reads_only_the_plan_and_the_principal():
    """The guard has no way to receive model evidence: its decision depends on the plan, the caller and the static
    access policy alone."""
    assert list(inspect.signature(check_plan).parameters) == ["plan", "principal"]
    assert list(inspect.signature(required_capabilities).parameters) == ["plan", "policy"]


# ======================================================================== the previous turn's people: same enforcement
def _their_status_ir() -> dict:
    return {"request_ir": {
        "action": "lookup", "action_status": "supported", "action_evidence": "their status", "entity": "resident",
        "where": None, "unsupported": [], "unresolved": [], "ambiguous": [], "uses_previous": True,
        "lookup": {"residents": ["person_1"], "attributes": ["status"], "status": "supported", "evidence": "their status"},
    }}  # fmt: skip


async def _follow_up_as(settings, principal: Principal, remembered: str):
    """A conversation whose previous turn remembered person_1 = `remembered`, then "what is their status ?" (a genuine
    back-reference, so grounding accepts the previous person). The remembered person may have left the caller's
    scope since: execution must still enforce it."""
    service, fake = await _service(settings, {"what is their status ?": [_their_status_ir()]})
    with use_principal(principal):
        key = _session_cache_key("s-follow", service.cache_context)
    plan = {"action": "lookup", "lookup": {"residents": ["person_1"], "attributes": ["care_type"]}}
    service.sessions.set(key, {"plan": plan, "request_ir": request_ir_from_plan(plan, "person_1 care type"),
                               "persons": {"person_1": {"staff": [], "residents": [remembered], "family": []}}})  # fmt: skip
    return await service.handle("what is their status ?", session_id="s-follow", principal=principal), fake


async def test_previous_person_outside_the_staff_members_scope_is_never_returned(settings):
    r, fake = await _follow_up_as(settings, NURSE, "RES-1002")  # Arthur Pendleton: not assigned to s-nurse
    assert len(fake.calls) == 1 and r["response"]["count"] == 0
    assert "Arthur" not in r["response"]["summaryText"] and "No matching resident" in r["response"]["summaryText"]


async def test_previous_person_inside_the_staff_members_scope_is_answered(settings):
    r, _ = await _follow_up_as(settings, NURSE, "RES-1001")  # Eleanor Vance: assigned to s-nurse
    assert r["response"]["count"] == 1 and "Eleanor Vance" in r["response"]["summaryText"]


async def test_previous_person_still_needs_the_resident_details_module(settings):
    r, _ = await _follow_up_as(settings, LIST_ONLY, "RES-1001")
    assert r["authorization"]["decision"] == "deny" and r["authorization"]["capability"] == "resident_details"
    assert "Eleanor" not in r["response"]["summaryText"]
