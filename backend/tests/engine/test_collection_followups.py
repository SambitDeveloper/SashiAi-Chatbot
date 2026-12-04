"""Follow-ups about registry collections (transport requests, care conferences): every data answer — fast path
included — leaves the structured query state for the next turn; a genuine follow-up keeps the previous collection,
filters, dates and people; an unrelated question starts fresh; the state is per session and per caller, and every
follow-up is authorised again under the caller of THAT turn (stored state never authorises anything).

Evaluation q_158.1 / q_161.1 (silent wrong answers): "and how many of those are round trips?" was answered over ALL
rides because the fast-path answer before it was never remembered."""

import json

from app.auth.policy import norm_module
from app.auth.principal import Principal
from app.engine.service import QueryService
from tests.conftest import FakeTranslator
from tests.engine.collection_data import PENDING, PENDING_ROUND_TRIPS, CollectionRepo, settings

ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")
ADMIN_B = Principal(kind="admin", id="a-2", facility_id="FAC-A")
ADMIN_OTHER_FACILITY = Principal(kind="admin", id="a-1", facility_id="FAC-B")
TRANSPORT = Principal(kind="staff", id="s-1", facility_id="FAC-A", scope_key="s-1",
                      modules=frozenset(norm_module(m) for m in ["Transport", "transport-requests"]))  # fmt: skip
NO_TRANSPORT = Principal(kind="staff", id="s-1", facility_id="FAC-A", scope_key="s-1",
                         modules=frozenset(norm_module(m) for m in ["Residents", "residents-list"]))  # fmt: skip


async def _service(plans: dict | None = None):
    fake = FakeTranslator(plans or {})
    service = QueryService(CollectionRepo(), fake, settings())
    await service.refresh_vocabulary()
    return service, fake


def _filters(r: dict) -> dict:
    return ((r.get("intent") or {}).get("parameters") or {}).get("filters") or {}


# ---------------------------------------------------------------- the previous query is remembered and built on
async def test_a_fast_path_answer_is_remembered_and_its_filter_inherited():
    service, fake = await _service()
    first = await service.handle("How many rides are pending?", session_id="s", principal=ADMIN)
    assert first["tier"] == "direct" and first["response"]["count"] == PENDING
    follow = await service.handle("and how many of those are round trips?", session_id="s", principal=ADMIN)
    assert follow["response"]["count"] == PENDING_ROUND_TRIPS  # not all 3 round trips
    assert _filters(follow)["ride_status"] == {"include": ["Pending"]}
    assert fake.calls == []  # answered on the fast path, the inherited condition kept


async def test_a_follow_up_through_the_model_inherits_the_date_range():
    """'only the pending ones' after a fast-path answer about tomorrow: the model reads the previous request and the
    previous turn's collection; the backend accepts the inherited date because the SERVER saw a follow-up."""
    tomorrow_pending = {"action": "list", "entity": "ride",
                        "filters": {"ride_date": {"start": "2026-11-10", "end": "2026-11-10"}, "ride_status": {"include": ["Pending"]}}}
    service, fake = await _service({"only the pending ones": tomorrow_pending})
    await service.handle("Show tomorrow's rides", session_id="s", principal=ADMIN)
    r = await service.handle("only the pending ones", session_id="s", principal=ADMIN)
    assert fake.calls[-1]["previous"] and '"ride_date"' in fake.calls[-1]["previous"]
    assert fake.calls[-1]["collections"] == ("transportationrequests",)
    assert r["response"]["count"] == 1 and not r["response"].get("needsClarification")


async def test_a_follow_up_replacing_a_condition_on_the_same_field():
    care_plan = {"action": "count", "entity": "conference", "filters": {"conference_type": {"include": ["Care Plan"]}}}
    service, fake = await _service({"and care plan ones?": care_plan})
    first = await service.handle("How many quarterly review conferences?", session_id="s", principal=ADMIN)
    assert first["response"]["count"] == 2
    r = await service.handle("and care plan ones?", session_id="s", principal=ADMIN)
    assert fake.calls[-1]["collections"] == ("careConferences",)
    assert r["response"]["count"] == 1  # Care Plan conferences, not Quarterly Review AND Care Plan


async def test_people_carry_over_to_another_collection_masked():
    """'does he also have any rides today?' after his conferences: the stored request names him only as a
    placeholder; the model reuses it and it resolves to the same resident."""
    rides_today = {"action": "list", "entity": "ride", "filters": {
        "ride_resident": {"include": ["person_1"]}, "ride_date": {"start": "2026-11-09", "end": "2026-11-09"}}}
    service, fake = await _service({"does he also have any rides today?": rides_today})
    await service.handle("Show Harold Finch's conferences", session_id="s", principal=ADMIN)
    r = await service.handle("does he also have any rides today?", session_id="s", principal=ADMIN)
    previous = fake.calls[-1]["previous"]
    assert "person_1" in previous and "Harold" not in previous and "Finch" not in previous
    assert r["response"]["count"] == 1 and r["response"]["residentsSample"][0]["firstName"] == "Harold Finch"


async def test_an_unrelated_question_starts_fresh():
    active = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    service, fake = await _service({"How many residents are active?": active})
    await service.handle("How many rides are pending?", session_id="s", principal=ADMIN)
    conferences = await service.handle("How many conferences are scheduled?", session_id="s", principal=ADMIN)
    assert conferences["response"]["count"] == 3 and "ride_status" not in _filters(conferences)
    residents = await service.handle("How many residents are active?", session_id="s", principal=ADMIN)
    assert (residents["intent"]["parameters"].get("entity") in (None, "resident")) and fake.calls[-1]["collections"] == ()


async def test_stored_follow_up_state_keeps_names_masked():
    service, _ = await _service()
    await service.handle("How many rides does Eleanor Vance have?", session_id="s", principal=ADMIN)
    [(_, stored)] = service.sessions._data.values()  # the one session's follow-up state
    request = json.dumps(stored["request_ir"])
    assert "Eleanor" not in request and "Vance" not in request and "person_1" in request
    assert stored["persons"]["person_1"]["residents"] == ["RES-1001"]



# ---------------------------------------------------------------- isolation and authorisation
async def test_a_follow_up_never_uses_another_users_conversation():
    service, fake = await _service({"and how many of those are round trips?": {"action": "count", "entity": "ride"}})
    await service.handle("How many rides are pending?", session_id="shared", principal=ADMIN)
    other = await service.handle("and how many of those are round trips?", session_id="shared", principal=ADMIN_B)
    assert "ride_status" not in _filters(other)  # never the first user's condition
    assert other["response"].get("needsClarification") and "those" in other["response"]["summaryText"]


async def test_a_follow_up_never_uses_another_facilitys_conversation():
    service, fake = await _service({"and how many of those are round trips?": {"action": "count", "entity": "ride"}})
    await service.handle("How many rides are pending?", session_id="shared", principal=ADMIN)
    other = await service.handle("and how many of those are round trips?", session_id="shared", principal=ADMIN_OTHER_FACILITY)
    assert "ride_status" not in _filters(other) and other["response"].get("needsClarification")


async def test_every_follow_up_is_authorised_again_under_the_current_permissions():
    service, _ = await _service({"and how many of those are round trips?": {"action": "count", "entity": "ride"}})
    allowed = await service.handle("How many rides are pending?", session_id="s", principal=TRANSPORT)
    assert allowed["response"]["count"] == PENDING
    # the same person, the Transport module withdrawn: nothing from the earlier turn is shown or reused
    again = await service.handle("How many rides are pending?", session_id="s", principal=NO_TRANSPORT)
    assert again["authorization"]["decision"] == "deny" and again["authorization"]["capability"] == "transport"
    assert again["response"].get("count") in (None, 0) and "3" not in again["response"]["summaryText"]
    follow = await service.handle("and how many of those are round trips?", session_id="s", principal=NO_TRANSPORT)
    assert follow["response"].get("count") in (None, 0)
    assert (follow.get("authorization") or {}).get("decision") == "deny" or follow["response"].get("needsClarification")


async def test_the_stored_request_is_portable_to_the_next_turn_quotes_included():
    """Evaluation q_160.1: the stored request quoted 'resident_1' (this turn's numbering), so the next model call
    copied a placeholder that means nothing there. Every placeholder — conditions and quotes, fast path and model
    path — is carried as person_K with its candidates."""
    lookup = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["room_number"]}}
    service, _ = await _service({"Which room does resident_1 stay in these days?": lookup})
    await service.handle("How many rides does Harold Finch have?", session_id="fast", principal=ADMIN)
    await service.handle("Which room does Eleanor Vance stay in these days?", session_id="model", principal=ADMIN)
    for _, stored in service.sessions._data.values():
        text = json.dumps(stored["request_ir"])
        assert "resident_" not in text and "person_1" in text
        assert stored["persons"]["person_1"]["residents"] in (["RES-1004"], ["RES-1001"])
