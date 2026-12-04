"""Collection questions: detected from the registry (collection words in any inflection, field labels, recorded
values) before the topic gate; ambiguous evidence asked about, never guessed; resident questions kept resident; a
collection lookup / "what time / where / who" answered with the asked fields; facility-local dates checked; and the
silent wrong answers of the 2026-12-04 evaluation (q_34.0 partial alias, q_42.0 time not shown, q_133.0 lookup
"Showing 0 of 1") plus the "St Mary Hospital" place-read-as-person regression (q_67.0)."""

from app.auth.principal import Principal
from app.engine.service import QueryService
from app.nlu.topic_gate import GateResult
from tests.conftest import FakeTranslator
from tests.engine.collection_data import (
    NOV_8_TO_9,
    OPEN_WITHOUT_DRIVER,
    RIDES,
    TODAY_RIDES,
    UPCOMING,
    CollectionRepo,
    conference,
    settings,
)

ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")


async def _service(plans: dict | None = None, repo=None):
    fake = FakeTranslator(plans or {})
    service = QueryService(repo or CollectionRepo(), fake, settings())
    await service.refresh_vocabulary()
    return service, fake


def _masked(service, question: str) -> str:
    return service.index.mask(question, family=True).for_model


def _plan(r: dict) -> dict:
    return (r.get("intent") or {}).get("parameters") or {}


class BlockingGate:
    """A topic gate that blocks everything: a collection question must never reach it."""

    ready = True

    def check(self, text: str) -> GateResult:
        return GateResult(True, 0.1, 0.9)


# ---------------------------------------------------------------- detection without the collection's name
async def test_a_recorded_destination_identifies_transport_without_the_word_ride():
    service, fake = await _service()
    r = await service.handle("Who has a dentist appointment this week?", principal=ADMIN)
    assert _plan(r)["entity"] == "ride" and r["response"]["count"] == 1 and fake.calls == []


async def test_a_recorded_meeting_type_identifies_care_conferences():
    plan = {"action": "count", "entity": "conference", "filters": {"conference_type": {"include": ["Quarterly Review"]}}}
    service, fake = await _service({"How many quarterly reviews are there?": plan})
    r = await service.handle("How many quarterly reviews are there?", principal=ADMIN)
    assert fake.calls[-1]["collections"] == ("careConferences",) and r["response"]["count"] == 2


async def test_an_inflected_collection_word_is_recognised():
    """'picked up' is the registry word 'pickup': the model is given the transport section (it used to get only the
    residents' schema and answer 'the resident records can't answer …')."""
    today = {"action": "list", "entity": "ride", "filters": {"ride_date": {"start": "2026-11-09", "end": "2026-11-09"}}}
    service, fake = await _service({"Who needs to be picked up today?": today})
    r = await service.handle("Who needs to be picked up today?", principal=ADMIN)
    assert fake.calls[-1]["collections"] == ("transportationrequests",) and r["response"]["count"] == TODAY_RIDES


async def test_collection_questions_never_reach_the_topic_gate():
    plan = {"action": "count", "entity": "ride", "filters": {"ride_destination": {"include": ["Hospital"]},
                                                              "ride_date": {"start": "2026-11-10", "end": "2026-11-10"}}}
    service, fake = await _service({"Is anybody going to the hospital tomorrow?": plan, "tell me a joke": {"action": "unsupported"}})
    service.gate = BlockingGate()
    r = await service.handle("Is anybody going to the hospital tomorrow?", principal=ADMIN)
    assert r["tier"] != "gate" and not r["response"].get("isPolicyViolation") and r["response"]["count"] == 0
    joke = await service.handle("tell me a joke", principal=ADMIN)
    assert joke["tier"] == "gate"  # the gate still stops off-topic questions


async def test_resident_questions_stay_on_the_resident_path():
    discharged = {"action": "count", "filters": {"status": {"include": ["discharged"]}}}
    service, fake = await _service({"How many residents were discharged to hospital?": discharged})
    r = await service.handle("How many residents were discharged to hospital?", principal=ADMIN)
    assert fake.calls[-1]["collections"] == () and _plan(r).get("entity") in (None, "resident")


async def test_a_recorded_value_both_collections_hold_is_asked_about():
    repo = CollectionRepo()
    repo.collection_documents = {
        "transportationrequests": RIDES,
        "careConferences": [conference("SCHEDULED", "2026-11-10", "09:00", 30, "Physiotherapy", "In Person",
                                       [("Eleanor", "Vance")], "Owen Hart")],
    }
    RIDES_WITH_PHYSIO = [*RIDES]
    RIDES_WITH_PHYSIO[3] = {**RIDES[3], "destinationType": "Physiotherapy"}
    repo.collection_documents["transportationrequests"] = RIDES_WITH_PHYSIO
    service, fake = await _service(repo=repo)
    r = await service.handle("Anything about physiotherapy tomorrow?", principal=ADMIN)
    assert r["response"]["needsClarification"] and r["mcpCall"] is None and fake.calls == []
    assert r["response"]["summaryText"] == "Do you mean transport requests or care conferences?"
    assert [o["label"] for o in r["response"]["clarificationOptions"]] == ["Transport requests", "Care conferences"]


async def test_a_label_word_several_collections_share_decides_nothing():
    service, fake = await _service({"What day is it?": {"action": "unsupported"}})
    await service.handle("What day is it?", principal=ADMIN)
    assert fake.calls[-1]["collections"] == ()  # neither rides nor conferences guessed from "day"


# ---------------------------------------------------------------- the asked fields, not just a count
async def test_what_time_shows_the_appointment_time_q42():
    service, fake = await _service()
    r = await service.handle("What time is Eleanor Vance's ride today?", principal=ADMIN)
    assert _plan(r)["fields"] == ["ride_time"] and "10:00" in r["response"]["summaryText"] and fake.calls == []


async def test_what_time_shows_the_conference_start_time():
    service, _ = await _service()
    r = await service.handle("What time is Eleanor Vance's conference today?", principal=ADMIN)
    assert "Start time 10:00" in r["response"]["summaryText"]


async def test_a_collection_lookup_answers_with_the_asked_field_q133():
    """The model writes a lookup of a resident's conference with the asked attribute: it becomes that resident's
    conferences showing the field (it used to show nothing: 'Showing 0 of 1')."""
    q = "Where is Eleanor Vance's quarterly review being held?"
    lookup = {"request_ir": {
        "action": "lookup", "entity": "conference", "action_status": "supported", "action_evidence": "quarterly review",
        "where": {"kind": "predicate", "status": "supported", "evidence": "quarterly review", "field": "conference_type",
                  "operator": "eq", "value": "Quarterly Review"},
        "unsupported": [], "unresolved": [], "ambiguous": [],
        "lookup": {"residents": ["resident_1"], "attributes": ["conference_location"], "status": "supported",
                   "evidence": "quarterly review"}}}  # fmt: skip
    service, fake = await _service()
    fake.plans[_masked(service, q).lower()] = lookup
    r = await service.handle(q, principal=ADMIN)
    assert "Room B" in r["response"]["summaryText"] and "Showing 0" not in r["response"]["summaryText"]
    assert [c["key"] for c in r["response"]["columns"]] == ["conference_location"]


# ---------------------------------------------------------------- facility-local dates (America/New_York)
async def test_today_is_the_facilitys_day_including_late_evening_rides():
    service, _ = await _service()
    r = await service.handle("Which rides are today?", principal=ADMIN)
    assert r["response"]["count"] == TODAY_RIDES  # the 22:30 ride is stored as the next day in UTC
    assert "Harold Finch" in [row["firstName"] for row in r["response"]["residentsSample"]]


async def test_yesterday_upcoming_and_a_date_range_are_facility_local():
    service, _ = await _service()
    assert (await service.handle("Rides from yesterday", principal=ADMIN))["response"]["count"] == 1
    assert (await service.handle("List the upcoming rides", principal=ADMIN))["response"]["count"] == UPCOMING
    assert (await service.handle("Rides between November 8 and November 9", principal=ADMIN))["response"]["count"] == NOV_8_TO_9


async def test_a_model_plan_on_the_wrong_day_uses_the_questions_own_day():
    """'today' written as tomorrow (e.g. a UTC day): the dates become the question's own phrase as resolved for the
    facility — deterministically, no second model call — never another day's rides."""
    wrong = {"action": "count", "entity": "ride", "filters": {"ride_date": {"start": "2026-11-10", "end": "2026-11-10"}}}
    service, fake = await _service({"Roughly how many rides do we have today?": wrong})
    r = await service.handle("Roughly how many rides do we have today?", principal=ADMIN)
    assert len(fake.calls) == 1 and r["response"]["count"] == TODAY_RIDES
    assert _plan(r)["filters"]["ride_date"] == {"start": "2026-11-09", "end": "2026-11-09"}


async def test_upcoming_written_from_tomorrow_still_includes_todays_later_rides():
    """Evaluation q_66.0: the model wrote 'upcoming' as from tomorrow; the question's own phrase (from today) is used."""
    tomorrow_on = {"action": "list", "entity": "ride", "filters": {"ride_date": {"start": "2026-11-10"}},
                   "sort": {"field": "ride_date", "direction": "asc"}}
    service, fake = await _service({"Upcoming rides in date order, please": tomorrow_on})
    r = await service.handle("Upcoming rides in date order, please", principal=ADMIN)
    assert r["response"]["count"] == UPCOMING and _plan(r)["filters"]["ride_date"] == {"start": "2026-11-09"}


# ---------------------------------------------------------------- values written as the data records them
async def test_an_inflected_recorded_value_becomes_the_recorded_one_q147():
    plural = {"action": "count", "entity": "conference", "filters": {"conference_type": {"include": ["quarterly reviews"]}}}
    service, fake = await _service({"How many quarterly reviews are there?": plural})
    r = await service.handle("How many quarterly reviews are there?", principal=ADMIN)
    assert r["response"]["count"] == 2 and _plan(r)["filters"]["conference_type"] == {"include": ["Quarterly Review"]}


async def test_a_value_recorded_nowhere_is_never_answered_with_zero_q153():
    """'Zoom call' as a meeting type matches nothing: retried with the recorded meeting types, then asked — never
    '0 conferences'."""
    wrong = {"action": "count", "entity": "conference", "filters": {"conference_type": {"include": ["Zoom call"]}}}
    service, fake = await _service({"How many Zoom call conferences are there?": [wrong, wrong]})
    r = await service.handle("How many Zoom call conferences are there?", principal=ADMIN)
    assert len(fake.calls) == 2 and "Quarterly Review" in (fake.calls[1]["hint"] or "")
    assert r["response"]["needsClarification"] and r["mcpCall"] is None


async def test_a_retry_that_drops_the_questions_words_is_never_answered():
    """Told the value is not a recorded destination, the model drops it instead of placing it in the address: that
    would answer about every ride — refused instead."""
    destination = {"action": "count", "entity": "ride", "filters": {"ride_destination": {"include": ["Riverside Hospital"]}}}
    dropped = {"action": "count", "entity": "ride"}
    service, fake = await _service({"How many rides to Riverside Hospital?": [destination, dropped]})
    r = await service.handle("How many rides to Riverside Hospital?", principal=ADMIN)
    assert len(fake.calls) == 2 and r["response"]["needsClarification"] and r["mcpCall"] is None


# ---------------------------------------------------------------- silent wrong answers of the evaluation
async def test_a_registry_alias_means_all_of_its_values_q34():
    """'open rides still need a driver': 'open' = Pending, Approved, Arrived, Started. A plan with Pending only is
    corrected through the retry; the answer includes the Approved ride without a driver."""
    pending_only = {"action": "count", "entity": "ride", "filters": {"ride_status": {"include": ["Pending"]}, "ride_driver": {"missing": True}}}
    all_open = {"action": "count", "entity": "ride", "filters": {
        "ride_status": {"include": ["Pending", "Approved", "Arrived", "Started"]}, "ride_driver": {"missing": True}}}
    service, fake = await _service({"How many open rides still need a driver?": [pending_only, all_open]})
    r = await service.handle("How many open rides still need a driver?", principal=ADMIN)
    assert "Approved" in (fake.calls[1]["hint"] or "")
    assert r["response"]["count"] == OPEN_WITHOUT_DRIVER


async def test_a_place_name_is_never_read_as_an_unknown_person_q67():
    q = "Rides going to St Mary Hospital"
    plan = {"action": "count", "entity": "ride", "filters": {"ride_address": {"include": ["St Mary Hospital"]}}}
    service, fake = await _service()
    fake.plans[_masked(service, q).lower()] = plan
    r = await service.handle(q, principal=ADMIN)
    assert "couldn't find" not in r["response"]["summaryText"] and r["response"]["count"] == 1


async def test_a_value_unrelated_to_anything_recorded_is_a_truthful_zero():
    """No ride to the airport is recorded at all: '0' is the true answer (one model call, no retry)."""
    airport = {"action": "count", "entity": "ride", "filters": {"ride_destination": {"include": ["airport"]}}}
    service, fake = await _service({"How many rides go to the airport?": airport})
    r = await service.handle("How many rides go to the airport?", principal=ADMIN)
    assert len(fake.calls) == 1 and r["response"]["count"] == 0 and not r["response"].get("needsClarification")


async def test_a_single_label_word_never_moves_a_named_persons_question_to_a_collection():
    """'What kind of care does Harold Finch get?': 'kind' is a label of the messages collection, but the question is
    about the resident named (evaluation v3 q_31.0 was routed to messages)."""
    care = {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": ["care_type"]}}
    service, fake = await _service()
    fake.plans[_masked(service, "What kind of care does Harold Finch get?").lower()] = care
    r = await service.handle("What kind of care does Harold Finch get?", principal=ADMIN)
    assert fake.calls[-1]["collections"] == () and r["response"]["attributeSpotlight"]["attribute"] == "care_type"
