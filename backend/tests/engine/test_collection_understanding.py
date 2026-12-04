"""Evaluation v3 (2026-12-04, 203 new questions) gaps, closed generically from the registry and the configured words:

• follow-ups the SERVER recognised may quote the previous question and must keep its conditions;
• a collection lookup without a person ("who drives the hospital ride?") is a list showing the asked field;
• compiler: "=" on a date / number is that exact range; an aggregate without a field takes the entity's only number
  field (never "age" for another entity); sort "order" is read as "direction"; "and" over a many-valued field is all-of;
• date words (next / coming up / this morning / tonight / recently), spoken numbers ("half an hour");
• a recorded value the question names must be used; collection abbreviations ("confs");
• "how long" shows the collection's duration; attribute phrases in any inflection ("looking after", "move in")."""

from datetime import date

import pytest

from app.engine.grounding import _spoken_numbers
from app.nlu.direct_query import DirectQueryBuilder, collection_plan
from app.nlu.grammar import parse_dates
from app.nlu.intent_router import DEFAULT_ROUTES_FILE, IntentScore, SemanticIntentRouter
from app.nlu.request_ir import IRCompilationError, compile_request_ir, normalize_request_ir, request_ir_from_plan
from app.nlu.vocabulary import EntityIndex
from app.schema.registry import collection_evidence, collections
from tests.engine.test_collection_routing import ADMIN, _masked, _plan, _service

TODAY = date(2026, 11, 9)  # Monday
BASE = {"action_status": "supported", "unsupported": [], "unresolved": [], "ambiguous": []}


def P(evidence, field, op, value=None):
    return {"kind": "predicate", "status": "supported", "evidence": evidence, "field": field, "operator": op, "value": value}


# ---------------------------------------------------------------- follow-ups (step 1)
async def test_a_server_confirmed_follow_up_may_quote_the_previous_question():
    """'only the pending ones' after "Show tomorrow's rides": the model quotes "tomorrow's" from the previous question
    for the inherited date; that quote is accepted because the server recognised the follow-up."""
    ir = request_ir_from_plan({"action": "list", "entity": "ride", "filters": {
        "ride_date": {"start": "2026-11-10", "end": "2026-11-10"}, "ride_status": {"include": ["Pending"]}}}, "x")
    def quote(node):
        if node.get("children"):
            node["evidence"] = "tomorrow's" if all(quote(c) for c in node["children"]) else "only the pending ones"
            return node["evidence"] == "tomorrow's"
        node["evidence"] = "tomorrow's" if node["field"] == "ride_date" else "pending"
        return node["field"] == "ride_date"

    quote(ir["where"])
    ir["action_evidence"] = "only the pending ones"
    service, fake = await _service({"only the pending ones": {"request_ir": ir}})
    await service.handle("Show tomorrow's rides", session_id="s", principal=ADMIN)
    r = await service.handle("only the pending ones", session_id="s", principal=ADMIN)
    assert r["response"]["count"] == 1 and not r["response"].get("needsClarification") and len(fake.calls) == 1


async def test_a_collection_follow_up_that_drops_the_inherited_condition_is_never_answered_broader():
    pending_only = {"action": "list", "entity": "ride", "filters": {"ride_status": {"include": ["Pending"]}}}
    service, fake = await _service({"only the pending ones": pending_only})
    await service.handle("Show tomorrow's rides", session_id="s", principal=ADMIN)
    r = await service.handle("only the pending ones", session_id="s", principal=ADMIN)
    assert len(fake.calls) == 2 and "earlier condition" in (fake.calls[1]["hint"] or "")  # retried: keep it
    assert r["response"].get("needsClarification") and r["response"]["count"] == 0  # never all 3 pending rides


def test_a_collection_lookup_without_a_person_is_a_list_showing_the_asked_field():
    q = "who drives the hospital rides"
    ir = {**BASE, "action": "lookup", "entity": "ride", "action_evidence": "who drives",
          "where": P("hospital", "ride_destination", "eq", "Hospital"),
          "lookup": {"residents": [], "attributes": ["ride_driver"], "status": "supported", "evidence": "drives"}}
    _, plan = compile_request_ir(normalize_request_ir(ir)[0], q)  # the order the service applies them
    assert plan["action"] == "list" and plan["fields"] == ["ride_driver"]
    assert plan["filters"]["ride_destination"] == {"include": ["Hospital"]}


# ---------------------------------------------------------------- compiler (step 2)
def test_equals_on_a_date_is_that_whole_day():
    ir = {**BASE, "action": "count", "entity": "ride", "action_evidence": "rides",
          "where": P("on 2026-11-12", "ride_date", "eq", "2026-11-12")}
    assert compile_request_ir(ir, "rides on 2026-11-12")[1]["filters"] == {"ride_date": {"start": "2026-11-12", "end": "2026-11-12"}}


def test_an_aggregate_without_a_field_takes_the_only_number_field_never_age():
    ir = {**BASE, "action": "aggregate", "entity": "conference", "action_evidence": "average", "where": None,
          "aggregate": {"op": "avg", "status": "supported", "evidence": "average conference length"}}
    assert compile_request_ir(ir, "average conference length")[1]["aggregate"] == {"op": "avg", "field": "conference_duration"}


def test_an_aggregate_without_a_field_is_refused_when_the_entity_has_several():
    ir = {**BASE, "action": "aggregate", "entity": "ride", "action_evidence": "average", "where": None,
          "aggregate": {"op": "avg", "status": "supported", "evidence": "average ride"}}
    with pytest.raises(IRCompilationError) as exc:
        compile_request_ir(ir, "average ride")
    assert "ride_price" in " ".join(exc.value.details)


def test_resident_aggregates_still_default_to_age():
    _, plan = compile_request_ir(request_ir_from_plan({"action": "aggregate", "aggregate": {"op": "avg"}}, "average age"), "average age")
    assert plan["aggregate"] == {"op": "avg", "field": "age"}


def test_sort_order_is_read_as_direction():
    raw = {**BASE, "action": "list", "entity": "conference", "action_evidence": "list", "where": None,
           "sort": {"field": "conference_date", "order": "desc", "status": "supported", "evidence": "latest"}}
    assert normalize_request_ir(raw)[0]["sort"]["direction"] == "desc"


def test_and_over_a_many_valued_field_requires_every_value():
    q = "conferences attended by both person_1 and person_2"
    ir = {**BASE, "action": "list", "entity": "conference", "action_evidence": "conferences",
          "where": {"kind": "and", "status": "supported", "evidence": "both person_1 and person_2", "children": [
              P("person_1", "conference_family", "eq", "person_1"), P("person_2", "conference_family", "eq", "person_2")]}}
    assert compile_request_ir(ir, q)[1]["filters"] == {"conference_family": {"all_of": ["person_1", "person_2"]}}


# ---------------------------------------------------------------- grammar
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the next ride", [{"start": "2026-11-09"}]),
        ("rides coming up", [{"start": "2026-11-09"}]),
        ("upcoming rides", [{"start": "2026-11-09"}]),
        ("rides this morning", [{"start": "2026-11-09", "end": "2026-11-09"}]),
        ("conferences tonight", [{"start": "2026-11-09", "end": "2026-11-09"}]),
        ("rides recently", [{"start": "2026-11-02", "end": "2026-11-09"}]),
        ("next week rides", [{"start": "2026-11-16", "end": "2026-11-22"}]),
        ("rides next tuesday", []),  # a named day is a date of its own, never "from today on"
    ],
)
def test_collection_date_words(text, expected):
    assert [m.range for m in parse_dates(text, TODAY, calendar=True)] == expected


@pytest.mark.parametrize(("text", "numbers"), [("half an hour", [0.5]), ("an hour", [1.0]), ("a quarter of an hour", [0.25])])
def test_spoken_numbers(text, numbers):
    assert _spoken_numbers(text) == numbers


# ---------------------------------------------------------------- detection, values, fast path
@pytest.mark.parametrize("q", ["confs today", "how many confs next week"])
def test_an_abbreviated_collection_noun_is_detected(q):
    assert collection_evidence(q, {}).names == ("careConferences",)


def test_short_words_and_resident_questions_are_not_read_as_abbreviations():
    assert collection_evidence("who is in room 101", {}).names == ()


async def test_a_recorded_value_the_question_names_must_be_used():
    q = "Which care plan meetings are scheduled and where is each one held?"
    scheduled = {"action": "list", "entity": "conference", "filters": {"conference_status": {"include": ["SCHEDULED"]}},
                 "fields": ["conference_where"]}
    service, fake = await _service()
    fake.plans[_masked(service, q).lower()] = scheduled
    r = await service.handle(q, principal=ADMIN)
    assert "Care Plan" in (fake.calls[-1]["hint"] or "") and r["response"].get("needsClarification")


async def test_how_long_shows_the_collections_duration():
    service, fake = await _service()
    r = await service.handle("How long is the quarterly review?", principal=ADMIN)
    assert _plan(r)["fields"] == ["conference_duration"] and fake.calls == []
    assert "40" in r["response"]["summaryText"] and "45" in r["response"]["summaryText"]


def test_how_long_is_never_a_count():
    lang = __import__("yaml").safe_load(DEFAULT_ROUTES_FILE.read_text())["direct"]["collections"]
    plan = collection_plan("how many conferences are there", collections()["careConferences"], TODAY, lang, {}, {})
    assert plan["action"] == "count"


@pytest.mark.parametrize(
    ("question", "attribute"),
    [
        ("Who's looking after Eleanor Vance?", "primary_caregiver"),
        ("who is caring for Eleanor Vance", "primary_caregiver"),
        ("When did Eleanor Vance move in?", "admission_date"),
        ("Who looks after Eleanor Vance?", "primary_caregiver"),
    ],
)
async def test_attribute_phrases_in_any_inflection(question, attribute):
    from app.data.memory_repository import MemoryResidentRepository

    index = EntityIndex(await MemoryResidentRepository().vocabulary())
    builder = DirectQueryBuilder(SemanticIntentRouter().config)
    r = builder.build(question, index.mask(question), IntentScore("lookup", 0.95, 0.2, {}), index, TODAY)
    assert r.plan == {"action": "lookup", "lookup": {"residents": ["RES-1001"], "attributes": [attribute]}}
