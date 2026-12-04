"""Grounding check (shared validator): preserved filters, invented filters, deterministic date/age canonicalisation."""

from datetime import date

import pytest
import yaml

from app.data.memory_repository import MemoryResidentRepository
from app.engine.grounding import check_plan, scan_question
from app.engine.resolver import resolve_plan
from app.nlu.intent_router import DEFAULT_ROUTES_FILE
from app.nlu.projection import ProjectionDetector
from app.nlu.references import ReferenceResolver
from app.nlu.vocabulary import EntityIndex
from app.schema.plan import QueryPlan

TODAY = date(2026, 11, 9)
ANCHORS = yaml.safe_load(DEFAULT_ROUTES_FILE.read_text())["direct"]["date_fields"]


@pytest.fixture
async def index():
    return EntityIndex(await MemoryResidentRepository().vocabulary())


def ground(index, question, plan: dict, previous=None):
    mask = index.mask(question)
    return check_plan(
        QueryPlan.model_validate(plan), question, mask, index, scan_question(mask.text, TODAY), ANCHORS, previous
    )


async def test_complete_plan_passes(index):
    g = ground(
        index,
        "How many active female residents are in memory care?",
        {
            "action": "count",
            "filters": {
                "status": {"include": ["active"]},
                "gender": {"include": ["Female"]},
                "care_type": {"include": ["memory_care"]},
            },
        },
    )
    assert g.ok and not g.fixes


async def test_dropped_filter_is_missing(index):
    g = ground(
        index,
        "How many active female residents are in memory care?",
        {"action": "count", "filters": {"status": {"include": ["active"]}, "gender": {"include": ["Female"]}}},
    )
    assert not g.ok and g.missing == ['care type "memory care"']


@pytest.mark.parametrize(
    ("question", "filters", "invented"),
    [
        ("How many residents are active?", {"status": {"include": ["active"]}, "gender": {"include": ["Male"]}}, "gender Male"),
        ("How many residents are active?", {"status": {"include": ["active"]}, "age": {"min": 80}}, "age range"),
        (
            "How many residents are active?",
            {"status": {"include": ["active"]}, "admission_date": {"start": "2026-10-01"}},
            "admission date",
        ),
        ("How many residents are active?", {"status": {"include": ["active"]}, "wing": {"include": ["North Wing"]}}, "facility"),
    ],
)
async def test_invented_filters_are_rejected(index, question, filters, invented):
    g = ground(index, question, {"action": "count", "filters": filters})
    assert not g.ok and any(invented in x for x in g.invented), g.invented


async def test_synonyms_justify_values(index):
    g = ground(
        index,
        "how many dementia patients are women",
        {"action": "count", "filters": {"care_type": {"include": ["memory_care"]}, "gender": {"include": ["Female"]}}},
    )
    assert g.ok


async def test_date_bounds_are_canonicalised_from_the_question(index):
    # the model got the calendar arithmetic wrong; the deterministic resolution wins
    g = ground(
        index,
        "How many residents were admitted last month?",
        {"action": "count", "filters": {"admission_date": {"start": "2026-10-09", "end": "2026-11-09"}}},
    )
    assert g.ok and g.plan.filters.admission_date.start == date(2026, 10, 1)
    assert g.plan.filters.admission_date.end == date(2026, 10, 31)


async def test_date_field_follows_the_verb(index):
    g = ground(
        index,
        "how many residents were discharged last month",
        {
            "action": "count",
            "filters": {
                "status": {"include": ["discharged"]},
                "admission_date": {"start": "2026-10-01", "end": "2026-10-31"},
            },
        },
    )
    assert g.ok and g.plan.filters.discharge_date is not None and g.plan.filters.admission_date is None


async def test_admitted_with_a_date_is_not_the_status(index):
    plan = {"action": "count", "filters": {"admission_date": {"start": "2026-10-01", "end": "2026-10-31"}}}
    assert ground(index, "How many residents were admitted last month?", plan).ok


async def test_dropped_date_is_missing(index):
    g = ground(index, "How many residents were admitted last month?", {"action": "count"})
    assert not g.ok and g.missing and "last month" in g.missing[0]


async def test_age_bounds_are_canonicalised(index):
    g = ground(index, "how many residents are over 80", {"action": "count", "filters": {"age": {"min": 80}}})
    assert g.ok and g.plan.filters.age.min == 81


async def test_follow_up_may_keep_previous_conditions(index):
    previous = {"status": {"include": ["active"]}}
    plan = {"action": "count", "filters": {"status": {"include": ["active"]}, "care_type": {"include": ["memory_care"]}}}
    assert ground(index, "and how many of them are in memory care?", plan, previous).ok
    assert not ground(index, "and how many of them are in memory care?", plan, None).ok


async def test_unknown_resident_in_lookup_is_rejected(index):
    g = ground(index, "Tell me about Eleanor Vance", {"action": "lookup", "lookup": {"residents": ["RES-1002"]}})
    assert not g.ok and any("Arthur Pendleton" in x for x in g.invented)


async def test_non_data_plans_are_not_checked(index):
    assert ground(index, "hi", {"action": "help"}).ok


def test_out_of_scope_topics_are_detected():
    from app.engine.grounding import out_of_scope_terms

    assert out_of_scope_terms("active residents with diabetes") == ["diabetes"]
    assert out_of_scope_terms("What medications is resident_1 taking?") == ["medications"]
    assert out_of_scope_terms("how many active residents are in memory care") == []


@pytest.mark.parametrize(
    ("question", "plan", "check"),
    [
        # wrong sort direction → canonicalised from "oldest"; number → limit
        ("show me the three oldest residents", {"action": "list", "sort": {"field": "age", "direction": "asc"}, "limit": 3},
         lambda p: (p.sort.field, p.sort.direction, p.limit) == ("age", "desc", 3)),
        # aggregate op follows the question's word
        ("minimum age in respite care", {"action": "aggregate", "aggregate": {"op": "avg"}, "filters": {"care_type": {"include": ["respite_care"]}}},
         lambda p: p.aggregate.op == "min"),
        # an ordering/limit nobody asked for is dropped
        ("list the active residents", {"action": "list", "filters": {"status": {"include": ["active"]}}, "sort": {"field": "created_date", "direction": "asc"}, "limit": 10},
         lambda p: p.sort is None and p.limit is None),
    ],
)
async def test_structure_is_canonicalised(index, question, plan, check):
    g = ground(index, question, plan)
    assert g.ok and check(g.plan), (g.problems(), g.plan)


@pytest.mark.parametrize(
    ("question", "plan"),
    [
        ("average age per wing", {"action": "aggregate", "aggregate": {"op": "avg"}}),  # dropped grouping
        ("caregiver breakdown of residents", {"action": "breakdown", "group_by": ["gender"]}),  # wrong grouping
        ("minimum age of residents in respite care", {"action": "list", "filters": {"care_type": {"include": ["respite_care"]}}}),
        ("how many residents are active", {"action": "aggregate", "aggregate": {"op": "avg"}, "filters": {"status": {"include": ["active"]}}}),
    ],
)
async def test_wrong_structure_is_rejected(index, question, plan):
    assert not ground(index, question, plan).ok


async def test_recency_question_cannot_carry_a_guessed_date_or_status(index):
    plan = {
        "action": "list",
        "filters": {"status": {"include": ["admitted"]}, "admission_date": {"start": "2026-11-09"}},
        "sort": {"field": "admission_date", "direction": "desc"},
        "limit": 1,
    }
    g = ground(index, "who was admitted most recently", plan)
    assert not g.ok and any("status admitted" in x for x in g.invented) and any("admission date" in x for x in g.invented)


async def test_a_bare_number_does_not_justify_a_date_range(index):
    plan = {
        "action": "list",
        "filters": {"care_type": {"include": ["assisted_living"]}, "admission_date": {"start": "2026-11-09", "end": "2026-11-09"}},
        "sort": {"field": "admission_date", "direction": "desc"},
        "limit": 5,
    }
    g = ground(index, "the 5 most recently admitted residents in assisted living", plan)
    assert not g.ok and any("admission date" in x for x in g.invented)


async def test_follow_up_must_keep_the_previous_conditions(index):
    previous = {"status": {"include": ["active"]}, "care_type": {"include": ["memory_care"]}}
    dropped = {"action": "count", "filters": {"gender": {"include": ["Female"]}}}
    kept = {"action": "count", "filters": {**previous, "gender": {"include": ["Female"]}}}
    q = "and how many of them are female?"
    g = ground(index, q, dropped, previous)
    assert not g.ok and any("earlier condition on status" in m for m in g.missing)
    assert ground(index, q, kept, previous).ok
    # no previous question in this conversation: "them" refers to nothing → clarify, never guess
    assert not ground(index, q, dropped, None).ok


async def test_yes_no_question_needs_the_condition_not_just_the_attribute(index):
    q = "does Arthur Pendleton receive memory care"
    as_attribute = {"action": "lookup", "lookup": {"residents": ["RES-1002"], "attributes": ["care_type"]}}
    as_check = {**as_attribute, "filters": {"care_type": {"include": ["memory_care"]}}}
    assert not ground(index, q, as_attribute).ok
    assert ground(index, q, as_check).ok
    # asking for the attribute without naming a value is fine
    assert ground(index, "what is Arthur Pendleton's care type", as_attribute).ok



async def test_exclusion_needs_a_negation_in_the_question(index):
    # thinking mode produced exactly this for "the 5 oldest active residents"
    bad = {
        "action": "list",
        "filters": {"status": {"exclude": ["active"]}, "age": {"max": 18}},
        "sort": {"field": "age", "direction": "desc"},
        "limit": 5,
    }
    g = ground(index, "the 5 oldest active residents", bad)
    assert not g.ok
    assert any("exclusion of status active" in x for x in g.invented) and "age range" in g.invented


async def test_negated_question_needs_an_exclusion(index):
    q = "How many residents are not active?"
    assert not ground(index, q, {"action": "count", "filters": {"status": {"include": ["active"]}}}).ok
    assert ground(index, q, {"action": "count", "filters": {"status": {"exclude": ["active"]}}}).ok
    assert ground(index, "how many residents aren't in memory care",
                  {"action": "count", "filters": {"care_type": {"exclude": ["memory_care"]}}}).ok


async def test_a_bare_number_is_not_an_age_range(index):
    plan = {"action": "list", "filters": {"age": {"min": 5}}, "sort": {"field": "age", "direction": "desc"}, "limit": 5}
    assert "age range" in ground(index, "the 5 oldest residents", plan).invented


async def test_resident_name_word_is_not_a_missing_caregiver():
    """Regression: resident "Allison Akilah" + a staff member surnamed Allison → the correct lookup was rejected as
    "missing caregiver Allison", fell through to the model, which then reused the previous resident."""
    from app.data.repository import Vocabulary

    idx = EntityIndex(
        Vocabulary(
            residents=[{"residentId": "RES-2001", "firstName": "Allison", "lastName": "Akilah"}],
            caregivers=["Nurse Bob Allison, RN"],
            statuses=["active"],
        )
    )
    q = "How old is Allison Akilah?"
    mask = idx.mask(q)
    assert list(mask.placeholders.values()) == [["RES-2001"]]
    plan = QueryPlan.model_validate({"action": "lookup", "lookup": {"residents": ["RES-2001"], "attributes": ["age"]}})
    g = check_plan(plan, q, mask, idx, scan_question(mask.text, TODAY), ANCHORS, None)
    assert g.ok, g.problems()
    # the staff member is still caught when actually named as a caregiver
    q2 = "How many residents does Bob Allison look after?"
    m2 = idx.mask(q2)
    g2 = check_plan(QueryPlan(action="count"), q2, m2, idx, scan_question(m2.text, TODAY), ANCHORS, None)
    assert not g2.ok and any("Allison" in x for x in g2.missing)


# ---------------------------------------------------------------- display fields judged by the model's evidence
# A model plan's display field that the attribute words do not recognise is judged by the model's own quote (V3–V6):
# A proven → shown; B unrelated extra → dropped as a fix; C unexplained words → invented (retry, then clarify).

ROUTES = yaml.safe_load(DEFAULT_ROUTES_FILE.read_text())
DETECTOR = ProjectionDetector(ROUTES)


def ground_display(index, question: str, plan: dict, evidence: dict | None):
    mask = index.mask(question)
    out = resolve_plan(plan, index, mask, question)
    assert not out.problem, out.problem
    return check_plan(
        out.plan, question, mask, index, scan_question(mask.text, TODAY), ANCHORS,
        projection_detector=DETECTOR, display_evidence=evidence,
    )  # fmt: skip


def lookup(*attributes: str) -> dict:
    return {"action": "lookup", "lookup": {"residents": ["resident_1"], "attributes": list(attributes)}}


async def test_display_field_proven_by_its_quote(index):
    """The staging question: the model's quote names care type in the schema's own words ("care")."""
    q = "Eleanor Vance belongs to which care ?"
    g = ground_display(index, q, lookup("care_type"), {"care_type": ["belongs to which care"]})
    assert g.ok and g.plan.output_fields == ["care_type"] and not g.fixes
    assert g.display_proof == {"care_type": "evidence:'belongs to which care'"}


async def test_without_evidence_the_attribute_words_alone_decide(index):
    """Deterministic and template plans (no evidence): unchanged behaviour."""
    g = ground_display(index, "Eleanor Vance belongs to which care ?", lookup("care_type"), None)
    assert not g.ok and g.invented == ["show care type"] and not g.display_proof


async def test_multi_field_question_with_one_recognised_and_one_proven_field(index):
    q = "What is Eleanor Vance's room number and which care is she in?"
    g = ground_display(index, q, lookup("room_number", "care_type"),
                       {"room_number": ["room number"], "care_type": ["which care"]})  # fmt: skip
    assert g.ok and g.plan.output_fields == ["room_number", "care_type"]
    assert set(g.display_proof) == {"care_type"}  # room number is recognised by the attribute words


async def test_multi_field_lookup_sharing_one_quote(index):
    """V5 counts only judged fields: a recognised field sharing the lookup's single quote does not block."""
    q = "What is Eleanor Vance's room number and which care is she in?"
    quote = "room number and which care"
    g = ground_display(index, q, lookup("room_number", "care_type"), {"room_number": [quote], "care_type": [quote]})
    assert g.ok and g.plan.output_fields == ["room_number", "care_type"]


async def test_a_recognised_field_left_out_is_still_missing(index):
    q = "Show Eleanor Vance's room number and care type"
    g = ground_display(index, q, lookup("room_number"), {"room_number": ["room number"]})
    assert not g.ok and g.missing == ["show care type"]


@pytest.mark.parametrize("quote", ["care", "Who is"])
async def test_unrelated_extra_field_is_dropped(index, quote):
    """"care" belongs to "primary care physician" (another field's phrase, V4); "Who is" has no meaningful word. Every
    word is accounted for deterministically, so the extra is dropped without a retry."""
    q = "Who is Eleanor Vance's primary care physician?"
    g = ground_display(index, q, lookup("primary_physician", "care_type"),
                       {"primary_physician": ["primary care physician"], "care_type": [quote]})  # fmt: skip
    assert g.ok and g.plan.output_fields == ["primary_physician"]
    assert g.dropped_display == ["care_type"] and g.fixes == ["dropped display field care type the question does not ask for"]


async def test_wrong_semantic_mapping_is_not_accepted(index):
    """diet → care_type: the quote is real but no schema word ties it to care type. Never shown, never dropped
    silently: a correctable problem naming the word, so the model retries and the user is asked if it fails again."""
    g = ground_display(index, "What is Eleanor Vance's diet?", lookup("care_type"), {"care_type": ["diet"]})
    assert not g.ok and g.correctable and not g.dropped_display
    assert g.invented == ['show care type (no clear evidence in "diet")'] and g.unexplained == ["diet"]
    assert '"diet"' in g.hint() and "unsupported" in g.hint()


async def test_two_fields_cannot_share_one_quote(index):
    q = "Show Eleanor Vance's room and which care"
    g = ground_display(index, q, lookup("care_type", "care_team"), {"care_type": ["which care"], "care_team": ["which care"]})
    assert not g.ok and g.correctable
    assert {x.split(" (")[0] for x in g.invented} == {"show care type", "show care team"}


async def test_action_words_alone_never_justify_a_display_field(index):
    """(b′): the operation's words ("Show me") are not evidence for a field."""
    g = ground_display(index, "Show me Eleanor Vance", lookup("care_type"), {"care_type": ["Show me"]})
    assert not g.ok and g.correctable and not g.dropped_display
    assert g.display_proof["care_type"].startswith("unexplained:")


async def test_dropping_never_widens_a_lookup_to_the_whole_profile(index):
    """An unrelated extra that is the ONLY field shown is not dropped (an empty lookup = the full profile)."""
    g = ground_display(index, "Who is Eleanor Vance?", lookup("care_type"), {"care_type": ["Who is"]})
    assert not g.ok and g.invented == ["show care type"] and not g.dropped_display


@pytest.mark.parametrize(
    ("question", "plan"),
    [
        # an invented filter: a quote for a display field never justifies a condition
        ("How many residents are active?",
         {"action": "count", "filters": {"status": {"include": ["active"]}, "care_type": {"include": ["memory_care"]}}}),
        # invented grouping
        ("How many residents are active?",
         {"action": "breakdown", "group_by": ["gender"], "filters": {"status": {"include": ["active"]}}}),
        # an ordering and limit the question does not ask for
        ("List the active residents",
         {"action": "list", "filters": {"status": {"include": ["active"]}}, "sort": {"field": "age", "direction": "desc"},
          "limit": 3}),
        # an invented aggregate
        ("How many residents are active?",
         {"action": "aggregate", "aggregate": {"op": "avg", "field": "age"}, "filters": {"status": {"include": ["active"]}}}),
    ],
)  # fmt: skip
async def test_conditions_grouping_sorting_and_aggregates_stay_strict(index, question, plan):
    """Display evidence changes nothing outside display fields, even when the quotes name those fields."""
    evidence = {"care_type": ["active"], "gender": ["residents"], "age": ["active residents"]}
    without = ground_display(index, question, plan, None)
    with_evidence = ground_display(index, question, plan, evidence)
    assert (with_evidence.missing, with_evidence.invented, with_evidence.blocking, with_evidence.fixes) == (
        without.missing, without.invented, without.blocking, without.fixes)
    assert with_evidence.plan == without.plan
    assert not without.ok or without.fixes  # each case is rejected or corrected today


# ---------------------------------------------------------------- the previous turn's people (conversation memory)
# A previous turn's person_N may be looked up again only when R1 the question genuinely refers back (server-side
# resolver: a pronoun or demonstrative phrase), R2 it names no person of its own, R3 there is a previous turn.
# The model's uses_previous never decides it.

RESOLVER = ReferenceResolver(ROUTES)
# what the previous turn remembered: "Eleanor" was both a resident and a staff member's first name
INHERITED = {"person_1": {"staff": ["Eleanor Okafor"], "residents": ["RES-1001"], "family": []}}


def ground_follow_up(index, question: str, plan: dict, has_previous: bool = True, uses_previous: bool = True):
    previous = {} if has_previous else None  # {}: a previous turn exists (here a lookup, so no earlier conditions)
    mask = index.mask(question, family=True)
    mask.inherited_persons = dict(INHERITED)
    out = resolve_plan(plan, index, mask, question)
    assert not out.problem, out.problem
    return check_plan(
        out.plan, question, mask, index, scan_question(mask.text, TODAY), ANCHORS, previous, uses_previous,
        reference_resolver=RESOLVER, projection_detector=DETECTOR,
    )  # fmt: skip


def status_of(who: str = "person_1") -> dict:
    return {"action": "lookup", "lookup": {"residents": [who], "attributes": ["status"]}}


@pytest.mark.parametrize("question", ["what is their status ?", "what is her status?", "what is his status?",
                                      "and what is their status?"])  # fmt: skip
async def test_a_genuine_back_reference_may_reuse_the_previous_person(index, question):
    g = ground_follow_up(index, question, status_of())
    assert g.ok, g.problems()
    assert g.plan.lookup.residents == ["RES-1001"]


async def test_a_genuine_back_reference_works_without_the_models_flag(index):
    """The server proved the reference: the model's uses_previous (here false) is not needed."""
    g = ground_follow_up(index, "what is their status ?", status_of(), uses_previous=False)
    assert g.ok, g.problems()


@pytest.mark.parametrize("question", ["what is the current status ?", "and what is the status?", "status please"])
async def test_the_models_uses_previous_alone_never_reuses_a_previous_person(index, question):
    """No pronoun or demonstrative points back ("and ..." only continues the conversation): rejected, even though the
    model says uses_previous."""
    g = ground_follow_up(index, question, status_of(), uses_previous=True)
    assert not g.ok and any(x.startswith('resident "') for x in g.invented), g.problems()


async def test_without_a_previous_turn_a_previous_person_is_never_reused(index):
    g = ground_follow_up(index, "what is their status ?", status_of(), has_previous=False)
    assert not g.ok and any(x.startswith('resident "') for x in g.invented)


@pytest.mark.parametrize("question", [
    "What is Arthur Pendleton's status, and their room?",  # a resident named in this question
    "what is their status, Sarah Jenkins?",                # a staff member named in this question
    "what is their status for RES-1002?",                  # a typed resident id
])  # fmt: skip
async def test_a_newly_named_person_prevents_reusing_the_previous_one(index, question):
    g = ground_follow_up(index, question, status_of())
    assert not g.ok and any(x.startswith('resident "') for x in g.invented), g.problems()
