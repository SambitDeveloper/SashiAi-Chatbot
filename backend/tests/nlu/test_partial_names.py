"""Partial-name identity resolution (staging q_642af3ff67b9): "Chirag Mankani belongs to which care?" returned the care type
of a DIFFERENT resident, "Assigneesdf Chirag", because the single word "Chirag" equals that resident's last name.

Rule under test: a single word is a resident only when every other word of the name the user typed around it (any case,
up to punctuation or a possessive) belongs to that resident's name; a staff member's full name is never split into a
resident's partial name. Anything else fails safely: no resident is guessed, another person's data is never returned.
Fixture names are fictional (tests/data); the staging shape is reproduced with a resident "Assigneesdf Chirag"."""

import asyncio
import json

import pytest

from app.data.memory_repository import MemoryResidentRepository
from app.engine.service import QueryService
from app.nlu.vocabulary import EntityIndex
from tests.conftest import FakeTranslator

STAFF = json.load(open("tests/data/staffs.json", encoding="utf-8"))
CHIRAG_STAFF = {"_id": "st-c", "cName": "c-c", "name": "Chirag Mankani", "designation": "Nurse", "active": True,
                "facilityId": "East Wing"}  # fmt: skip
VANCE_STAFF = {"_id": "st-v", "cName": "c-v", "name": "Vance Okafor", "designation": "Nurse", "active": True,
               "facilityId": "East Wing"}  # fmt: skip


def _records() -> list[dict]:
    records = json.load(open("tests/data/residents.json", encoding="utf-8"))
    base = records[1]
    records.append({**base, "residentId": "RES-2001", "id": "x2001", "firstName": "Assigneesdf", "lastName": "Chirag",
                    "careType": "skilled_nursing"})  # fmt: skip
    records.append({**base, "residentId": "RES-2002", "id": "x2002", "firstName": "Mary Anne", "lastName": "Smithers",
                    "careType": "memory_care"})  # fmt: skip
    return records


def _repo(*extra_staff: dict) -> MemoryResidentRepository:
    return MemoryResidentRepository(records=_records(), staff=[*STAFF, *extra_staff])


def _index(*extra_staff: dict) -> EntityIndex:
    return EntityIndex(asyncio.run(_repo(*extra_staff).vocabulary()))


NO_STAFF = _index()
WITH_STAFF = _index(CHIRAG_STAFF, VANCE_STAFF)


def _residents_named(mask) -> set[str]:
    """Every resident the masking lets the question be about: resident placeholders and person_N resident candidates."""
    ids = {i for v in mask.placeholders.values() for i in v}
    for persons in (mask.persons, mask.model_persons):
        ids |= {i for c in persons.values() for i in (c or {}).get("residents") or []}
    return ids


# ---------------------------------------------------------------- a longer, different name is never a resident
@pytest.mark.parametrize("index", [NO_STAFF, WITH_STAFF], ids=["unknown-name", "staff-name"])
@pytest.mark.parametrize("question", [
    "Chirag Mankani belongs to which care ?",
    "chirag mankani belongs to which care ?",
    "CHIRAG Mankani belongs to which care ?",
    "Chirag MANKANI's care type",
    "Mankani Chirag belongs to which care ?",
    "What care does Chirag Mankani get?",
])  # fmt: skip
def test_chirag_mankani_never_resolves_to_assigneesdf_chirag(index, question):
    assert "RES-2001" not in _residents_named(index.mask(question, family=True))


def test_eleanor_smith_is_not_eleanor_vance():
    assert "RES-1001" not in _residents_named(NO_STAFF.mask("Eleanor Smith belongs to which care ?", family=True))


@pytest.mark.parametrize("question", ["Chirag Mankani belongs to which care ?", "Vance Okafor belongs to which care ?"])
def test_a_staff_members_full_name_resolves_to_the_staff_member(question):
    m = WITH_STAFF.mask(question, family=True)
    assert m.placeholders == {}  # never a resident placeholder
    [candidates] = m.model_persons.values()
    assert candidates["residents"] == [] and len(candidates["staff"]) == 1


# ---------------------------------------------------------------- legitimate names keep working
@pytest.mark.parametrize(("question", "resident"), [
    ("Tell me about Roosevelt", None),            # several residents share it: still a resident placeholder
    ("Is Vance active?", "RES-1001"),
    ("Show Vance's room", "RES-1001"),
    ("What is Eleanor Vance's care type?", "RES-1001"),
    ("Anne Smithers care type", "RES-2002"),      # "Anne" belongs to Mary Anne Smithers's own name
    ("What is Mary Anne Smithers's care type?", "RES-2002"),
])  # fmt: skip
def test_single_names_possessives_and_genuine_partial_names_still_resolve(question, resident):
    m = NO_STAFF.mask(question, family=True)
    assert m.placeholders, m.text
    if resident:
        assert list(m.placeholders.values()) == [[resident]]


def test_a_genuine_partial_name_is_masked_whole_nothing_left_behind():
    m = NO_STAFF.mask("Anne Smithers care type", family=True)
    assert m.text == "resident_1 care type" and m.originals == {"resident_1": "Anne Smithers"}


def test_a_shared_single_word_with_a_staff_member_stays_a_person_with_both_candidates():
    """Only "Chirag" typed: genuinely ambiguous between the resident and the staff member (existing behaviour)."""
    m = WITH_STAFF.mask("Chirag belongs to which care ?", family=True)
    [candidates] = m.model_persons.values()
    assert candidates["residents"] == ["RES-2001"] and candidates["staff"] == ["Chirag Mankani"]


# ---------------------------------------------------------------- end to end: never another person's data
def _care_lookup(who: str) -> dict:
    return {"request_ir": {
        "action": "lookup", "action_status": "supported", "action_evidence": "belongs to which care", "entity": "resident",
        "where": None, "unsupported": [], "unresolved": [], "ambiguous": [],
        "lookup": {"residents": [who], "attributes": ["care_type"], "status": "supported", "evidence": "belongs to which care"},
    }}  # fmt: skip


@pytest.mark.parametrize("staffed", [False, True], ids=["unknown-name", "staff-name"])
@pytest.mark.parametrize("question", ["Chirag Mankani belongs to which care ?", "chirag mankani belongs to which care ?",
                                      "CHIRAG Mankani belongs to which care ?"])  # fmt: skip
@pytest.mark.parametrize("model_wrote", ["person_1", "resident_1", "Chirag Mankani", "Chirag"])
async def test_the_other_residents_care_type_is_never_returned(settings, staffed, question, model_wrote):
    """Whatever the model writes for the person, the answer never carries Assigneesdf Chirag's care type."""
    repo = _repo(CHIRAG_STAFF) if staffed else _repo()
    model_question = "person_1 belongs to which care ?" if staffed else question
    fake = FakeTranslator({model_question: [_care_lookup(model_wrote)] * 2})
    service = QueryService(repo, fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question)
    text = json.dumps(r)
    assert "Skilled Nursing" not in text and "skilled_nursing" not in text  # never the other resident's care data
    assert r["mcpCall"] is None and "attributeSpotlight" not in r["response"]  # no query ran, no fact answered
    assert r["response"].get("needsClarification")
    # NOTE (reported, not changed here): when the model writes the bare word "Chirag", grounding's rejection message
    # names the resident it refused ("not asked: resident …"); see the report for the proposed follow-up.


# ---------------------------------------------------------------- a name nobody has: "couldn't find", no model call
# (decision 2026-12-04: a deleted resident is invisible to the chatbot, so it gets the same answer as any unknown name)
@pytest.mark.parametrize(("question", "typed"), [
    ("chirag mankani belongs to which care ?", "chirag mankani"),
    ("Chirag Mankani belongs to which care ?", "Chirag Mankani"),
    ("CHIRAG MANKANI's care type", "CHIRAG MANKANI"),
    ("Eleanor Smith belongs to which care ?", "Eleanor Smith"),
])  # fmt: skip
async def test_a_name_nobody_has_is_reported_not_found_without_the_model(settings, question, typed):
    fake = FakeTranslator({})  # any model call fails the test
    service = QueryService(_repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question)
    assert fake.calls == [] and r["mcpCall"] is None and r["modelCalls"] == 0
    assert r["response"]["summaryText"] == (
        f'I couldn\'t find a resident named "{typed}". Please check the spelling or use their full name.')
    assert "Assigneesdf" not in json.dumps(r) and "Vance" not in r["response"]["summaryText"].replace(typed, "")


@pytest.mark.parametrize("question", ["Is Vance active?", "Tell me about Roosevelt", "Show Vance's room",
                                      "Anne Smithers care type", "residents cared for by Sarah Jenkins",
                                      "How many residents are active?", "is vance active"])  # fmt: skip
def test_known_names_and_ordinary_questions_are_not_reported_unknown(question):
    assert NO_STAFF.mask(question, family=True).unresolved_names == []


def test_a_staff_members_full_name_is_not_unknown():
    assert WITH_STAFF.mask("Chirag Mankani belongs to which care ?", family=True).unresolved_names == []


async def test_a_model_decline_with_an_unknown_name_says_not_found(settings):
    """A resident is named too (so the model is asked), plus a name nobody has: the decline explains the unknown name."""
    q = "Is Chirag Mankani on Eleanor Vance's care team?"
    declined = {"request_ir": {"action": "unsupported", "action_status": "supported", "action_evidence": "care team",
                               "where": None, "unsupported": [], "unresolved": [], "ambiguous": []}}  # fmt: skip
    fake = FakeTranslator({"Is Chirag Mankani on resident_1's care team?": [declined]})
    service = QueryService(_repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(q)
    assert len(fake.calls) == 1
    assert r["response"]["summaryText"].startswith("I couldn't find a")
    assert '"Chirag Mankani"' in r["response"]["summaryText"]
