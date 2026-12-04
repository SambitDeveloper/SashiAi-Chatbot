"""Back-references to one person of an earlier turn: detection, look-back binding, revalidation, and asking.

Safety rule under test: a reference is bound only when exactly one person of the wanted kind fits in the newest turn
that mentions anyone of that kind; otherwise (several, none, gone from view, memory unavailable) the user is asked.
Gender is never used."""

from datetime import UTC, datetime

import pytest
import yaml

from app.data.memory_repository import MemoryResidentRepository
from app.memory.models import Mention, RecentTurn, TurnPayload
from app.memory.references import UNAVAILABLE_MESSAGE, BackReferenceResolver, rewrite
from app.nlu.vocabulary import EntityIndex
from app.schema import INTENT_ROUTES_FILE

ELEANOR = Mention("resident", "RES-1001", "Eleanor Vance")
ARTHUR = Mention("resident", "RES-1002", "Arthur Pendleton")
SARAH = Mention("staff", "Nurse Sarah Jenkins, RN|Nurse", "Nurse Sarah Jenkins, RN")
GONE = Mention("resident", "RES-9999", "Nobody Here")


@pytest.fixture(scope="module")
def resolver() -> BackReferenceResolver:
    return BackReferenceResolver(yaml.safe_load(INTENT_ROUTES_FILE.read_text(encoding="utf-8")))


@pytest.fixture
async def index() -> EntityIndex:
    return EntityIndex(await MemoryResidentRepository().vocabulary())


def turn(*mentions: Mention, seq: int = 1, counts: dict | None = None) -> RecentTurn:
    by_kind: dict[str, int] = {}
    for m in mentions:
        by_kind[m.kind] = by_kind.get(m.kind, 0) + 1
    payload = TurnPayload(question="q", result={}, mentions=list(mentions), mention_counts=counts or by_kind)
    return RecentTurn(seq=seq, created_at=datetime.now(UTC), payload=payload)


def bind(resolver, index, question, window):
    return resolver.bind(question, index.mask(question, family=True), index, window)


# ---------------------------------------------------------------------- detection
@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is her room?", "What is Eleanor Vance's room?"),
        ("Who is his care manager?", "Who is Eleanor Vance's care manager?"),
        ("Tell me about her", "Tell me about Eleanor Vance"),
        ("Tell me about her?", "Tell me about Eleanor Vance?"),
        ("Is she active?", "Is Eleanor Vance active?"),
        ("What room is that resident in?", "What room is Eleanor Vance in?"),
        ("Show me him today", "Show me Eleanor Vance today"),
    ],
)
async def test_one_fit_is_bound_and_written_into_the_question(resolver, index, question, expected):
    b = bind(resolver, index, question, [turn(ELEANOR)])
    assert b.message is None and b.question == expected
    assert b.bound == [ELEANOR.as_dict()]


@pytest.mark.parametrize("question", ["How many residents are active?", "Eleanor Vance and her room",
                                      "How many of them are female?", "List their rooms"])  # fmt: skip
async def test_no_back_reference_runs_as_typed(resolver, index, question):
    b = bind(resolver, index, question, [turn(ELEANOR)])
    assert b.question is None and b.message is None and b.bound == []


# ---------------------------------------------------------------------- look-back
async def test_newest_turn_with_a_fit_wins(resolver, index):
    window = [turn(ARTHUR, seq=3), turn(ELEANOR, seq=2)]  # newest first
    assert bind(resolver, index, "What is her room?", window).bound == [ARTHUR.as_dict()]


async def test_turns_about_nobody_are_skipped(resolver, index):
    window = [turn(seq=3), turn(ELEANOR, seq=2)]
    assert bind(resolver, index, "What is her room?", window).bound == [ELEANOR.as_dict()]


async def test_two_people_in_the_newest_fitting_turn_are_asked_about(resolver, index):
    b = bind(resolver, index, "What is her room?", [turn(ELEANOR, ARTHUR), turn(ELEANOR, seq=0)])
    assert b.question is None and b.bound == []
    assert b.message == "Who do you mean: Eleanor Vance or Arthur Pendleton?"
    assert b.options == [{"label": "Eleanor Vance", "query": "What is Eleanor Vance's room?"},
                         {"label": "Arthur Pendleton", "query": "What is Arthur Pendleton's room?"}]


async def test_gender_is_never_used(resolver, index):
    """A resident and a staff member in one turn: "her" fits both → ask (never decided by the pronoun's gender)."""
    for pronoun in ("her", "his"):
        b = bind(resolver, index, f"What is {pronoun} phone number?", [turn(ELEANOR, SARAH)])
        assert b.message is not None and b.bound == []


async def test_a_kind_noun_narrows_the_fit(resolver, index):
    b = bind(resolver, index, "What room is that resident in?", [turn(ELEANOR, SARAH)])
    assert b.bound == [ELEANOR.as_dict()]
    b = bind(resolver, index, "What is that staff member's phone?", [turn(ELEANOR, SARAH)])
    assert b.bound == [SARAH.as_dict()]


async def test_more_people_than_stored_is_ambiguous(resolver, index):
    """A list of 30 residents keeps 10 mentions but counts 30: "her" is asked about, never bound to a stored one."""
    b = bind(resolver, index, "What is her room?", [turn(ELEANOR, counts={"resident": 30})])
    assert b.message is not None and b.bound == []


async def test_nobody_in_the_window_is_asked_about(resolver, index):
    assert bind(resolver, index, "What is her room?", []).message == "Who do you mean? Please say their name."


async def test_someone_no_longer_visible_is_never_named(resolver, index):
    b = bind(resolver, index, "What is her room?", [turn(GONE)])
    assert b.bound == [] and "Nobody" not in b.message


async def test_memory_unavailable_asks_instead_of_guessing(resolver, index):
    assert bind(resolver, index, "What is her room?", None).message == UNAVAILABLE_MESSAGE
    assert bind(resolver, index, "How many residents are active?", None).message is None  # stand-alone still runs


async def test_a_registry_record_reference_is_asked_about(resolver, index):
    b = bind(resolver, index, "What time is that ride?", [turn(ELEANOR)])
    assert b.bound == [] and b.message.startswith("Which transport request do you mean?")


def test_rewrite_replaces_from_the_end():
    from app.memory.references import BackReference

    refs = [BackReference(8, 11, frozenset({"resident"}), True), BackReference(21, 24, frozenset({"resident"}), False)]
    assert rewrite("What is her room, is she ok", refs, "Ann Lee") == "What is Ann Lee's room, is Ann Lee ok"


# ---------------------------------------------------------------------- "this person": any kind of person
@pytest.mark.parametrize("phrase", ["this person", "that person", "the same person"])
async def test_this_person_binds_one_remembered_resident(resolver, index, phrase):
    b = bind(resolver, index, f"What is the current status of {phrase}?", [turn(ELEANOR)])
    assert b.message is None and b.question == "What is the current status of Eleanor Vance?"
    assert b.bound == [ELEANOR.as_dict()]


async def test_this_person_binds_one_remembered_staff_member(resolver, index):
    b = bind(resolver, index, "What is the phone number of this person?", [turn(SARAH)])
    assert b.message is None and b.bound == [SARAH.as_dict()]
    assert b.question == "What is the phone number of Nurse Sarah Jenkins, RN?"


async def test_this_person_with_several_candidates_is_asked_about(resolver, index):
    """A resident and a staff member in the newest turn: "person" fits both kinds, so the user is asked."""
    b = bind(resolver, index, "What is the status of this person?", [turn(ELEANOR, SARAH)])
    assert b.question is None and b.bound == []
    assert b.message == "Who do you mean: Eleanor Vance or Nurse Sarah Jenkins, RN?"


async def test_this_person_no_longer_visible_is_never_named(resolver, index):
    b = bind(resolver, index, "What is the status of this person?", [turn(GONE)])
    assert b.bound == [] and "Nobody" not in b.message


def test_a_noun_listed_under_several_kinds_keeps_every_kind(resolver):
    assert resolver._kind_of["person"] == frozenset({"resident", "staff"})
    assert resolver._kind_of["resident"] == frozenset({"resident"})
    assert resolver._kind_of["staff member"] == frozenset({"staff"})
