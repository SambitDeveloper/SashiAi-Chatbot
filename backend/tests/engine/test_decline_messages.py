"""When the model declines, the user reads a backend-written answer that fits the KIND of question:

  • a care question asking for something the records lack → "The … records can't answer "<the user's words>"";
  • a question outside the care domain altogether → the assistant's off-topic answer (what it is for), never
    "ask the question without that part".

The kind comes from existing classifiers only: care-domain evidence in the question (named people, registered field
phrases and collection words, entity nouns, staff words, a reference to the previous turn), then the topic gate's
embedding verdict when it ran. No question lists; the model's own explanation never reaches the user."""

import pytest

from app.engine.messages import GATE_MESSAGE
from app.nlu.topic_gate import GateResult
from tests.conftest import FakeTranslator


def _declined(evidence: str, action: str = "unsupported", unsupported: list | None = None) -> dict:
    return {"request_ir": {
        "action": action, "action_status": "supported", "action_evidence": evidence, "where": None,
        "unsupported": unsupported or [], "unresolved": [], "ambiguous": [], "message": "MODEL WORDING",
    }}  # fmt: skip


class StubGate:
    """The topic gate's verdict without the embedding model: borderline (never blocks), leaning one way."""

    def __init__(self, resident: float, off_topic: float):
        self.verdict = GateResult(False, resident, off_topic)

    def check(self, text: str) -> GateResult:
        return self.verdict


async def _ask(make_service, question: str, model_question: str, ir: dict, gate=None):
    fake = FakeTranslator({model_question: [ir]})
    service = await make_service(fake)
    if gate is not None:
        service.gate = gate
    r = await service.handle(question)
    assert len(fake.calls) == 1  # one model call: the decline is not retried
    return r


# ---------------------------------------------------------------- outside the care domain
@pytest.mark.parametrize(
    ("question", "ir"),
    [
        ("tell me a joke", _declined("tell me a joke")),                       # declined, no diagnostics
        ("will it rain tomorrow", _declined("will it rain tomorrow", action="clarify")),  # asked to clarify
        ("tell me a joke", _declined("tell me", unsupported=[{"reason": "not data", "evidence": "joke"}])),  # listed
    ],
)
async def test_an_off_topic_question_gets_the_off_topic_answer(make_service, question, ir):
    r = await _ask(make_service, question, question, ir)
    text = r["response"]["summaryText"]
    assert text == GATE_MESSAGE
    assert "without that part" not in text and "can't answer" not in text and "MODEL WORDING" not in text
    assert r["mcpCall"] is None and r["modelPlans"][-1]["off_topic"] is True


async def test_the_topic_gate_verdict_decides_when_the_words_show_no_care_domain(make_service):
    """No care-domain words: the gate's borderline verdict (closer to its off-topic examples) decides."""
    q = "what is the best recipe for pasta"
    r = await _ask(make_service, q, q, _declined("best recipe for pasta"), gate=StubGate(resident=0.41, off_topic=0.44))
    assert r["response"]["summaryText"] == GATE_MESSAGE


# ---------------------------------------------------------------- care questions asking for missing data
@pytest.mark.parametrize(
    ("question", "model_question", "quote"),
    [
        ("What is Eleanor Vance's preferred language?", "What is resident_1's preferred language?", "preferred language"),
        ("What is the preferred language of the residents?", None, "preferred language"),  # an entity noun
        ("What colour are the beds?", None, "colour"),                                       # a collection word
        ("Which staff speak Spanish?", None, "speak Spanish"),                               # a staff word
    ],
)
async def test_a_care_question_for_missing_data_names_the_users_words(make_service, question, model_question, quote):
    r = await _ask(make_service, question, model_question or question, _declined(quote))
    text = r["response"]["summaryText"]
    assert f'can\'t answer "{quote}"' in text and text != GATE_MESSAGE and "MODEL WORDING" not in text
    assert r["modelPlans"][-1]["off_topic"] is False


async def test_the_topic_gate_verdict_keeps_a_borderline_care_question_specific(make_service):
    q = "what is the preferred language"  # no care-domain word; the gate leans towards the care examples
    r = await _ask(make_service, q, q, _declined("preferred language"), gate=StubGate(resident=0.47, off_topic=0.40))
    assert r["response"]["summaryText"].startswith('The resident records can\'t answer "preferred language"')


async def test_care_domain_words_win_over_a_gate_leaning_off_topic(make_service):
    """A registered field or a named resident is care-domain evidence, whatever the embedding similarity says."""
    q = "What is Eleanor Vance's preferred language?"
    r = await _ask(make_service, q, "What is resident_1's preferred language?", _declined("preferred language"),
                   gate=StubGate(resident=0.30, off_topic=0.60))  # fmt: skip
    assert 'can\'t answer "preferred language"' in r["response"]["summaryText"]


async def test_a_follow_up_about_the_previous_answer_is_a_care_question(make_service):
    """"their" with an earlier turn points back to residents; without one ("will it rain") it says nothing."""
    q = "what is their preferred language"
    active = {"action": "count", "filters": {"status": {"include": ["active"]}}}
    fake = FakeTranslator({"How many residents are active?": active, q: [_declined("preferred language")]})
    service = await make_service(fake)
    first = await service.handle("How many residents are active?", session_id="s-decline")
    assert first["response"]["count"] > 0
    r = await service.handle(q, session_id="s-decline")
    assert 'can\'t answer "preferred language"' in r["response"]["summaryText"]
    assert r["modelPlans"][-1]["off_topic"] is False
