"""Mentions and disclosures of an answered turn."""

from types import SimpleNamespace

from app.engine.turn import TurnRecord
from app.memory.mentions import MAX_PER_KIND, disclosures_of, mentions_of
from app.schema.plan import QueryPlan

INDEX = SimpleNamespace(display_by_id={f"RES-{i}": f"Resident {i}" for i in range(100)})


def _record(**kw) -> TurnRecord:
    return TurnRecord(index=INDEX, **kw)


def test_a_long_list_keeps_ten_mentions_but_counts_all():
    rows = [{"residentId": f"RES-{i}", "firstName": "R", "lastName": str(i)} for i in range(30)]
    mentions, counts = mentions_of(_record(data=SimpleNamespace(rows=rows, looked_up=None, staff_rows=None)))
    assert len(mentions) == MAX_PER_KIND and counts == {"resident": 30}
    assert mentions[0].label == "Resident 0"  # the name the caller's index knows


def test_named_bound_and_staff_rows_are_mentions_once():
    record = _record(
        named=[("resident", "RES-1"), ("staff", "Nurse Ann")],
        bound=[{"kind": "resident", "key": "RES-1", "label": "Resident 1"}],
        data=SimpleNamespace(rows=[], looked_up=[{"residentId": "RES-1"}],
                             staff_rows=[{"name": "Nurse Ann", "designation": "Nurse"}]),
    )  # fmt: skip
    mentions, counts = mentions_of(record)
    assert counts == {"resident": 1, "staff": 1}
    assert {m.key for m in mentions} == {"RES-1", "Nurse Ann|Nurse"}  # the designated record, not the bare name


def test_no_answer_means_no_disclosures():
    assert disclosures_of(_record()) == []
    assert disclosures_of(_record(plan=QueryPlan(action="clarify", message="?"))) == []
    assert disclosures_of(_record(plan=QueryPlan(action="count"))) == ["residents"]
