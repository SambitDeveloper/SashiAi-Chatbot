"""The collection registry (resident_schema.yaml `collections`, app/data/schema_config.py) holds every plan field ONCE:
the field lists, field maps, value sets and labels the app uses are exactly what the registry derives."""

from app.data import repository
from app.data.schema_config import collection_of, collections, entities, field_spec, registry_fields
from app.engine import describe
from app.models import plan
from app.nlu import request_ir

ALL_FILTERS = ("value", "text", "number", "date", "count")


def _values(name: str, entity: str | None = None) -> tuple[str, ...]:
    return tuple(field_spec(name, entity).values)


def test_entities_and_value_sets():
    assert entities() == plan.Entity.__args__
    assert _values("status") == plan.Status.__args__
    assert _values("care_type") == plan.CareType.__args__
    assert _values("gender") == plan.Gender.__args__
    assert _values("staff_status", "staff") == plan.StaffStatus.__args__
    assert _values("staff_type", "staff") == plan.StaffType.__args__
    assert _values("family_type") == plan.FamilyType.__args__
    assert _values("family_flags") == plan.FamilyFlag.__args__


def test_the_field_lists_of_the_plan_and_the_model_contract():
    assert set(registry_fields(kinds=("value", "text"), filter=True)) == set(request_ir.SET_FIELDS)
    assert registry_fields(kinds=("date",)) == request_ir.DATE_FIELDS
    assert set(registry_fields(kinds=("count",))) == set(request_ir.COUNT_FIELDS)
    assert set(registry_fields(kinds=("number", "date", "count"))) == set(request_ir.RANGE_FIELDS)
    assert registry_fields(group=True) == request_ir.GROUP_FIELDS == plan.GroupField.__args__
    assert set(registry_fields(sort=True)) == set(request_ir.SORT_FIELDS) == set(plan.SortField.__args__)
    assert set(registry_fields(show=True)) == set(request_ir.ATTRIBUTES) == set(plan.Attribute.__args__)
    assert registry_fields("resident", group=True) == plan.RESIDENT_GROUP_FIELDS
    assert registry_fields("staff", group=True) == plan.STAFF_GROUP_FIELDS
    assert registry_fields("staff", sort=True) == plan.STAFF_SORT_FIELDS
    assert set(registry_fields("staff", show=True)) == set(plan.STAFF_ATTRIBUTES)
    assert set(registry_fields("staff", show=True, single=True)) == set(plan.STAFF_SINGLE_RECORD)
    assert set(registry_fields("staff", kinds=ALL_FILTERS, own=True)) == set(plan.STAFF_ONLY_FIELDS)
    assert registry_fields("staff", kinds=("value", "text")) == plan.STAFF_ENTITY_SET_FIELDS
    assert registry_fields("resident", kinds=ALL_FILTERS, via="staff") == plan.STAFF_RELATION_FIELDS
    assert registry_fields("resident", show=True, via="staff") == plan.STAFF_RELATION_ATTRIBUTES
    assert set(registry_fields("resident", kinds=("text",), via=None)) == set(plan.TEXT_MATCH_FIELDS)
    assert set(registry_fields("staff", kinds=("text",))) == set(plan.STAFF_TEXT_MATCH_FIELDS)


def test_the_field_maps():
    residents = collection_of("resident").fields
    assert {n: f.view for n, f in residents.items() if f.view and n in repository.FIELD_MAP} == repository.FIELD_MAP
    assert {n for n, f in residents.items() if f.view and f.kind != "show" or n == "family_members"} == set(
        repository.FIELD_MAP
    )
    assert {n: f.view for n, f in collection_of("staff").fields.items()} == plan.STAFF_FIELD_MAP
    assert set(registry_fields("resident", kinds=("value", "text"), filter=True)) == set(repository.SET_FILTER_FIELDS)


def test_the_labels():
    def labels(attr, **flags):
        out = {}
        for c in collections().values():
            if c.source:  # beds, transport ...: their own labels (tests/test_collections.py)
                continue
            for f in c.fields.values():
                if getattr(f, attr) and all(getattr(f, k) == v for k, v in flags.items()):
                    out.setdefault(f.name, getattr(f, attr))
        return out

    assert [(n, x) for n, x in labels("label").items() if field_spec(n).kind in ("value", "text")] == [
        (n, x) for n, x in describe._SET_FIELDS if n not in {f for c in collections().values() if c.source for f in c.fields}
    ]
    assert labels("group_label").items() <= describe.GROUP_LABELS.items()
    assert labels("show_label").items() <= describe.ATTRIBUTE_LABELS.items()
    assert field_spec("status").values == describe.STATUS_LABELS
    assert field_spec("care_type").values == describe.CARE_TYPE_LABELS
    assert field_spec("staff_type", "staff").values == describe.STAFF_TYPE_LABELS
    assert field_spec("family_flags").values == describe.FAMILY_FLAG_LABELS
