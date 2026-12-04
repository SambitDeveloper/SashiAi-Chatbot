"""Read-only access to app/schema/resident_schema.yaml: the filter semantics, and the collection registry (`collections`)
every plan field list, label and field map is derived from.

Both filter engines use this one source: `resident_view.to_mongo_filter` (MongoDB) and `repository.matches`
(in-memory test repository), so "what counts as missing" can never differ between them.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from app.schema import RESIDENT_SCHEMA_FILE

SCHEMA_FILE = RESIDENT_SCHEMA_FILE


@lru_cache
def schema_config() -> dict:
    return yaml.safe_load(SCHEMA_FILE.read_text(encoding="utf-8")) or {}


def list_fields() -> frozenset[str]:
    """View fields that hold a list (e.g. all assigned staff names)."""
    return frozenset(schema_config().get("list_fields") or [])


def missing_markers(view_field: str) -> list[Any]:
    """Values meaning "not recorded" for this view field: null, "" and the field's declared placeholder values."""
    declared = (schema_config().get("missing_values") or {}).get(view_field) or []
    return [None, "", *declared]


def is_missing(value: Any, view_field: str) -> bool:
    """True when the field has no real value: absent/None, "", a declared placeholder, or a list with no real value
    (an empty list included). Mirrors the MongoDB expressions built in resident_view._missing_clause."""
    markers = missing_markers(view_field)
    values = value if isinstance(value, list) else [value]
    return all(any(v == m for m in markers) for v in values)


def output_fields() -> dict[str, str]:
    """Plan attribute → view field for every attribute the schema can return, limited to view fields the mapping
    actually defines (an attribute whose field is not mapped is not supported)."""
    cfg = schema_config()
    mapped = set((cfg.get("fields") or {}).keys())
    if (cfg.get("relations") or {}).get("family"):  # fields the family relation derives (app/domain/relations.py)
        mapped |= {"familyCount", "familyMembers", "familyContacts"}
    if (cfg.get("relations") or {}).get("staff"):  # fields the staff relation derives (app/domain/staff.py)
        mapped |= {"careTeam", "primaryPhysician"}
    return {a: f for a, f in (cfg.get("output_fields") or {}).items() if f in mapped}


def identity_fields() -> list[str]:
    return list(schema_config().get("identity_fields") or [])


def single_record_only() -> frozenset[str]:
    return frozenset(schema_config().get("single_record_only") or [])


def comparable_fields() -> dict[str, dict]:
    """Plan field → {kind, ...} for fields that can be compared with another record (resident_schema.yaml `comparable`)."""
    return {k: dict(v or {}) for k, v in (schema_config().get("comparable") or {}).items()}


# ---------------------------------------------------------------------- the collection registry (`collections`)
FILTER_KINDS = ("value", "text", "number", "date", "count")


@dataclass(frozen=True)
class FieldSpec:
    """One plan field of one collection (resident_schema.yaml `collections.<name>.fields.<field>`)."""

    name: str
    kind: str  # value | text | number | date | count | show | sort
    view: str | None = None
    via: str | None = None  # relation it comes through (family, staff)
    own: bool = False  # staff entity only
    single: bool = False  # one looked-up record only
    filter: bool = False
    group: bool = False
    sort: bool = False
    show: bool = False
    label: str | None = None
    group_label: str | None = None
    show_label: str | None = None
    values: dict[str, str] | None = None  # value → label; None with from_data = the values recorded
    from_data: bool = False
    # collections read straight from a Care App collection: where the value is in the document
    paths: tuple[str, ...] = ()  # `from` (several = joined with spaces); relation.path for a related record
    fallback: str | None = None
    map: dict[Any, str] | None = None  # stored value → plan value
    local_time: bool = False  # a UTC instant, in the facility's time zone
    # answering without the model (app/nlu/direct_query.py collection_plan)
    aliases: dict[str, list[str]] = field(default_factory=dict)  # word → values
    group_words: tuple[str, ...] = ()
    missing_words: dict[str, dict] = field(default_factory=dict)  # word → implied conditions
    names_of: tuple[str, ...] = ()  # kinds of people (resident, staff, family) whose names are values of this field
    size: bool = False  # a number: how many items the list at `from` holds (a conversation's members)
    value_words: bool = True  # false: the values' own names are not question words (Sent, Read are also verbs)
    # number fields
    whole_years: bool = False  # age: whole numbers ("over 80" = 81 or older)
    unit: str | None = None  # what the stored number is in (miles, dollars, minutes)
    units: dict[str, float] = field(default_factory=dict)  # word → factor to the stored unit
    words: tuple[str, ...] = ()  # how people name the field
    vocabulary: bool = False  # text field: its recorded values are loaded so the fast path knows them
    many: bool = False  # several values per record (a conference's residents): a condition holds for ANY of them


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    entity: str
    label: str
    fields: dict[str, FieldSpec] = field(default_factory=dict)
    conditions_from: str | None = None  # a collection whose conditions apply to the related records
    reject_single: bool = False  # a single-record field in a list plan is refused (else left out of the list)
    # collections read straight from one Care App collection (see resident_schema.yaml section 9)
    source: dict[str, Any] = field(default_factory=dict)
    relations: dict[str, dict[str, Any]] = field(default_factory=dict)
    words: tuple[str, ...] = ()
    title: str | None = None
    one: str | None = None
    category: str | None = None


def _field(name: str, raw: dict) -> FieldSpec:
    kind = raw["kind"]
    values = raw.get("values")
    return FieldSpec(
        name=name, kind=kind, view=raw.get("view"), via=raw.get("via"), own=bool(raw.get("own")),
        single=bool(raw.get("single")), filter=bool(raw.get("filter", kind in FILTER_KINDS)),
        group=bool(raw.get("group")), sort=bool(raw.get("sort")), show=bool(raw.get("show")), label=raw.get("label"),
        group_label=raw.get("group_label"), show_label=raw.get("show_label"),
        values={str(k): str(v) for k, v in values.items()} if isinstance(values, dict) else None,
        from_data=values == "data", paths=tuple(src if isinstance(src := raw.get("from") or (), list) else [src]),
        fallback=raw.get("fallback"), map=raw.get("map"), local_time=bool(raw.get("local_time")),
        aliases={str(k): [str(v) for v in vs] for k, vs in (raw.get("aliases") or {}).items()},
        group_words=tuple(raw.get("group_words") or ()), missing_words=dict(raw.get("missing_words") or {}),
        names_of=tuple(n if isinstance(n := raw.get("names_of") or (), list) else [n]), size=bool(raw.get("size")),
        value_words=raw.get("value_words", True) is not False,
        whole_years=bool(raw.get("whole_years")), unit=raw.get("unit"),
        units={str(k): float(v) for k, v in (raw.get("units") or {}).items()}, words=tuple(raw.get("words") or ()),
        vocabulary=bool(raw.get("vocabulary")), many=bool(raw.get("many")),
    )  # fmt: skip


@lru_cache
def collections() -> dict[str, CollectionSpec]:
    """Collection name → its spec, in registry order."""
    return {
        name: CollectionSpec(name=name, entity=raw["entity"], label=raw.get("label") or name,
                             fields={f: _field(f, spec) for f, spec in (raw.get("fields") or {}).items()},
                             conditions_from=raw.get("conditions_from"), reject_single=raw.get("single") == "reject",
                             source=raw.get("source") or {}, relations=raw.get("relations") or {},
                             words=tuple(raw.get("words") or ()), title=raw.get("title"), one=raw.get("one"),
                             category=raw.get("category"))
        for name, raw in (schema_config().get("collections") or {}).items()
    }  # fmt: skip


def entities() -> tuple[str, ...]:
    return tuple(c.entity for c in collections().values())


def sourced() -> tuple[CollectionSpec, ...]:
    """Collections read straight from a Care App collection through the generic path (app/engine/executor.py
    `_execute_collection`); residents and staff have views of their own (resident_view.py, staff.py)."""
    return tuple(c for c in collections().values() if c.source)


def collections_named(question: str, previous_plan_json: str | None = None) -> tuple[str, ...]:
    """The sourced collections a question is about: one of their `words` is in it, or the previous plan was about it."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    prev = previous_plan_json or ""
    named = [c for c in sourced() if words & set(c.words) or f'"entity": "{c.entity}"' in prev
             or f'"entity":"{c.entity}"' in prev]
    tokens = re.findall(r"[a-z]+", question.lower())

    def subject(c: CollectionSpec) -> int:  # where the question first names its rows ("conversations ... a message")
        nouns = {w for text in (c.label, c.one or "") for w in text.lower().split()}
        return next((i for i, t in enumerate(tokens) if t in nouns), len(tokens))

    return tuple(c.name for c in sorted(named, key=subject))


def collection_examples() -> list[str]:
    """In-scope example questions for every sourced collection, generated from the registry (the topic gate's
    reference set, app/nlu/topic_gate.py): so a question about beds or rides is never mistaken for an off-topic one."""
    out: list[str] = []
    for c in sourced():
        out += [f"How many {c.label} are there?", f"List the {c.label}", *(f"How many {w} today?" for w in c.words[:3])]
        for f in c.fields.values():
            if f.filter and f.values:
                out += [f"How many {c.label} are {label.lower()}?" for label in list(f.values.values())[:3]]
            if f.group and f.group_label:
                out.append(f"{c.label} by {f.group_label.lower()}")
    return out


def collection_of(entity: str | None) -> CollectionSpec:
    """The collection a plan is about (`entity`; None = resident)."""
    entity = entity or "resident"
    return next(c for c in collections().values() if c.entity == entity)


def registry_fields(entity: str | None = None, *, kinds: tuple[str, ...] | None = None, **flags) -> tuple[str, ...]:
    """Plan field names, in registry order, of one entity's collection (or all, each name once) that have every given
    flag value (e.g. group=True, via="staff", own=False) and, with `kinds`, one of those kinds."""
    specs = [collection_of(entity)] if entity else list(collections().values())
    out: dict[str, None] = {}
    for c in specs:
        for f in c.fields.values():
            if (kinds is None or f.kind in kinds) and all(getattr(f, k) == v for k, v in flags.items()):
                out[f.name] = None
    return tuple(out)


def field_spec(name: str, entity: str | None = None) -> FieldSpec | None:
    """The field as the entity's collection defines it; without an entity, its first definition."""
    specs = [collection_of(entity)] if entity else list(collections().values())
    return next((c.fields[name] for c in specs if name in c.fields), None)


def anchor_form(word: str) -> str:
    """A word compared case-insensitively and without a plural ending ("rooms" = "room", "facilities" = "facility")."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


@lru_cache
def field_anchor_words(name: str, entity: str | None = None) -> frozenset[str]:
    """The words the schema itself uses to describe one field: its name, its labels and its value labels (in
    anchor_form). Derived from the registry, never a separate vocabulary: a model's display field is tied to the
    question only through these words (app/engine/grounding.py)."""
    spec = field_spec(name, entity)
    if spec is None:
        return frozenset()
    texts = [name.replace("_", " "), spec.label or "", spec.show_label or "", spec.group_label or ""]
    texts += list((spec.values or {}).values())
    return frozenset(anchor_form(w) for t in texts for w in re.findall(r"[a-z]+", str(t).lower()))
