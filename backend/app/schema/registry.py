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
    """The sourced collections a question is about: one of their `words` is in it (any inflection), or the previous
    plan was about it. (The service's routing uses collection_evidence with recorded values and follow-up rules.)"""
    prev = previous_plan_json or ""
    own = collection_evidence(question).names
    before = [c.name for c in sourced() if f'"entity": "{c.entity}"' in prev or f'"entity":"{c.entity}"' in prev]
    return tuple(dict.fromkeys([*own, *before]))


def word_stem(word: str) -> str:
    """A word without its inflection, for matching question words to registry words: "rides"/"riding" → "rid",
    "driven"/"driver"/"drive" → "driv", "meetings" → "meet", "scheduled"/"schedules" → "schedul"."""
    w = word.lower().replace("’", "'")
    w = re.sub(r"'s$", "", w)
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ings", ""), ("ing", ""), ("ers", ""), ("er", ""), ("ed", ""),
                         ("en", ""), ("es", ""), ("s", "")):  # fmt: skip
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)] + repl
            break
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def _stems(text: str) -> tuple[str, ...]:
    return tuple(word_stem(w) for w in re.findall(r"[a-z]+(?:['’][a-z]+)?", str(text).lower()))


def _field_phrases(c: "CollectionSpec", labels_only: bool = False) -> set[tuple[str, ...]]:
    """The phrases the registry uses for a collection's fields (stemmed): their labels; unless `labels_only`, also
    number-field words and units, aliases, missing-value words, group words and value labels."""
    out: set[tuple[str, ...]] = set()
    for f in c.fields.values():
        texts = [f.label, f.group_label, f.show_label]
        if not labels_only:
            texts += [*f.aliases, *f.missing_words, *f.group_words]
            texts += [*f.words, *f.units] if f.kind == "number" else []
            texts += [*(f.values or {}).values(), *((f.values or {}).keys() if f.value_words else ())]
        out |= {s for t in texts if t for s in (_stems(t.replace("_", " ")),) if s and all(len(w) > 1 for w in s)}
    return out


@lru_cache
def _resident_vocabulary() -> frozenset[str]:
    """Stems the residents' and staff registry uses (their words, field labels, aliases, values): such a word is never
    evidence that a question is about another collection ("status", "room", "phone", "pending")."""
    stems: set[str] = set()
    for c in collections().values():
        if not c.source:
            stems |= {s for w in c.words for s in _stems(w)} | {s for p in _field_phrases(c) for s in p}
    return frozenset(stems)


@lru_cache
def _resident_phrases() -> frozenset[tuple[str, ...]]:
    """The residents' and staff registry's own field phrases, whole ("care type", "discharged", "room"): one of them in
    a question that names no collection keeps it on the resident path."""
    return frozenset(p for c in collections().values() if not c.source for p in _field_phrases(c)
                     if len(" ".join(p)) >= 3)  # fmt: skip


@lru_cache
def _all_collection_phrases() -> frozenset[tuple[str, ...]]:
    """Every phrase any sourced collection's registry uses (labels, aliases, value labels …)."""
    return frozenset(p for c in sourced() for p in _field_phrases(c))


@lru_cache
def _collection_evidence() -> dict[str, tuple[frozenset[tuple[str, ...]], frozenset[tuple[str, ...]]]]:
    """Per sourced collection: (noun phrases = its own words; its field LABELS distinctive from the residents'
    registry). Aliases, value labels and number-field verbs ("done", "completed", "took") interpret a question already
    about the collection; they are too common to decide which collection a question is about."""
    common = _resident_vocabulary()
    out = {}
    for c in sourced():
        nouns = frozenset(_stems(w) for w in c.words)
        fields = frozenset(p for p in _field_phrases(c, labels_only=True) if not all(w in common for w in p))
        out[c.name] = (nouns, fields)
    return out


@dataclass(frozen=True)
class CollectionEvidence:
    """Which sourced collections a question is about, from its own words (collection_evidence)."""

    names: tuple[str, ...] = ()  # the collections named (by noun) or clearly indicated (unique field/value evidence)
    by_noun: bool = False  # a collection word itself is in the question ("rides", "care conferences")
    ambiguous: tuple[str, ...] = ()  # several collections indicated equally strongly and none named: never guessed
    resident_fields: bool = False  # a phrase of the residents' / staff registry is in the question
    resident_only: bool = False  # … and one that no collection's registry uses ("care type", not "pending")
    matched: dict[str, tuple[str, ...]] = field(default_factory=dict)  # collection → the evidence phrases found
    weak: bool = False  # indicated by one single-word label only ("destination"): never overrides a named person


def collection_evidence(question: str, values: dict[str, dict[str, list[str]]] | None = None) -> CollectionEvidence:
    """The sourced collections a question is about, from the registry only: a collection word (any inflection: "picked
    up" = pickup, "driven" = driver), or — when no collection is named — its field labels ("appointment", "host") and
    the values recorded in its `vocabulary` fields (`values`: collection name → field → recorded values, e.g. a ride
    destination "Dentist", a meeting type "Quarterly Review"). Phrases the residents' and staff registry also uses do
    not count. A recorded value or a label of several words is strong evidence; when strong evidence points equally
    at several collections the question is ambiguous (the user is asked); a single label word shared by several
    collections decides nothing."""
    tokens = list(_stems(question))
    joined = {(tokens[i] + tokens[i + 1],) for i in range(len(tokens) - 1)}  # "picked up" → ("pickup",)

    def found(phrase: tuple[str, ...]) -> bool:
        n = len(phrase)
        return any(tuple(tokens[i : i + n]) == phrase for i in range(len(tokens) - n + 1)) or (n == 1 and phrase in joined)

    resident_hits = [p for p in _resident_phrases() if found(p)]
    resident_fields = bool(resident_hits)
    resident_only = any(p not in _all_collection_phrases() for p in resident_hits)
    common = _resident_vocabulary()
    nouned, matched, strong = [], {}, {}
    for name, (nouns, fields) in _collection_evidence().items():
        recorded = {s for vals in ((values or {}).get(name) or {}).values() for v in vals if isinstance(v, str)
                    for s in (_stems(v),) if s and not all(w in common for w in s)}  # fmt: skip
        # a collection word, in any inflection, or shortened to a prefix of 4+ letters the residents' registry does not
        # use ("confs" = conferences)
        short = any(len(t) >= 4 and t not in common and any(len(p) == 1 and len(p[0]) > len(t) and p[0].startswith(t)
                                                            for p in nouns) for t in tokens)  # fmt: skip
        if any(found(p) for p in nouns) or short:
            nouned.append(name)
        hits = sorted(p for p in fields | recorded if found(p))
        if hits:
            matched[name] = tuple(" ".join(p) for p in hits)
            strong[name] = {" ".join(p) for p in hits if p in recorded or len(p) > 1}
    order = {c.name: i for i, c in enumerate(sourced())}
    if nouned:
        return CollectionEvidence(tuple(sorted(nouned, key=lambda n: _subject_position(n, question))), True, (),
                                  resident_fields, resident_only, matched)  # fmt: skip
    if resident_fields:  # a residents' / staff phrase: the question keeps the resident path unless a collection is named
        return CollectionEvidence((), False, (), True, resident_only, matched)

    def unique(pool: dict[str, set[str] | tuple[str, ...]]) -> list[str]:
        owners: dict[str, set[str]] = {}
        for name, hits in pool.items():
            for h in hits:
                owners.setdefault(h, set()).add(name)
        return sorted((n for n, hits in pool.items() if any(owners[h] == {n} for h in hits)), key=lambda n: order[n])

    strong = {n: h for n, h in strong.items() if h}
    by_strong = unique(strong)
    if len(by_strong) == 1:
        return CollectionEvidence((by_strong[0],), False, (), False, False, matched)
    if len(by_strong) > 1 or len(strong) > 1:  # e.g. a recorded value both collections hold: ask, never guess
        tied = tuple(sorted(by_strong or strong, key=lambda n: order[n]))
        return CollectionEvidence((), False, tied, False, False, matched)
    by_weak = unique(matched)
    if len(by_weak) == 1:
        return CollectionEvidence((by_weak[0],), False, (), False, False, matched, weak=True)
    return CollectionEvidence((), False, (), False, False, matched)


def _subject_position(name: str, question: str) -> int:
    """Where the question first names a collection's rows ("conversations ... a message"): the earlier, the more it is
    the question's subject."""
    c = collections()[name]
    tokens = re.findall(r"[a-z]+", question.lower())
    nouns = {w for text in (c.label, c.one or "") for w in text.lower().split()}
    return next((i for i, t in enumerate(tokens) if t in nouns), len(tokens))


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
