"""QueryPlan — the restricted executable contract produced by the RequestIR compiler.

The semantic interpreter and deterministic fast path produce a candidate RequestIR. A conservative compiler lowers
only supported, lossless operations to QueryPlan; the plan is resolved against real database values and validated
before anything touches the data store. Every number in an answer comes from the database.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from app.schema.registry import FILTER_KINDS, collection_of, collections, entities, field_spec, registry_fields


def _literal(values):
    return Literal[tuple(values)]  # type: ignore[valid-type]


# Everything below is DERIVED from the collection registry (app/schema/resident_schema.yaml `collections`): which entities
# a plan can be about, which fields it may filter, group, sort and show, and the allowed values of fixed-value fields.
# A plan is about residents (entity None, the default) or another registry collection (`entity`). The staff_* fields
# describe a STAFF MEMBER: in a resident plan the resident's assigned staff (ANY of them), in a staff plan the staff
# member itself; in a staff plan every other condition applies to the staff member's assigned residents
# (`conditions_from`).
Entity = _literal(entities())
Status = _literal(field_spec("status").values)
CareType = _literal(field_spec("care_type").values)
Gender = _literal(field_spec("gender").values)
StaffStatus = _literal(field_spec("staff_status", "staff").values)
StaffType = _literal(field_spec("staff_type", "staff").values)
FamilyType = _literal(field_spec("family_type").values)
FamilyFlag = _literal(field_spec("family_flags").values)
ResidentGroupField = _literal(registry_fields("resident", group=True))
StaffGroupField = _literal(registry_fields("staff", group=True))
GroupField = _literal(registry_fields(group=True))
SortField = _literal(registry_fields(sort=True))
Attribute = _literal(registry_fields(show=True))
Action = Literal["count", "list", "breakdown", "aggregate", "lookup", "clarify", "unsupported", "help"]

# "wing" was the earlier name of `facility` (the data has no wing: the field is the resident's facility). It is still
# accepted wherever a plan is READ — cached plans, older clients, model output — and normalised to the one canonical
# name, so there is never a second way to express the condition.
LEGACY_FIELD_NAMES = {"wing": "facility"}


def canonical_field(name):
    return LEGACY_FIELD_NAMES.get(name, name) if isinstance(name, str) else name


RESIDENT_GROUP_FIELDS: tuple[str, ...] = registry_fields("resident", group=True)
STAFF_GROUP_FIELDS: tuple[str, ...] = registry_fields("staff", group=True)
# staff-member conditions; in a resident plan only staff_role / staff_designation / staff_count (ANY active assigned
# staff) and staff_name (ANY assigned staff member)
STAFF_ENTITY_SET_FIELDS = registry_fields("staff", kinds=("value", "text"))
STAFF_ONLY_FIELDS = registry_fields("staff", kinds=FILTER_KINDS, own=True)  # staff plans
# resident plans: the assigned staff ("residents without a case manager", "is Jone on X's care team?")
STAFF_RELATION_FIELDS = registry_fields("resident", kinds=FILTER_KINDS, via="staff")
STAFF_SORT_FIELDS = registry_fields("staff", sort=True)
STAFF_ATTRIBUTES = registry_fields("staff", show=True)
STAFF_SINGLE_RECORD = registry_fields("staff", show=True, single=True)
STAFF_RELATION_ATTRIBUTES = registry_fields("resident", show=True, via="staff")
# plan field → field of the staff view (app/domain/staff.py)
STAFF_FIELD_MAP = {n: f.view for n, f in collection_of("staff").fields.items() if f.view}
STATUSES: tuple[str, ...] = Status.__args__  # type: ignore[attr-defined]
CARE_TYPES: tuple[str, ...] = CareType.__args__  # type: ignore[attr-defined]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Text matching ("room starts with A", "facility contains Garden") is allowed on these free-text plan fields ONLY.
# Fixed-vocabulary fields (status, care type, gender) are matched by exact value. Semantics: app/domain/text_match.py.
TEXT_MATCH_FIELDS: tuple[str, ...] = registry_fields("resident", kinds=("text",), via=None)
STAFF_TEXT_MATCH_FIELDS: tuple[str, ...] = registry_fields("staff", kinds=("text",))  # same semantics
ALL_TEXT_MATCH_FIELDS: tuple[str, ...] = registry_fields(kinds=("text",))  # every free-text field of the registry
TEXT_MATCH_MAX_CHARS = 60


def _text_needles(values: list[str] | None, name: str) -> list[str] | None:
    if values is None:
        return None
    cleaned: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} needs non-empty text")
        if len(value) > TEXT_MATCH_MAX_CHARS or any(not ch.isprintable() for ch in value):
            raise ValueError(f"{name} text must be at most {TEXT_MATCH_MAX_CHARS} printable characters")
        cleaned.append(value.strip())
    return list(dict.fromkeys(cleaned))


class SetFilter[T](_Strict):
    """A condition on one field. `include` values are OR-ed; `missing: true` adds "or no value recorded" to them;
    `exclude` and `missing: false` are AND-ed on top ("recorded and not X").

    `starts_with` / `contains` (TEXT_MATCH_FIELDS only, enforced by Filters): case-insensitive literal text match. Within
    one list the needles are OR-ed ("starts with A or B"); each list is AND-ed with everything else. A value that is not
    recorded never matches a needle (app/domain/text_match.py)."""

    include: list[T] | None = Field(default=None, max_length=20)
    exclude: list[T] | None = Field(default=None, max_length=20)
    # every one of these values (a field holding SEVERAL values per record: a conference's residents). Registry
    # collections only (their rows are matched by repository.row_matches); refused on residents / staff plans.
    all_of: list[T] | None = Field(default=None, min_length=2, max_length=10)
    missing: bool | None = None  # True: no value recorded · False: a value is recorded
    starts_with: list[str] | None = Field(default=None, min_length=1, max_length=10)
    contains: list[str] | None = Field(default=None, min_length=1, max_length=10)

    @model_validator(mode="after")
    def _consistent(self):
        self.starts_with = _text_needles(self.starts_with, "starts_with")
        self.contains = _text_needles(self.contains, "contains")
        has_text = bool(self.starts_with or self.contains)
        if not self.include and not self.exclude and not self.all_of and self.missing is None and not has_text:
            raise ValueError("filter needs include, exclude, all_of, missing, starts_with or contains")
        if self.missing is True and self.exclude:
            raise ValueError("missing=true cannot be combined with exclude (a missing value never equals an excluded one)")
        if self.missing is False and self.include:
            raise ValueError("missing=false is implied by include; remove one of them")
        if self.missing is not None and has_text:
            # a value that is not recorded never matches a text: "or not recorded" would be dead, "recorded" implied
            raise ValueError("missing cannot be combined with starts_with/contains")
        if self.include and self.exclude and set(self.include) & set(self.exclude):
            raise ValueError("a value cannot be both included and excluded")
        return self

    @property
    def has_text_match(self) -> bool:
        return bool(self.starts_with or self.contains)


class CountRange(_Strict):
    """A number of related records per resident (always known: 0 when none is recorded). min/max are inclusive."""

    min: int | None = Field(default=None, ge=0, le=1000)
    max: int | None = Field(default=None, ge=0, le=1000)

    @model_validator(mode="after")
    def _order(self):
        if self.min is None and self.max is None:
            raise ValueError("count range needs min or max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("count min is greater than max")
        return self

    @property
    def has_range(self) -> bool:
        return True

    @property
    def missing(self) -> None:  # a count is never "not recorded" (shared range code reads .missing)
        return None


class AgeRange(_Strict):
    """min/max bound the age; `missing: true` adds "or no age recorded"; `missing: false` alone means "age recorded"."""

    min: int | None = Field(default=None, ge=0, le=130)
    max: int | None = Field(default=None, ge=0, le=130)
    missing: bool | None = None

    @model_validator(mode="after")
    def _order(self):
        has_range = self.min is not None or self.max is not None
        if not has_range and self.missing is None:
            raise ValueError("age range needs min, max or missing")
        if has_range and self.missing is False:
            raise ValueError("missing=false is implied by an age range; remove one of them")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("age min is greater than max")
        return self

    @property
    def has_range(self) -> bool:
        return self.min is not None or self.max is not None


class NumberRange(_Strict):
    """A measured number other than age (a ride's price, distance ...): min/max inclusive, above/below strict ("more than
    40" = above 40); `missing: true` adds "or not recorded"; `missing: false` alone means "recorded"."""

    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)
    above: float | None = Field(default=None, ge=0)
    below: float | None = Field(default=None, ge=0)
    missing: bool | None = None

    @model_validator(mode="after")
    def _order(self):
        if not self.has_range and self.missing is None:
            raise ValueError("number range needs min, max, above, below or missing")
        if self.has_range and self.missing is False:
            raise ValueError("missing=false is implied by a number range; remove one of them")
        low = max((v for v in (self.min, self.above) if v is not None), default=None)
        high = min((v for v in (self.max, self.below) if v is not None), default=None)
        if low is not None and high is not None and low > high:
            raise ValueError("number range minimum is greater than its maximum")
        return self

    @property
    def has_range(self) -> bool:
        return any(v is not None for v in (self.min, self.max, self.above, self.below))


class DateRange(_Strict):
    """start/end bound the date; `missing: true` adds "or no date recorded"; `missing: false` alone means "date recorded"."""

    start: date | None = None
    end: date | None = None
    missing: bool | None = None

    @model_validator(mode="after")
    def _order(self):
        has_range = self.start is not None or self.end is not None
        if not has_range and self.missing is None:
            raise ValueError("date range needs start, end or missing")
        if has_range and self.missing is False:
            raise ValueError("missing=false is implied by a date range; remove one of them")
        if self.start and self.end and self.start > self.end:
            raise ValueError("date range start is after end")
        return self

    @property
    def has_range(self) -> bool:
        return self.start is not None or self.end is not None


def _filter_type(f):
    """The condition model of one registry field kind."""
    if f.kind == "value" and f.values:
        return SetFilter[_literal(f.values)]
    if f.kind == "number":
        return AgeRange if f.whole_years else NumberRange
    return {"value": SetFilter[str], "text": SetFilter[str], "date": DateRange, "count": CountRange}[f.kind]


class _FilterRules(_Strict):
    @model_validator(mode="before")
    @classmethod
    def _legacy_names(cls, data):
        if isinstance(data, dict) and any(k in data for k in LEGACY_FIELD_NAMES):
            data = dict(data)
            for old, new in LEGACY_FIELD_NAMES.items():
                if old in data:
                    if new in data:
                        raise ValueError(f"both '{old}' and '{new}' given; use '{new}'")
                    data[new] = data.pop(old)
        return data

    @model_validator(mode="after")
    def _text_match_fields(self):
        for name in registry_fields(kinds=("value",)):  # fixed-vocabulary fields are matched by exact value only
            sf = getattr(self, name, None)
            if sf is not None and sf.has_text_match:
                raise ValueError(f"starts_with/contains apply only to {', '.join(TEXT_MATCH_FIELDS)}, not {name}")
        return self

    @property
    def has_text_match(self) -> bool:
        return any(getattr(self, n) is not None and getattr(self, n).has_text_match for n in ALL_TEXT_MATCH_FIELDS)

    def is_empty(self) -> bool:
        return all(getattr(self, f) is None for f in type(self).model_fields)


# Every filterable registry field, once, in registry order (a field shared through a relation is defined once).
Filters = create_model(
    "Filters", __base__=_FilterRules,
    **{n: (_filter_type(field_spec(n)) | None, None) for n in registry_fields(kinds=FILTER_KINDS, filter=True)},
)  # fmt: skip


class Aggregate(_Strict):
    op: Literal["avg", "min", "max", "sum"]  # sum: measured numbers ("total cost")
    field: _literal(registry_fields(kinds=("number",))) = registry_fields(kinds=("number",))[0]  # type: ignore[valid-type]


class Sort(_Strict):
    field: SortField
    direction: Literal["asc", "desc"]


class Lookup(_Strict):
    residents: list[str] = Field(default_factory=list, max_length=5)
    staff: list[str] | None = Field(default=None, max_length=5)  # staff names (resolved by the backend)
    attributes: list[Attribute] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_kind(self):
        if bool(self.residents) == bool(self.staff):
            raise ValueError("lookup needs residents or staff (one of them, at least one)")
        return self


class Option(_Strict):
    label: str = Field(max_length=120)
    query: str = Field(max_length=300)


class QueryPlan(_Strict):
    @model_validator(mode="before")
    @classmethod
    def _legacy_names(cls, data):
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key in ("fields", "group_by"):
            if isinstance(data.get(key), list):
                data[key] = [canonical_field(v) for v in data[key]]
        if isinstance(data.get("lookup"), dict) and isinstance(data["lookup"].get("attributes"), list):
            data["lookup"] = {**data["lookup"], "attributes": [canonical_field(v) for v in data["lookup"]["attributes"]]}
        return data

    action: Action
    # None = residents (the default; left out of serialised plans so resident plans are exactly what they were)
    entity: Entity | None = None
    filters: Filters = Field(default_factory=Filters)
    group_by: list[GroupField] | None = Field(default=None, min_length=1, max_length=2)
    aggregate: Aggregate | None = None
    sort: Sort | None = None
    limit: int | None = Field(default=None, ge=1, le=200)
    lookup: Lookup | None = None
    # Projection (SELECT), independent of the conditions (WHERE): the attributes to show for each resident. The
    # resident's name/identity is always included. Breakdowns can project residents within each group. `lookup.attributes`
    # is the older form for one resident; both are read through `output_fields`. No projection → default result shape.
    fields: list[Attribute] | None = Field(default=None, min_length=1, max_length=len(Attribute.__args__))  # type: ignore[attr-defined]
    message: str | None = Field(default=None, max_length=500)
    options: list[Option] | None = Field(default=None, max_length=6)

    @field_validator("entity")
    @classmethod
    def _default_entity(cls, v):
        return None if v == "resident" else v

    @field_validator("group_by")
    @classmethod
    def _unique_groups(cls, v):
        if v and len(set(v)) != len(v):
            raise ValueError("group_by fields must be unique")
        return v

    @model_validator(mode="after")
    def _action_requirements(self):
        if self.action == "breakdown" and not self.group_by:
            raise ValueError("breakdown requires group_by")
        if self.group_by and self.action not in ("breakdown", "aggregate"):
            raise ValueError("group_by applies to breakdown and aggregate only")
        if self.action == "aggregate" and not self.aggregate:
            raise ValueError("aggregate requires aggregate")
        if self.aggregate and self.action != "aggregate":
            raise ValueError("aggregate applies to aggregate only")
        if self.action == "lookup" and not self.lookup:
            raise ValueError("lookup requires residents")
        if self.lookup and self.action != "lookup":
            raise ValueError("lookup applies to lookup only")
        if (self.sort or self.limit is not None) and self.action != "list":
            raise ValueError("sort and limit apply to list only")
        if self.fields is not None:
            if self.action not in ("list", "breakdown", "lookup"):
                raise ValueError("fields (what to show) apply to list, breakdown and lookup only")
            if len(set(self.fields)) != len(self.fields):
                raise ValueError("fields must be unique")
        return self._entity_requirements()

    def _entity_requirements(self):
        """Every field the plan uses belongs to its entity's collection (the registry); conditions may also come from
        the collection's `conditions_from` (then about the related records)."""
        c = collection_of(self.entity)
        entity = c.entity
        f, shown, groups = self.filters, self.output_fields, self.group_by or []
        sort = self.sort.field if self.sort else None
        own = set(registry_fields(entity, kinds=FILTER_KINDS))
        if c.conditions_from:  # e.g. staff: resident conditions, except the resident's own staff
            related = next(x for x in collections().values() if x.name == c.conditions_from)
            own |= {n for n, s in related.fields.items() if s.kind in FILTER_KINDS and s.via != entity}
        used = [n for n in type(f).model_fields if getattr(f, n) is not None]
        if not c.source and any(getattr(getattr(f, n), "all_of", None) for n in used):
            raise ValueError("all_of applies to registry collections only")
        wrong = [n for n in used if n not in own]
        wrong += [a for a in shown if a not in registry_fields(entity, show=True)]
        wrong += [g for g in groups if g not in registry_fields(entity, group=True)]
        wrong += [sort] if sort and sort not in registry_fields(entity, sort=True) else []
        if wrong:
            owner = next((x.entity for x in collections().values() if x.entity != entity and set(wrong) & set(x.fields)), None)
            if entity == "resident" and owner:
                raise ValueError(f"{owner} fields need entity {owner}: {', '.join(dict.fromkeys(wrong))}")
            raise ValueError(f"not available for {entity}: {', '.join(dict.fromkeys(wrong))}")
        if self.action == "aggregate" and not registry_fields(entity, kinds=("number",)):
            raise ValueError(f"aggregate is not available for {entity}")
        if self.lookup and self.lookup.residents and entity == "staff":
            raise ValueError("a staff lookup names staff (lookup.staff), not residents")
        if self.lookup and self.lookup.staff and entity != "staff":
            raise ValueError("lookup.staff needs entity staff")
        single = set(registry_fields(entity, show=True, single=True))
        if c.reject_single and self.action != "lookup" and set(shown) & single:
            raise ValueError(f"{', '.join(sorted(single))} are shown for one looked-up record only")
        return self

    @property
    def output_fields(self) -> list[str]:
        """The requested projection, normalised: explicit `fields` plus legacy `lookup.attributes`, in order."""
        legacy = list(self.lookup.attributes) if self.lookup else []
        return list(dict.fromkeys([*(self.fields or []), *legacy]))

    @property
    def is_data_query(self) -> bool:
        return self.action in ("count", "list", "breakdown", "aggregate", "lookup")
