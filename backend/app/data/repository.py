"""Storage abstraction. The engine only talks to this interface: the Care App's MongoDB (through the resident view in
resident_schema.yaml) in every environment, and an in-memory list in tests."""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import product
from typing import TYPE_CHECKING, Any, Protocol

from app.domain import text_match
from app.domain.relations import FAMILY_VIEW_FIELDS
from app.domain.staff import STAFF_RESIDENT_FIELDS
from app.schema.plan import Filters, GroupField, Sort
from app.schema.registry import (
    collection_of,
    identity_fields,
    is_missing,
    list_fields,
    registry_fields,
    single_record_only,
)

if TYPE_CHECKING:
    from app.schema.registry import CollectionSpec

# Plan field name → field name in the resident view (app/schema/resident_schema.yaml `fields`), from the registry
FIELD_MAP: dict[str, str] = {
    n: f.view for n, f in collection_of("resident").fields.items() if f.view and (f.kind != "show" or f.via == "family")
}
# the plan's set-valued fields, in the order both filter engines (matches / to_mongo_filter) apply them
SET_FILTER_FIELDS = registry_fields("resident", kinds=("value", "text"), filter=True)

Resident = dict[str, Any]


class DataUnavailable(RuntimeError):
    """The data source has no tool for this data, or refused the call: the user is told it is not supported."""


class SessionExpired(DataUnavailable):
    """The data source rejected the user's access token (expired or invalid, HTTP 401): sign in again."""


class SourceUnreachable(DataUnavailable):
    """The data source could not be reached or failed (down, wrong URL, timeout, server error)."""


class CallerRefused(DataUnavailable):
    """The data source refused this user for this facility (HTTP 403, or its identity check said no). `reason` is the
    data source's own message, safe to show."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NotSupported(DataUnavailable):
    """The caller MAY ask this, but the tools their role uses cannot provide it (a missing tool, field or value): a
    data limitation, never an authorization denial. `fields`: the plan fields that are not provided."""

    def __init__(self, message: str, fields: tuple[str, ...] = ()):
        super().__init__(message)
        self.fields = fields


@dataclass
class Vocabulary:
    """Real values from the database, used to mask names and resolve what the model wrote."""

    residents: list[dict[str, str]] = field(default_factory=list)  # residentId, firstName, lastName
    wings: list[str] = field(default_factory=list)
    caregivers: list[str] = field(default_factory=list)
    rooms: list[str] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)  # values present in the database (empty = unknown)
    care_types: list[str] = field(default_factory=list)
    family_relations: list[str] = field(default_factory=list)  # normalised relation values (familymembers)
    # family members of live residents for the entity index: {id, name, rel, relation, residentId, facilityId}
    family_members: list[dict] = field(default_factory=list)
    # every staff member who is a person (app/domain/staff.py), any status: {name, designation, role, status}
    staff: list[dict] = field(default_factory=list)


@dataclass
class GroupRow:
    key: tuple[str, ...]
    count: int


@dataclass
class GroupAggregateRow:
    """One group of a grouped aggregate ("average age by status").

    count     residents in the group (every resident, whether or not the aggregated field is recorded)
    value     the aggregate over the residents whose field IS recorded as a number; None when none of them is
    n_values  how many residents the value is computed from (count - n_values = field not recorded)
    """

    key: tuple[str, ...]
    count: int
    value: float | None
    n_values: int


# Missing-value rule for every grouping (breakdowns and grouped aggregates), identical in MongoDB and in memory:
# a resident whose grouped field is not recorded (absent, null, "", an empty list, or a placeholder declared in
# resident_schema.yaml `missing_values`, e.g. status "unknown") is counted in ONE group with this key — never dropped,
# never split into "unknown"/"Unknown"/"" variants, never turned back into a filter value.
MISSING_GROUP = "Not recorded"


def group_key(value: Any, view_field: str) -> str:
    """A text or number is its own group; anything else (a list or object where one value belongs, a bool) is "not
    recorded" — the same as the MongoDB key expression in resident_view._grouping ($convert onError)."""
    if is_missing(value, view_field) or not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return MISSING_GROUP
    return str(value)


def group_keys(record: Resident, fields: list[GroupField]) -> list[tuple[str, ...]]:
    """Return every group key for a resident, including one key per value of list-valued fields."""
    per_field = []
    for field_name in fields:
        view_field = FIELD_MAP[field_name]
        value = record.get(view_field)
        if view_field in list_fields() and isinstance(value, list) and value:
            per_field.append([group_key(item, view_field) for item in value])
        else:
            per_field.append([group_key(value, view_field)])
    return list(product(*per_field))


def numeric(value: Any) -> float | int | None:
    """A value an aggregate may use: a real number (not a bool, not a numeric-looking string). Anything else is
    treated as "not recorded", as MongoDB's $avg/$min/$max ignore non-numeric values."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


class ResidentRepository(Protocol):
    name: str

    async def init(self) -> None: ...
    async def close(self) -> None: ...
    async def total(self) -> int: ...
    async def count(self, filters: Filters) -> int: ...
    async def find(
        self, filters: Filters, sort: Sort | None = None, limit: int | None = None, fields: list[str] | None = None
    ) -> list[Resident]: ...
    async def find_by_ids(self, resident_ids: list[str], contacts: bool = True) -> list[Resident]: ...
    async def group_count(self, filters: Filters, fields: list[GroupField]) -> list[GroupRow]: ...
    async def aggregate(self, filters: Filters, op: str, field_name: str) -> float | None: ...
    async def group_aggregate(
        self, filters: Filters, fields: list[GroupField], op: str, field_name: str
    ) -> list[GroupAggregateRow]: ...
    async def vocabulary(self) -> Vocabulary: ...


def matches(record: Resident, filters: Filters) -> bool:
    """In-process filter semantics. `resident_view.to_mongo_filter` must mirror this exactly.

    A list value (several assigned staff) matches an include when ANY element is included, like MongoDB's $in.
    Within one field, `include` OR `missing: true`; `exclude` and `missing: false` are AND-ed. What counts as missing
    comes from resident_schema.yaml (schema_config.is_missing), the same source the MongoDB filter uses.
    """
    for plan_field in SET_FILTER_FIELDS:
        f = getattr(filters, plan_field)
        if f is None:
            continue
        view_field = FIELD_MAP[plan_field]
        value = record.get(view_field)
        values = value if isinstance(value, list) else [value]
        missing = is_missing(value, view_field)
        if f.include or f.missing is True:
            hit = bool(f.include) and any(v in f.include for v in values)
            if not (hit or (f.missing is True and missing)):
                return False
        if f.exclude and any(v in f.exclude for v in values):
            return False
        if f.missing is False and missing:
            return False
        if f.has_text_match and not text_match.value_matches(value, view_field, f.starts_with, f.contains):
            return False

    checks: list[tuple[str, Any, Any, Any]] = []
    if filters.age:
        checks.append(("age", filters.age, filters.age.min, filters.age.max))
    if filters.family_count:
        checks.append(("familyCount", filters.family_count, filters.family_count.min, filters.family_count.max))
    if filters.staff_count:
        checks.append(("staffCount", filters.staff_count, filters.staff_count.min, filters.staff_count.max))
    for plan_field in ("admission_date", "created_date", "discharge_date"):
        r = getattr(filters, plan_field)
        if r is not None:
            checks.append(
                (FIELD_MAP[plan_field], r, r.start.isoformat() if r.start else None, r.end.isoformat() if r.end else None)
            )
    for view_field, r, lo, hi in checks:
        value = record.get(view_field)
        missing = is_missing(value, view_field)
        if r.has_range:
            # a value of another type than the bound (text where a number belongs) never satisfies a range, like
            # MongoDB's type-bracketed comparisons — and never raises
            in_range = not missing and _comparable(value, lo, hi) and (lo is None or value >= lo) and (hi is None or value <= hi)
            if not (in_range or (r.missing is True and missing)):
                return False
        elif r.missing is not missing:  # missing-only condition: true → must be missing, false → must be recorded
            return False
    return True


def project(record: Resident, fields: list[str] | None) -> Resident:
    """Keep the identity fields plus the requested view fields (lists and nested objects whole). None → unchanged.
    Mirrors the `$project` stage ViewRepository.find adds for a projection."""
    if fields is None:
        return record
    keep = [*identity_fields(), *fields]
    return {k: record[k] for k in keep if k in record}


def _comparable(value: Any, *bounds: Any) -> bool:
    numbers = (int, float)
    for b in bounds:
        if b is None:
            continue
        if isinstance(b, numbers) and not (isinstance(value, numbers) and not isinstance(value, bool)):
            return False
        if isinstance(b, str) and not isinstance(value, str):
            return False
    return True


def sort_key(field_name: str):
    record_field = FIELD_MAP[field_name]
    return lambda r: (r.get(record_field) is None, r.get(record_field) or "", r.get("residentId", ""))


def typed_order(value: Any) -> tuple:
    """Sort key for one value: numbers, then text, then anything else (MongoDB's type order). Never raises a
    TypeError when a malformed text value sits among numbers."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    if isinstance(value, str):
        return (1, 0.0, value)
    return (2, 0.0, str(value))


def list_view(record: Resident) -> Resident:
    """Bulk results never include emergency contact details; those are only returned for one resident."""
    out = dict(record)
    out["emergencyContact"] = {"name": "", "relationship": "", "phone": ""}
    for key in single_record_only() - {"emergencyContact"}:  # every one-resident-only field (date of birth, ...)
        out.pop(key, None)
    for key in FAMILY_VIEW_FIELDS:  # family details only when asked for (projection) or for one resident
        if key != "familyCount":  # the number of family members is not personal data (shown when it was joined)
            out.pop(key, None)
    for key in STAFF_RESIDENT_FIELDS:  # staff details only when asked for; the number of assigned staff is not
        if key != "staffCount":
            out.pop(key, None)
    return out


# ---------------------------------------------------------------------- registry collections read straight from the
# Care App (beds, transport requests ...: resident_schema.yaml `collections` with a `source`). A row is a dict of plan
# field → value: text and fixed values as text, dates as "YYYY-MM-DD" (the facility's day), shown instants as
# "YYYY-MM-DD HH:MM", None when not recorded. Everything is driven by the registry; nothing is written per collection.
def _path(doc: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(doc, list):
            doc = doc[0] if doc else None
        doc = doc.get(part) if isinstance(doc, dict) else None
    return doc


def _instant(value: Any, tz) -> datetime | None:
    raw = value.get("$date") if isinstance(value, dict) else value  # run_query returns relaxed Extended JSON
    if isinstance(raw, datetime):
        moment = raw if raw.tzinfo else raw.replace(tzinfo=UTC)
    elif isinstance(raw, str) and len(raw) >= 10:
        try:
            moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if moment.tzinfo is None:  # a staff tool already gives the facility's local time
            return moment.replace(tzinfo=tz)
    else:
        return None
    return moment.astimezone(tz)


def collection_row(spec: "CollectionSpec", doc: dict, tz, keys: dict[str, str] | None = None) -> dict[str, Any]:
    """One record → a row of plan fields. `doc` is a Care App document (relations joined in under their names), or,
    with `keys` (plan field → key; staff_tools.yaml), one row of a staff API tool."""
    row: dict[str, Any] = {}
    for name, f in spec.fields.items():
        if f.many:  # several values: each related record (or list item) gives one
            row[name] = _many(doc, f, keys.get(name) if keys is not None else None, keys is not None) or None
            continue
        if f.size and keys is None:  # how many items the list holds
            items = _path(doc, f.paths[0]) if f.paths else None
            row[name] = len(items) if isinstance(items, list) else None
            continue
        if keys is not None:
            raw = doc.get(keys[name]) if name in keys else None
        else:
            parts = [_path(doc, p) for p in f.paths]
            parts = [p for p in parts if p not in (None, "")]
            raw = " ".join(str(p) for p in parts) if len(f.paths) > 1 else (parts[0] if parts else None)
            if raw in (None, "") and f.fallback:
                raw = _path(doc, f.fallback)
        if f.map is not None and raw is not None:
            raw = f.map.get(raw, raw)
        if f.local_time:
            moment = _instant(raw, tz)
            raw = None if moment is None else moment.strftime("%Y-%m-%d" if f.kind == "date" else "%Y-%m-%d %H:%M")
        elif f.kind == "date" and isinstance(raw, str):
            raw = raw[:10]
        row[name] = None if raw in (None, "", []) else raw if isinstance(raw, bool | int | float) and f.kind in (
            "number", "count") else str(raw).strip() or None
    as_of = spec.source.get("as_of")
    if as_of and keys is None:
        moment = _instant(_path(doc, as_of), tz)
        row["_as_of"] = moment.strftime("%b %-d, %Y %H:%M") if moment else None
    return row


def _many(doc: dict, f, key: str | None, from_tool: bool) -> list[str]:
    """The values of a `many` field: a staff tool's list, or one value per related record / list item (the parts of
    `from` joined with spaces: a resident's first and last name)."""
    if from_tool:
        raw = doc.get(key) if key else None
        return [str(v).strip() for v in raw or [] if str(v).strip()] if isinstance(raw, list) else []
    root = f.paths[0].split(".")[0]
    items = doc.get(root)
    items = items if isinstance(items, list) else [items] if items is not None else []
    out = []
    for item in items:
        if not isinstance(item, dict):  # a plain list of values
            out.append(str(item).strip())
            continue
        parts = [_path(item, p.split(".", 1)[1]) if "." in p else None for p in f.paths]
        out.append(" ".join(str(p).strip() for p in parts if p not in (None, "")))
    return [v for v in out if v]


def _set_ok(value: Any, cond, kind: str) -> bool:
    """One condition on one row value; a list value (a `many` field) holds when ANY of its values does."""
    values = [v for v in (value if isinstance(value, list) else [value]) if v is not None]
    missing = not values

    def norm(v):
        return str(v).casefold() if kind == "text" else str(v)

    if cond.missing is True and missing:
        return True
    if cond.missing is False and missing:
        return False
    if cond.include:
        wanted = {norm(v) for v in cond.include}
        if missing or not any(norm(v) in wanted for v in values):
            return False
    elif cond.missing is True:
        return False
    if getattr(cond, "all_of", None):  # every one of these values is among the record's
        have = {norm(v) for v in values}
        if not all(norm(v) in have for v in cond.all_of):
            return False
    if cond.exclude and not missing:
        unwanted = {norm(v) for v in cond.exclude}
        if any(norm(v) in unwanted for v in values):
            return False
    for op, needles in (("starts_with", cond.starts_with), ("contains", cond.contains)):
        if needles and (missing or not any(re.search(text_match.regex_source(op, n), str(v), re.IGNORECASE)
                                           for n in needles for v in values)):  # fmt: skip
            return False
    return True


def _range_ok(value: Any, cond, kind: str) -> bool:
    if value is None:
        return cond.missing is True
    if cond.missing is True and not cond.has_range:
        return False
    if kind == "date":
        day = str(value)[:10]
        return (cond.start is None or day >= cond.start.isoformat()) and (cond.end is None or day <= cond.end.isoformat())
    above, below = getattr(cond, "above", None), getattr(cond, "below", None)
    return ((cond.min is None or value >= cond.min) and (cond.max is None or value <= cond.max)
            and (above is None or value > above) and (below is None or value < below))  # fmt: skip


def row_matches(row: dict, filters: Filters, spec: "CollectionSpec") -> bool:
    """Does one row satisfy every condition of the plan (registry kinds decide how each is compared)?"""
    for name, f in spec.fields.items():
        cond = getattr(filters, name, None)
        if cond is None:
            continue
        ok = _set_ok(row.get(name), cond, f.kind) if f.kind in ("value", "text") else _range_ok(row.get(name), cond, f.kind)
        if not ok:
            return False
    return True


def row_keys(row: dict, group_by: list[str]) -> list[tuple[str, ...]]:
    """The groups one row belongs to: one per value combination (a conference with two residents is in both)."""
    per_field = []
    for g in group_by:
        v = row.get(g)
        vals = [str(x) for x in v] if isinstance(v, list) and v else [MISSING_GROUP] if v in (None, []) else [str(v)]
        per_field.append(list(dict.fromkeys(vals)))
    return list(product(*per_field))


def row_groups(rows: list[dict], group_by: list[str]) -> list[GroupRow]:
    """Counts per value combination, largest first (then by value); a missing value is its own group."""
    counts: dict[tuple[str, ...], int] = {}
    for r in rows:
        for key in row_keys(r, group_by):
            counts[key] = counts.get(key, 0) + 1
    return [GroupRow(k, n) for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def row_sort(rows: list[dict], sort: Sort | None) -> list[dict]:
    """Rows by the plan's sort field (missing values last), else in their natural order."""
    if sort is None:
        return rows
    present = [r for r in rows if r.get(sort.field) is not None]
    present.sort(key=lambda r: r[sort.field], reverse=sort.direction == "desc")
    return present + [r for r in rows if r.get(sort.field) is None]
