"""Human-readable "Interpreted as" chips, so staff can see exactly how a question was understood."""

from collections.abc import Callable
from datetime import date

from app.data.repository import MISSING_GROUP
from app.data.schema_config import collections, field_spec
from app.models.plan import DateRange, Filters, QueryPlan


def _labels(attr: str) -> dict[str, str]:
    """Plan field → its label of one kind (label / group_label / show_label), first definition in registry order."""
    out: dict[str, str] = {}
    for c in collections().values():
        for f in c.fields.values():
            if getattr(f, attr):
                out.setdefault(f.name, getattr(f, attr))
    return out


# All labels come from the collection registry (app/data/resident_schema.yaml `collections`).
STATUS_LABELS = field_spec("status").values
CARE_TYPE_LABELS = field_spec("care_type").values
GROUP_LABELS = _labels("group_label")
ATTRIBUTE_LABELS = _labels("show_label")
STAFF_TYPE_LABELS = field_spec("staff_type", "staff").values
FAMILY_FLAG_LABELS = field_spec("family_flags").values
_SET_FIELDS = [(n, label) for n, label in _labels("label").items() if field_spec(n).kind in ("value", "text")]
_DATE_CHIPS = [(n, label) for n, label in _labels("label").items() if field_spec(n).kind == "date"]
# measured numbers other than age (a ride's price, distance ...): their condition chips
_NUMBER_CHIPS = [(n, label) for n, label in _labels("label").items()
                 if field_spec(n).kind == "number" and not field_spec(n).whole_years]  # fmt: skip


def _number_chip(name: str, label: str, r) -> str:
    unit = f" {field_spec(name).unit}" if field_spec(name).unit else ""
    if not r.has_range:
        return f"{label}: {'not recorded' if r.missing else 'recorded'}"
    words = [f"{w} {v:g}{unit}" for w, v in (("at least", r.min), ("more than", r.above), ("at most", r.max),
                                             ("less than", r.below)) if v is not None]  # fmt: skip
    return f"{label}: {' and '.join(words)}" + (" or not recorded" if r.missing else "")


def role_label(value: str) -> str:
    """A canonical role for display ("case_manager" → "Case Manager"); the recorded designation is shown elsewhere."""
    return value.replace("_", " ").title()


def label_value(field_name: str, value: str) -> str:
    if value == MISSING_GROUP:  # the one group of residents whose field is not recorded
        return MISSING_GROUP
    if field_name == "status":
        return STATUS_LABELS.get(value, value)
    if field_name == "care_type":
        return CARE_TYPE_LABELS.get(value, value)
    if field_name == "family_flags":
        return FAMILY_FLAG_LABELS.get(value, value)
    if field_name in ("family_relation", "family_type"):
        return value.replace("_", " ")
    if field_name == "staff_role":
        return role_label(value)
    if field_name == "staff_status":
        return value.title()
    if field_name == "staff_type":
        return STAFF_TYPE_LABELS.get(value, value)
    spec = field_spec(field_name)
    return (spec.values or {}).get(value, value) if spec else value


def _count_chip(label: str, lo: int | None, hi: int | None, none_text: str) -> str:
    if hi == 0:
        return none_text
    if lo is not None and lo == hi:
        return f"{label}: exactly {lo}"
    if lo is not None and hi is not None:
        return f"{label}: {lo} to {hi}"
    return f"{label}: at least {lo}" if lo is not None else f"{label}: at most {hi}"


def fmt_date(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def _range_text(r: DateRange) -> str:
    if r.start and r.end:
        return f"on {fmt_date(r.start)}" if r.start == r.end else f"{fmt_date(r.start)} – {fmt_date(r.end)}"
    return f"since {fmt_date(r.start)}" if r.start else f"up to {fmt_date(r.end)}"


def describe_filters(f: Filters) -> list[str]:
    chips: list[str] = []
    for field_name, label in _SET_FIELDS:
        sf = getattr(f, field_name)
        if sf is None:
            continue
        if sf.include or sf.missing is True:
            shown = [label_value(field_name, v) for v in sf.include or []]
            if sf.missing is True:
                shown.append("not recorded")
            chips.append(f"{label}: {' or '.join(shown)}")
        if sf.missing is False:
            chips.append(f"{label}: recorded")
        if sf.exclude:
            chips.append(f"{label}: not {' / '.join(label_value(field_name, v) for v in sf.exclude)}")
        for words, needles in (("starts with", sf.starts_with), ("contains", sf.contains)):
            if needles:  # literal text as the user wrote it (never a vocabulary label)
                chips.append(f"{label}: {words} " + " or ".join(f'"{n}"' for n in needles))
    if f.family_count:
        lo, hi = f.family_count.min, f.family_count.max
        if hi == 0:
            chips.append("Family: none recorded")
        elif lo is not None and lo == hi:
            chips.append(f"Family members: exactly {lo}")
        elif lo is not None and hi is not None:
            chips.append(f"Family members: {lo} to {hi}")
        else:
            chips.append(f"Family members: at least {lo}" if lo is not None else f"Family members: at most {hi}")
    if f.staff_count:
        chips.append(_count_chip("Active assigned staff", f.staff_count.min, f.staff_count.max, "Active assigned staff: none"))
    if f.staff_resident_count:
        r = f.staff_resident_count
        chips.append(_count_chip("Assigned residents", r.min, r.max, "Assigned residents: none"))
    if f.age:
        lo, hi = f.age.min, f.age.max
        if not f.age.has_range:
            chips.append("Age: not recorded" if f.age.missing else "Age: recorded")
        else:
            text = f"Age: {lo}" if lo == hi else f"Age: {lo}–{hi}" if lo is not None and hi is not None else (
                f"Age: {lo}+" if lo is not None else f"Age: {hi} or younger"
            )
            chips.append(text + (" or not recorded" if f.age.missing else ""))
    for field_name, label in _NUMBER_CHIPS:
        r = getattr(f, field_name, None)
        if r is not None:
            chips.append(_number_chip(field_name, label, r))
    for field_name, label in _DATE_CHIPS:
        r = getattr(f, field_name)
        if r is None:
            continue
        if not r.has_range:
            chips.append(f"{label}: {'date not recorded' if r.missing else 'date recorded'}")
        else:
            chips.append(f"{label}: {_range_text(r)}" + (" or date not recorded" if r.missing else ""))
    return chips


def describe_plan(plan: QueryPlan, name_of: Callable[[str], str]) -> list[str]:
    chips: list[str] = ["Staff members"] if plan.entity == "staff" else []
    match plan.action:
        case "count":
            chips.append("Count")
        case "list":
            chips.append("List")
            if plan.output_fields:
                chips.append("Show: " + ", ".join(ATTRIBUTE_LABELS.get(a, a) for a in plan.output_fields))
        case "breakdown":
            chips.append("Breakdown by " + " × ".join(GROUP_LABELS[g] for g in plan.group_by))
            if plan.output_fields:
                chips.append("Show: " + ", ".join(ATTRIBUTE_LABELS.get(a, a) for a in plan.output_fields))
        case "aggregate":
            op = {"avg": "Average", "max": "Highest", "min": "Lowest", "sum": "Total"}[plan.aggregate.op]
            what = (field_spec(plan.aggregate.field).label or plan.aggregate.field).lower()  # age, price, distance ...
            chips.append(
                f"{op} {what}" + (" by " + " × ".join(GROUP_LABELS[g] for g in plan.group_by) if plan.group_by else "")
            )
        case "lookup":
            chips.extend(f"Resident: {name_of(i)} ({i})" for i in plan.lookup.residents)
            chips.extend(f"Staff: {n}" for n in plan.lookup.staff or [])
            chips.extend(f"Asked: {ATTRIBUTE_LABELS.get(a, a)}" for a in plan.output_fields)
    chips.extend(describe_filters(plan.filters))
    if plan.sort:
        s = plan.sort
        if s.field == "age":
            what = "Oldest first" if s.direction == "desc" else "Youngest first"
        else:
            what = f"{'Most recent' if s.direction == 'desc' else 'Earliest'} {ATTRIBUTE_LABELS.get(s.field, s.field).lower()}"
        if s.field == "family_count":
            what = "Most family members first" if s.direction == "desc" else "Fewest family members first"
        if s.field == "staff_resident_count":
            what = "Most assigned residents first" if s.direction == "desc" else "Fewest assigned residents first"
        if s.field == "staff_name":
            what = "By name" + (" (Z–A)" if s.direction == "desc" else "")
        chips.append(f"{what} · top {plan.limit}" if plan.limit else what)
    return chips
