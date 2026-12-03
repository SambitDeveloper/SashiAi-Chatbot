"""Who and what an answered turn was about (its mentions), and what its answer needed (its disclosures).

Mentions come from what the question named (masked names with exactly one candidate, or a bound back-reference), the
plan's lookups, and the rows the answer showed. Up to MAX_PER_KIND per kind are stored; the full count is kept too,
so a later "her" after a list of 30 residents is asked about, never bound to one of the stored ten.
Disclosures are the capabilities the plan needed (app/auth/guard.py): re-checked before the answer is shown again.
"""

from app.auth.guard import required_capabilities
from app.engine.turn import TurnRecord
from app.memory.models import Mention

MAX_PER_KIND = 10


def mentions_of(record: TurnRecord) -> tuple[list[Mention], dict[str, int]]:
    """The turn's mentions (at most MAX_PER_KIND per kind) and the full count per kind."""
    index, plan, data, named = record.index, record.plan, record.data, record.named
    labels = getattr(index, "display_by_id", {}) or {}
    found: dict[str, dict[str, str]] = {"resident": {}, "staff": {}}

    def resident(rid, label: str | None = None) -> None:
        key = str(rid or "").upper()
        name = labels.get(key) or label
        if key and name:
            found["resident"].setdefault(key, name)

    def staff(name, designation: str | None = None) -> None:
        name = str(name or "").strip()
        if name:
            found["staff"].setdefault(f"{name}|{designation or ''}", name)

    for b in record.bound:  # who a back-reference was bound to keeps exactly its stored identity
        if b["kind"] == "resident":
            resident(b["key"], b["label"])
        else:
            name, _, designation = b["key"].partition("|")
            staff(name, designation or None)
    for kind, key in named:
        resident(key) if kind == "resident" else staff(key)
    lookup = getattr(plan, "lookup", None)
    for rid in getattr(lookup, "residents", None) or []:
        resident(rid)
    if data is not None:
        for row in [*(data.looked_up or []), *(data.rows or [])]:
            first, last = row.get("firstName"), row.get("lastName")
            resident(row.get("residentId") or row.get("id"), f"{first} {last}".strip() if first or last else None)
        for row in data.staff_rows or []:
            staff(row.get("name"), row.get("designation"))
    if not found["staff"]:
        for name in getattr(lookup, "staff", None) or []:
            staff(name)
    # a staff member named without a designation and also listed with one is ONE person: keep the precise key
    precise = {k.split("|")[0] for k in found["staff"] if not k.endswith("|")}
    found["staff"] = {k: v for k, v in found["staff"].items() if not (k.endswith("|") and k[:-1] in precise)}

    mentions = [Mention(kind, key, label) for kind, rows in found.items() for key, label in list(rows.items())[:MAX_PER_KIND]]  # type: ignore[arg-type]
    return mentions, {kind: len(rows) for kind, rows in found.items() if rows}


def disclosures_of(record: TurnRecord) -> list[str]:
    plan = record.plan
    if plan is None or not getattr(plan, "is_data_query", False):
        return []
    return required_capabilities(plan)
