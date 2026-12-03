"""Answers without any model for two kinds of question: about ONE named person, and about a registry collection
(beds, rides, care conferences ...) when the registry and language config explain every word.
A mixin of QueryService (engine/service.py)."""

import calendar
import logging
import re
import time
from typing import Any

from pydantic import ValidationError

from app.auth.guard import AccessDenied, require
from app.engine import people
from app.engine.executor import execute
from app.engine.resolver import people_named
from app.engine.responder import build_response
from app.engine.steps import PIPELINE_LOGGER
from app.engine.turn import Turn
from app.llm.translator import ModelUsage
from app.nlu.direct_query import collection_plan
from app.schema.plan import CARE_TYPES, STATUSES, QueryPlan

log = logging.getLogger(PIPELINE_LOGGER)  # the whole question pipeline logs under one name (steps.py)


# words that are never a person's name in "Who is …?": statuses, care types, months and weekdays
_NOT_A_NAME = re.compile(r"\b(?:" + "|".join(sorted(
    {v.replace("_", " ") for v in (*CARE_TYPES, *STATUSES)} | {m.lower() for m in (*calendar.month_name[1:], *calendar.day_name)},
    key=len, reverse=True)) + r")\b")  # fmt: skip


class FastAnswers:
    """Person and collection fast paths. Uses the service's index, repo, routes and person_questions."""

    async def _answer_person(self, t: Turn) -> dict[str, Any] | None:
        """Fast path for simple questions about ONE named person ("Who is Jone?", "What is Jone's designation?",
        "Is Jone active?"): the candidates the index knows, limited to the kinds the question can be about, then one
        ordinary lookup plan executed and answered like any other, or a clarification listing exactly who matches.
        No model call, so the name never leaves the server. A name that only residents have and that the masking
        already recognised keeps the usual resident path; nobody with that name → the normal pipeline."""
        if t.refers_back:
            return None
        asked = self.person_questions.parse(t.question)
        if asked is None or not asked.kinds:
            return None
        found = people.candidates(asked, self.index)
        kinds = [k for k, v in found.items() if v]
        if not kinds:
            return self._person_not_found(t, asked.name) if self._unknown_person(t, asked) else None
        if (kinds == ["residents"] and t.mask.placeholders and asked.kind is None and not asked.detail
                and len(found["residents"]) == 1):
            return None  # ONE resident: the resident fast path answers it (and remembers the resident for follow-ups)
        trace = t.trace
        trace.skip_until("fast_path", "question about one named person")
        # one person's details only (phone, email, assigned residents): several matching staff → ask which one, never
        # an answer listing blanks ("Jone: | Jone:")
        one_record = bool(asked.sections) or any(a in people.ONE_PERSON_ATTRIBUTES for a, _ in asked.attributes)
        single = len(kinds) == 1 and (kinds[0] == "staff" and not one_record and len({s["name"] for s in found["staff"]}) <= 5
                                      or len(found[kinds[0]]) == 1)  # fmt: skip
        access, data = None, None
        if single and asked.sections:  # app permissions of ONE staff member (yes / no per section asked)
            require(["staff_permissions"], "plan")  # not an executed plan: checked here (the gate already did)
            person = found["staff"][0]
            records = await self.repo.staff_access(person["name"], person["designation"])
            if len(records) == 1:
                access = people.access_answer(asked, person, records[0])
            else:
                single = False  # two records with the same name AND designation: never guess whose permissions
        if access is not None:
            plan = QueryPlan(action="lookup", entity="staff", lookup={"staff": [found["staff"][0]["name"]]})
            trace.record("fast_path", "answered", method="person name", kind="staff", sections=len(asked.sections))
            response, matched, total, subject = access, 1, 1, "staff"
        elif single:
            kind = kinds[0]
            plan = people.plan_for(asked, kind, found[kind])
            trace.record("fast_path", "answered", method="person name", kind=kind)
            data = await execute(plan, self.repo)
            if kind == "staff" and data.staff_rows and asked.detail:  # same name, another designation: another person
                wanted = {s["designation"] for s in found["staff"]}
                data.staff_rows = [r for r in data.staff_rows if r.get("designation") in wanted] or data.staff_rows
                data.matched = len(data.staff_rows)
                if data.staff_contacts_withheld and len(data.staff_rows) == 1:
                    # contacts were withheld because the NAME matches several people; the detail picked exactly one
                    full = [r for r in await self.repo.staff_by_names([data.staff_rows[0]["name"]], contacts=True)
                            if r.get("designation") in wanted]  # fmt: skip
                    if len(full) == 1:
                        data.staff_rows, data.staff_contacts_withheld = full, False
            response, matched, total = build_response(plan, data), data.matched, data.total
            subject = "staff" if kind == "staff" else "resident"
        else:
            plan = QueryPlan(action="clarify", message=people.message(asked, found))
            trace.record("fast_path", "clarified", method="person name", candidates=sum(len(v) for v in found.values()))
            response = {
                "headline": "Which person do you mean?",
                "summaryText": plan.message,
                "count": 0,
                "needsClarification": True,
                "clarificationOptions": people.options(asked, found, self.index, self.person_questions.kind_words,
                                                       self.person_questions.max_options),
            }  # fmt: skip
            matched = total = 0
            subject = "staff" if kinds == ["staff"] else "person"
        if t.record is not None:  # conversation memory: who this answer was about (app/memory)
            t.record.plan, t.record.data = plan, data
        self.stats.queries += 1
        self.stats.by_tier["direct"] += 1
        latency = round((time.perf_counter() - t.started) * 1000)
        trace.finish("clarified" if plan.action == "clarify" else "answered", tier="direct", model_calls=0)
        return self._result(t.query_id, t.question, plan, matched, total, response, "direct", ModelUsage(), latency,
                            validation_result="ok" if plan.is_data_query else "not_run", subject=subject)  # fmt: skip

    def _collection_mask(self, t: Turn):
        """The question with people masked by the caller's own names (with snf_mcp the startup index is empty)."""
        index = self.index
        if t.mask.placeholders or t.mask.model_persons or t.mask.family or index is None:
            return t.mask
        return index.mask(t.question, family=self.settings.family_name_resolution_enabled)

    async def _answer_collection(self, t: Turn, spec, mask) -> dict[str, Any] | None:
        """A question about ONE registry collection read straight from the Care App (beds, transport requests ...),
        answered without the model when every word is explained by the registry and the language config
        (direct_query.collection_plan); None otherwise. Resident names are masked with the caller's own names (with
        snf_mcp the startup index is empty: names are loaded per caller). The plan runs like any other: the access
        guard (the capability that is base_of the entity), then the caller's data source."""
        index = self.index
        values_of = getattr(self.repo, "collection_values", None)  # recorded values: "hospital" is a destination
        known = await values_of(spec) if values_of is not None else {}
        raw = collection_plan(mask.model_text or mask.text, spec, t.today_d,
                              (self.routes.get("direct") or {}).get("collections") or {}, people_named(mask, index),
                              known)  # fmt: skip
        try:
            plan = QueryPlan.model_validate(raw) if raw is not None else None
        except ValidationError:
            plan = None
        if plan is None:
            return None
        t.trace.skip_until("fast_path", "collection question")
        try:
            data = await execute(plan, self.repo)
        except AccessDenied as exc:
            return self._access_denied(t, exc)
        response = build_response(plan, data)
        if t.record is not None:
            t.record.plan, t.record.data = plan, data
        t.trace.record("fast_path", "answered", method="collection", collection=spec.name)
        t.trace.finish("answered", tier="direct", model_calls=0)
        self.stats.queries += 1
        self.stats.by_tier["direct"] += 1
        latency = round((time.perf_counter() - t.started) * 1000)
        return self._result(t.query_id, t.question, plan, data.matched, data.total, response, "direct", ModelUsage(),
                            latency, validation_result="ok")  # fmt: skip

    def _unknown_person(self, t: Turn, asked) -> bool:
        """A question about ONE named person that nobody can answer: nothing in it was recognised as a person, and the
        name is clearly a name (every word capitalised; not a status, care type, month or weekday) that no person the
        caller may see has, nor anything close (EntityIndex.name_is_unknown). The model only ever sees known names as
        placeholders, so it could not answer either: reply "not found" with 0 tokens, the same for every reason
        (another facility, not assigned to the caller, a typo), so it never tells whether the person exists.
        A place is not a person: questions about a facility or wing, about someone's residents ("Residents in Oak
        Court"), or with the name right after "in" / "at" / "from" keep their normal path."""
        name = asked.name
        words = name.split()
        if not words or t.mask.placeholders or t.mask.family or t.mask.persons or t.mask.model_persons:
            return False
        before = asked.text[: asked.name_span[0]].split()[-1:]
        if {a for a, _ in asked.attributes} & {"facility", "staff_residents"} or [w.lower() for w in before] in (
                ["in"], ["at"], ["from"]):  # fmt: skip
            return False
        if not all(w[:1].isupper() for w in words) or _NOT_A_NAME.search(name.lower()):
            return False
        return self.index.name_is_unknown(name)

    def _person_not_found(self, t: Turn, name: str) -> dict[str, Any]:
        message = f"I couldn't find \"{name}\" in the records you can see. Please check the spelling."
        plan = QueryPlan(action="clarify", message=message)
        response = {"headline": "Not found", "summaryText": message, "count": 0, "needsClarification": True}
        t.trace.skip_until("fast_path", "question about one named person")
        t.trace.record("fast_path", "not_found", method="person name")
        t.trace.finish("clarified", tier="direct", model_calls=0)
        self.stats.queries += 1
        self.stats.by_tier["direct"] += 1
        latency = round((time.perf_counter() - t.started) * 1000)
        return self._result(t.query_id, t.question, plan, 0, 0, response, "direct", ModelUsage(), latency,
                            validation_result="not_run", subject="person")  # fmt: skip
