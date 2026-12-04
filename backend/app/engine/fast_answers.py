"""Answers without any model for two kinds of question: about ONE named person, and about a registry collection
(beds, rides, care conferences ...) when the registry and language config explain every word.
A mixin of QueryService (engine/service.py)."""

import calendar
import dataclasses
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
from app.nlu.request_ir import request_ir_from_plan
from app.schema.plan import CARE_TYPES, STATUSES, QueryPlan
from app.schema.registry import collection_evidence, collection_of, collections, sourced, word_stem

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

    async def _detect_collections(self, t: Turn) -> tuple[str, ...]:
        """Which registry collection this question is about (sets t.collections / t.collection_followup), from its own
        words (registry.collection_evidence: collection words, field phrases, recorded values) or — for a genuine
        follow-up — the previous turn's collection. A genuine follow-up: it refers back ("those", "his", "and …"), or
        it is a fragment of the previous question ("only the completed ones": no operation of its own, no collection
        named) about that collection. Returns the collections when several fit equally and nothing decides (the user
        is asked); () otherwise."""
        mask = self._collection_mask(t)
        text = mask.model_text or mask.text
        values: dict[str, dict[str, list[str]]] = {}
        values_of = getattr(self.repo, "collection_values", None)  # recorded values: "Dentist" is a destination
        if values_of is not None:
            for spec in sourced():
                if any(f.vocabulary for f in spec.fields.values()):
                    values[spec.name] = await values_of(spec)
        t.collection_values = values
        ev = collection_evidence(text, values)
        names_someone = bool(t.mask.placeholders or t.mask.persons or t.mask.model_persons or t.mask.family)
        if ev.weak and names_someone:
            # one label word ("kind", "destination") never moves a question about a named person to a collection:
            # "what kind of care does Harold Finch get?" stays about Harold Finch
            ev = dataclasses.replace(ev, names=(), weak=False)
        entity = (t.previous_plan or {}).get("entity")
        prev = next((c.name for c in sourced() if entity and c.entity == entity), None)
        t.previous_collection = prev
        fragment = not t.structure.operations and not ev.by_noun
        if ev.names:
            t.collections = ev.names
            t.collection_followup = prev is not None and (t.refers_back or (fragment and prev in ev.names))
        elif ev.ambiguous:
            if prev in ev.ambiguous and (t.refers_back or fragment):  # the conversation decides between them
                t.collections, t.collection_followup = (prev,), True
            else:
                return ev.ambiguous
        elif prev is not None:
            # about residents or staff instead: a person named, the registry's own name for those rows ("residents",
            # "staff"), or a phrase only their registry uses ("care type")
            rows = {word_stem(w) for c in collections().values() if not c.source for w in (c.label, c.one or "") if w}
            stems = {word_stem(w) for w in re.findall(r"[a-z]+", text.lower())}
            about_someone_else = bool(t.mask.placeholders or t.mask.persons or t.mask.model_persons or t.mask.family
                                      or stems & rows or ev.resident_only)  # fmt: skip
            if t.refers_back or (fragment and not about_someone_else):
                t.collections, t.collection_followup = (prev,), True
        if t.collections:
            log.info("collection detected", extra={"query_id": t.query_id, "collections": list(t.collections),
                                                   "followup": t.collection_followup,
                                                   "by": "collection word" if ev.by_noun else "field / value" if ev.names
                                                   else "previous turn"})  # fmt: skip
        return ()

    def _follow_up_filters(self, t: Turn, spec, plan: dict) -> dict | None:
        """A follow-up's plan built on the previous turn's (same collection): the previous conditions, then this
        question's own (its own condition on a field replaces the previous one: "and care plan ones?"). From another
        collection only the people carry over, by the kind of name the fields hold (registry `names_of`): "does he
        also have rides?" after his conferences. None when the previous plan cannot be built on safely."""
        prev = t.previous_plan or {}
        if not prev.get("entity"):
            return None
        mine = dict(plan.get("filters") or {})
        if prev.get("entity") == spec.entity:
            return {**(prev.get("filters") or {}), **mine}
        before = collection_of(prev["entity"])
        carried: dict = {}
        for name, cond in (prev.get("filters") or {}).items():
            kinds = set(before.fields[name].names_of) if name in before.fields else set()
            targets = [n for n, f in spec.fields.items() if kinds & set(f.names_of)]
            if kinds and len(targets) == 1 and targets[0] not in mine:
                carried[targets[0]] = cond
        return {**carried, **mine}

    def _masked_request(self, t: Turn, plan: QueryPlan, names: dict[str, dict[str, list[str]]]) -> tuple[dict, dict]:
        """The request a fast-path collection answer leaves for the next turn's model call: the executed plan with
        every name written back as the question's placeholder (the model never reads a name). The remember step makes
        the placeholders portable to the next turn (service._portable_request)."""
        dumped = plan.model_dump(mode="json", exclude_none=True)
        spec = collection_of(plan.entity)
        for name, cond in (dumped.get("filters") or {}).items():
            f = spec.fields.get(name)
            if not f or not f.names_of or not isinstance(cond, dict):
                continue
            for bucket in ("include", "exclude", "all_of"):
                out = []
                for value in cond.get(bucket) or []:
                    key = next((k for k, kinds in names.items() if any(value in (kinds.get(kind) or []) for kind in f.names_of)), None)
                    out.append(key or value)
                if out:
                    cond[bucket] = list(dict.fromkeys(out))
        return request_ir_from_plan(dumped, t.mask.model_text or t.mask.text), {}

    async def _answer_collection(self, t: Turn, spec, mask) -> dict[str, Any] | None:
        """A question about ONE registry collection read straight from the Care App (beds, transport requests ...),
        answered without the model when every word is explained by the registry and the language config
        (direct_query.collection_plan); None otherwise. Resident names are masked with the caller's own names (with
        snf_mcp the startup index is empty: names are loaded per caller). The plan runs like any other: the access
        guard (the capability that is base_of the entity), then the caller's data source."""
        index = self.index
        values_of = getattr(self.repo, "collection_values", None)  # recorded values: "hospital" is a destination
        known = await values_of(spec) if values_of is not None else {}
        names = people_named(mask, index)
        raw = collection_plan(mask.model_text or mask.text, spec, t.today_d,
                              (self.routes.get("direct") or {}).get("collections") or {}, names, known)  # fmt: skip
        if raw is not None and t.collection_followup:
            # a follow-up continues the previous query: its conditions are kept (never silently dropped); when they
            # cannot be built on, the model decides with the previous request in hand
            merged = self._follow_up_filters(t, spec, raw)
            if merged is None:
                return None
            raw = {**raw, "filters": merged}
        elif raw is not None and t.refers_back:
            return None  # refers back to something the fast path cannot carry over (or to nothing): never answered here
        try:
            plan = QueryPlan.model_validate(raw) if raw is not None else None
        except ValidationError:
            plan = None
        if plan is None:
            return None
        t.trace.skip_until("fast_path", "collection question")
        try:
            data = await execute(plan, self.repo)  # the plan guard and row scope of THIS caller, every time
        except AccessDenied as exc:
            return self._access_denied(t, exc)
        response = build_response(plan, data)
        self._remember(t, plan, data, *self._masked_request(t, plan, names))
        t.trace.record("fast_path", "answered", method="collection", collection=spec.name,
                       followup=t.collection_followup or None)  # fmt: skip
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
