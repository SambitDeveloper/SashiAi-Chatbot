"""What the model is given for ONE question: the schema context, the relevant relation sections and the analysis brief.

Only what this question can need goes into the prompt (each section costs prompt tokens on every call).
A mixin of QueryService (engine/service.py)."""

import json
import logging
import re
from datetime import date

from app.domain.relations import family_relation
from app.domain.staff import staff_config
from app.engine.grounding import DateScan
from app.engine.steps import PIPELINE_LOGGER
from app.engine.turn import Turn
from app.llm.translator import SchemaContext, TranslationRequest
from app.schema.plan import canonical_field
from app.schema.registry import collections_named

log = logging.getLogger(PIPELINE_LOGGER)  # the whole question pipeline logs under one name (steps.py)


class ModelInput:
    """Builds the model's TranslationRequest. Uses the service's index, settings and direct_builder."""

    def schema_context(self, relevant_wings: list[str] | None = None) -> SchemaContext:
        """Schema metadata for the model: only the wings relevant to the question, never the whole facility list
        (each name costs ~16 prompt tokens; a real database's full list overflowed the context and made every new
        prompt slow). Any wing the model writes is still resolved and validated against the full live list."""
        idx = self.index
        example_wing = sorted(idx.wings)[0] if idx.wings else None
        return SchemaContext(
            idx.statuses, idx.care_types, list(relevant_wings or []), idx.caregiver_values(), example_wing,
            family_relations=list(idx.family_relations),
            family_names=self.settings.family_name_resolution_enabled,
        )

    def _relevant_wings(self, masked: str, previous_json: str | None) -> list[str]:
        """Facilities named in the question, plus those in a previous RequestIR."""
        wings = [w for values in self.index.mentioned_wings(masked).values() for w in values]
        if previous_json:
            try:
                ir = json.loads(previous_json)

                def walk(node):
                    if not isinstance(node, dict):
                        return
                    if canonical_field(node.get("field")) == "facility":
                        value = node.get("value")
                        wings.extend(value if isinstance(value, list) else [value] if value else [])
                    for child in node.get("children") or []:
                        walk(child)
                    walk(node.get("child"))

                walk(ir.get("where"))
            except (ValueError, AttributeError):
                pass
        return list(dict.fromkeys(wings))

    def _request(
        self, masked: str, today: str, previous_json: str | None, scan: DateScan, hint: str | None = None,
        brief: str | None = None, retry_ir_json: str | None = None, timeout_s: float | None = None,
        model_question: str | None = None, collections: tuple | None = None,
    ) -> TranslationRequest:
        """`masked`: the masked question the date/number scan ran on (its positions); `model_question`: what the model
        reads (the same, with recognised staff names as person_N as well). None → `masked`."""
        context = self.schema_context(self._relevant_wings(masked, previous_json))
        # only the relation sections this question can need (each costs hundreds of prompt tokens on every call)
        context.family_rules, context.staff_rules = self._relations_needed(model_question or masked, previous_json, brief)
        # the collection(s) the service detected for this question (its words, recorded values, or the previous turn's
        # collection for a genuine follow-up; none: not a collection question); callers without detection: the
        # registry's collection words and the previous plan
        context.collections = tuple(collections) if collections is not None else collections_named(model_question or masked, previous_json)
        hints = scan.hints() + [
            f"'{masked[n.start : n.end]}' = age {' '.join(f'{k} {v}' for k, v in n.bounds.items())}" for n in scan.numbers
        ]
        return TranslationRequest(
            model_question or masked, today, context, previous_json, hints, hint, brief, retry_ir_json, timeout_s=timeout_s
        )

    @staticmethod
    def _relations_needed(question: str, previous_json: str | None, brief: str | None) -> tuple[bool, bool]:
        """(family, staff): does the model need the family / staff rules for this question? A relation word, a person
        placeholder that may be that kind of person, or a previous plan that used the relation's fields."""
        text = f"{question}\n{brief or ''}"
        prev = previous_json or ""
        rel, cfg = family_relation(), staff_config()
        person = re.search(r"\bperson_\d+\b", question) is not None
        family = (rel is not None and rel.cue_in(question, question) is not None) or person or "family_" in text or "family_" in prev
        staff = (cfg is not None and cfg.cue_in(question) is not None) or person or "staff member" in text or '"staff' in prev
        return family, staff

    def _model_brief(self, t: Turn) -> str | None:
        """The analysis brief, with names the model must not see replaced, plus what kind each person_N is."""
        brief = t.mask.hide_names(self._question_brief(t.question, t.mask, t.intent, t.today_d))
        people_line = self.index.people_hint(t.mask)
        if people_line:
            head = "Analysis (automatic, may be wrong; the question decides):"
            brief = f"{brief}\n{people_line}" if brief else f"{head}\n{people_line}"
        return brief

    def _question_brief(self, question: str, mask, intent, today_d: date) -> str | None:
        """The analysis brief for the local model (nlu/brief.py); None when disabled or nothing was understood."""
        if not self.settings.llm_question_brief or self.direct_builder is None:
            return None
        try:
            return self.direct_builder.describe(question, mask, intent, self.index, today_d).to_text()
        except Exception as exc:  # the brief is a help, never a reason to fail the question
            log.warning("question brief failed: %s", type(exc).__name__)
            return None
