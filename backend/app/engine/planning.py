"""Planning stages of QueryService (steps 07-15): question → executable, validated QueryPlan.

Order: comparison pre-check, intent classifier and deterministic fast path; stored semantic plan template; failure
cache; the model (one RequestIR, at most one retry with feedback); then value resolution and the grounding check that
every plan passes, whatever produced it. A mixin of QueryService (engine/service.py), which owns all state used here."""

import asyncio
import copy
import dataclasses
import json
import logging
import re
import time
from typing import Any

from app.domain.staff import staff_config
from app.engine.grounding import DateScan, apply_deterministic_fixes, canonical_recorded_values, check_plan
from app.engine.messages import (
    GATE_MESSAGE,
    OR_ACROSS_FIELDS_MESSAGE,
    clarify_message,
    compile_failure_message,
    not_found_message,
)
from app.engine.resolver import resolve_plan
from app.engine.steps import PIPELINE_LOGGER, reason_code
from app.engine.turn import ModelCalls, Turn
from app.llm.translator import TranslatorUnavailable
from app.nlu.grammar import skeleton as grammar_skeleton
from app.nlu.request_ir import (
    IRCompilationError,
    compile_request_ir,
    display_evidence,
    normalize_request_ir,
    request_ir_from_plan,
)
from app.schema.plan import QueryPlan
from app.schema.registry import collections, collections_named

log = logging.getLogger(PIPELINE_LOGGER)


def _names_phrase(question: str, value: str) -> bool:
    """The question names this recorded value as a phrase, in any inflection ("quarterly reviews" names Quarterly Review)."""
    from app.schema.registry import _stems

    words, phrase = list(_stems(question)), _stems(value)
    n = len(phrase)
    return bool(phrase) and any(tuple(words[i : i + n]) == phrase for i in range(len(words) - n + 1))  # the whole question pipeline logs under one name (steps.py)


RETRY_MIN_BUDGET_S = 1.0  # a retry with less of the request's model-time budget left than this is not attempted


def _compile_hint(exc: IRCompilationError) -> str:
    """Retry feedback for a RequestIR the strict validator rejected: the exact problems, nothing reworded."""
    lines = ["Your previous RequestIR was rejected by the validator:", *(f"- {d}" for d in exc.details)]
    lines.append(
        "Fix ONLY these problems and keep every other part of the interpretation. Use only the listed fields and "
        "operators. If the question really needs something they cannot express, put that part in \"unsupported\" "
        "with its exact evidence instead of approximating it."
    )
    return "\n".join(lines)


def _normalised_plan(raw: Any) -> str:
    """Canonical JSON for comparing model RequestIR candidates across retries."""
    if not isinstance(raw, dict):
        return json.dumps(raw)

    def normalise(value):
        if isinstance(value, dict):
            out = {k: normalise(v) for k, v in value.items() if k != "uses_previous"}
            if value.get("kind") in {"and", "or"} and isinstance(out.get("children"), list):
                out["children"] = sorted(out["children"], key=lambda item: json.dumps(item, sort_keys=True))
            if value.get("operator") in {"in", "not_in"} and isinstance(out.get("value"), list):
                out["value"] = sorted(out["value"], key=str)
            return out
        if isinstance(value, list):
            return [normalise(item) for item in value]
        return value

    return json.dumps(normalise(raw), sort_keys=True, default=str)


_PLACEHOLDER = re.compile(r"^resident_\d+$")


def _redact_for_log(raw: Any) -> Any:
    """Keep structure for diagnostics while redacting evidence, condition values and entity names."""
    if not isinstance(raw, dict):
        return "<not a JSON object>"

    def scrub(value, key: str | None = None):
        if key in {"evidence", "message", "reason"} and isinstance(value, str):
            return f"<{len(value)} characters>"
        if key in {"value", "include", "exclude"}:
            if isinstance(value, list):
                return ["<value>" for _ in value]
            return "<value>" if value is not None else None
        if key == "residents" and isinstance(value, list):
            return [r if isinstance(r, str) and _PLACEHOLDER.match(r) else "<resident>" for r in value]
        if isinstance(value, dict):
            return {k: scrub(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        return value

    return scrub(raw)


class PlanningStages:
    """Steps 07-15 of QueryService. Uses the service's index, settings, translator, planners and caches."""

    async def _plan_deterministic(self, t: Turn) -> None:
        """Comparison pre-check, intent classifier and the deterministic fast path (no model)."""
        trace, mask, question = t.trace, t.mask, t.question
        if self.precheck_comparisons and t.structure.is_comparison:
            kind = "reference" if t.structure.references else "cross_record"
            t.raw, t.tier = {"action": "clarify", "message": self.structure.messages[kind]}, "direct"
            t.fallback_reason = f"unsupported:comparison:{kind}"
            trace.record("comparison_check", "not_supported", kind=kind)
        else:
            trace.record("comparison_check", "passed" if not t.structure.is_comparison else "precheck_off")
        if t.raw is None and self.intent_router and self.intent_router.ready:
            # Classify the KIND of question on the skeleton (date/age phrases removed): they carry no intent
            # signal but would pull the embedding away from the route examples and drop the router's score.
            route_text = grammar_skeleton(mask.text, t.today_d)
            trace.start("intent_classifier")
            t.intent = await asyncio.to_thread(self.intent_router.score, route_text)
            intent = t.intent
            trace.record("intent_classifier", "scored" if intent else "no_score", method="embedding (bge-small)",
                         route=intent.route if intent else None,
                         confidence=round(intent.confidence, 3) if intent else None,
                         margin=round(intent.margin, 3) if intent else None)  # fmt: skip
            if intent:
                log.info(
                    "semantic router score",
                    extra={
                        "query_id": t.query_id,
                        "route": intent.route,
                        "confidence": intent.confidence,
                        "margin": intent.margin,
                        "scores": intent.scores,
                    },
                )
        else:
            trace.skip("intent_classifier", "already decided" if t.raw is not None else "classifier not ready")
        # Deterministic planner (no model): a confident route + database values → plan. It must pass the same
        # resolver and grounding check as a model plan; anything uncertain goes on to the local model.
        intent = t.intent
        if intent and self.direct_builder:
            trace.start("fast_path")
            direct = self.direct_builder.build(
                question, mask, intent, self.index, t.today_d, has_previous=t.previous is not None
            )
            reason = direct.reason
            if direct.plan:
                try:
                    t.request_ir = request_ir_from_plan(direct.plan, mask.text)
                    _, direct_plan = compile_request_ir(
                        t.request_ir, mask.text, self.index.statuses, self.index.care_types
                    )
                    t.uses_previous = bool(direct_plan.pop("uses_previous", False))
                    check = resolve_plan(direct_plan, self.index, mask, question)
                    grounded = None if check.problem else self._ground(
                        check.plan, question, mask, t.scan, t.previous_filters if t.previous else None,
                        t.uses_previous, t.structure, today=t.today_d,
                    )
                except IRCompilationError as exc:
                    check = None
                    grounded = None
                    reason = f"ir_compile:{exc}"
                t.ir_status = "compiled" if grounded is not None else "rejected"
                if grounded is not None and grounded.ok:
                    t.raw, t.tier = direct_plan, "direct"
                elif grounded is not None and grounded.blocking:
                    # the question itself cannot be answered as asked (e.g. emergency contacts for many residents,
                    # an unresolvable "them"): no model can change that, so ask now
                    t.raw, t.tier = {"action": "clarify", "message": clarify_message(grounded)}, "direct"
                    reason = "blocking:" + "; ".join(grounded.blocking)
                else:
                    reason = (
                        f"resolve:{check.problem}"
                        if check is not None and check.problem
                        else "grounding:" + "; ".join(grounded.problems())
                        if grounded is not None
                        else reason
                    )
            if t.tier != "direct":
                t.fallback_reason = reason
            trace.record(
                "fast_path",
                ("answered" if t.raw.get("action") != "clarify" else "clarified") if t.tier == "direct" else "fallback_to_model",
                reason=None if t.tier == "direct" else reason_code(reason),
                chosen_by=direct.details.get("chosen_by"),
            )  # fmt: skip
            extra = {
                "query_id": t.query_id,
                "route": direct.details.get("route", intent.route),
                "confidence": direct.details.get("confidence", intent.confidence),
                "margin": direct.details.get("margin", intent.margin),
                "chosen_by": direct.details.get("chosen_by", "router"),
            }
            if t.tier == "direct":
                log.info("direct answer via MongoDB MCP (no language model)", extra={**extra, "action": t.raw["action"]})
            else:
                words = [w for w in direct.details.get("words", []) if w.islower()]  # never names
                log.info(
                    "direct answer not possible; asking language model",
                    extra={**extra, "reason": reason, **({"words": words} if words else {})},
                )
        elif not t.fallback_reason and t.raw is None:
            t.fallback_reason = "no_deterministic_plan"
        trace.skip("fast_path", "already decided" if t.raw is not None else "fast path not available")
        if t.raw is None and t.fallback_reason == "missing_or_across_fields":
            # "no caregiver OR no room": the plan format has no OR across fields and no model can change that,
            # so ask right away instead of spending model calls on a plan the validator must reject.
            t.raw, t.tier = {"action": "clarify", "message": OR_ACROSS_FIELDS_MESSAGE}, "direct"

    async def _plan_from_template(self, t: Turn) -> None:
        """Semantic plan template: a stored (not revoked) template found by meaning, every slot refilled from THIS
        question, then the same resolve_plan + check_plan as any plan. Similarity only nominates; any doubt → Qwen."""
        trace = t.trace
        if t.raw is None and self.semantic_cache is not None and not t.refers_back:

            async def template_fits(candidate: dict) -> str | None:
                out = resolve_plan(candidate, self.index, t.mask, t.question)
                if out.problem:
                    return f"resolve:{reason_code(out.problem)}"
                if t.mask.placeholders and not (out.plan.lookup and out.plan.lookup.residents):
                    # the question names a resident the template never looks up ("Is Hogan Jone on Sagar Dodia's care
                    # team?" is not "residents of Hogan Jone"): another question's plan, never this one's
                    return "grounding:resident_unused"
                checked = self._ground(out.plan, t.question, t.mask, t.scan, None, False, t.structure, today=t.today_d)
                if not checked.ok:  # counts only: the problem texts can quote names or values
                    return (f"grounding:missing={len(checked.missing)},invented={len(checked.invented)},"
                            f"blocking={len(checked.blocking)}")  # fmt: skip
                return None

            trace.start("semantic_cache")
            hit = await self.semantic_cache.lookup(t.template_view, t.template_compat, template_fits)
            rejected: dict[str, int] = {}
            for c in hit.candidates:
                if c["verdict"] != "passed":
                    key = c["verdict"].split(":")[0]
                    rejected[key] = rejected.get(key, 0) + 1
            trace.record(
                "semantic_cache", "hit" if hit.plan else "miss", method="bge-small + Atlas Vector Search",
                reason=hit.reason or None, template_id=hit.template_id,
                similarity=round(hit.similarity, 4) if hit.similarity is not None else None,
                best_similarity=max((c["similarity"] for c in hit.candidates), default=None),
                candidates=len(hit.candidates), rejected=rejected or None,
                embed_ms=hit.embed_ms, search_ms=hit.search_ms, check_ms=hit.validate_ms,
            )  # fmt: skip
            if hit.plan:
                t.raw, t.tier, t.template_id = hit.plan, "template", hit.template_id
                t.request_ir = request_ir_from_plan(t.raw, t.mask.text)
                t.ir_status = "template"
        else:
            trace.skip("semantic_cache", "already decided" if t.raw is not None
                       else "follow-up question" if t.refers_back else "semantic cache disabled")  # fmt: skip

    def _plan_from_failure_cache(self, t: Turn) -> None:
        if t.raw is None and (failed := self.failures.get(t.failure_key)):
            # same question, same conversation, same schema and model: the model already failed on it
            t.model_trace.append({"cached_failure": True, "problems": failed["problems"]})
            t.raw, t.tier = {"action": "clarify", "message": failed["message"]}, "cache"
            t.trace.record("failure_cache", "hit")
        elif t.raw is None:
            t.trace.record("failure_cache", "miss")
        else:
            t.trace.skip("failure_cache", "already decided")

    def _compile_direct(self, t: Turn) -> None:
        """A deterministic plan without a RequestIR yet (comparison/OR-across messages) goes through the compiler too."""
        if t.raw is not None and t.tier == "direct" and t.request_ir is None:
            try:
                t.request_ir = request_ir_from_plan(t.raw, t.mask.text)
                _, t.raw = compile_request_ir(t.request_ir, t.mask.text, self.index.statuses, self.index.care_types)
                t.uses_previous = bool(t.raw.pop("uses_previous", False))
                t.ir_status = "compiled"
            except IRCompilationError:
                t.request_ir = None
                t.ir_status = "rejected"
                t.raw = {"action": "clarify", "message": "I couldn't safely represent that request. Please rephrase it."}

    async def _plan_with_model(self, t: Turn) -> dict[str, Any] | None:
        """The local model writes a RequestIR when nothing earlier planned the question. A result when it stops here."""
        trace = t.trace
        if t.raw is not None:
            trace.skip("local_model", "already decided")
            return None
        if self.translator is None:
            trace.record("local_model", "not_configured")
            trace.finish("model_unavailable", tier="unavailable", model_calls=0)
            return self._unavailable(
                t.query_id,
                t.question,
                t.started,
                "This question needs the local query model, which is not configured on this server. Simpler "
                "questions still work, e.g. 'How many active residents are in memory care?'.",
                request_ir_status=t.ir_status,
            )
        t.brief = self._model_brief(t)
        trace.start("local_model")
        try:
            translation = await self.translator.translate(
                self._request(t.mask.text, t.today, t.previous_json, t.scan, brief=t.brief, timeout_s=t.budget_left(),
                              model_question=t.mask.for_model, collections=t.collections)
            )
        except TranslatorUnavailable as exc:
            self.stats.llm_errors += 1
            self._count_call(t.calls, str(exc))
            log.warning("local model unavailable: %s", exc)
            t.model_trace.append({"attempt": 1, "error": str(exc)})
            trace.record("local_model", "timeout" if str(exc) == "timeout" else "unavailable", error=str(exc),
                         model=getattr(self.translator, "model_name", None),
                         timeout_s=self.settings.llm_timeout_seconds)  # fmt: skip
            trace.finish("model_unavailable", tier="unavailable", model_calls=t.calls.succeeded, **t.calls.trace())
            return self._unavailable(
                t.query_id,
                t.question,
                t.started,
                "The query model is still starting up (this takes a few minutes after a restart). Please ask again "
                "shortly; simple questions are answered meanwhile."
                if str(exc) == "warming_up"
                else "I couldn't interpret that question right now. Please try again in a moment or rephrase it "
                "more simply.",
                model_trace=t.model_trace,
                fallback_reason=t.fallback_reason,
                calls=t.calls,
                request_ir_status=t.ir_status,
            )
        self._count_call(t.calls, None)
        t.request_ir = translation.request_ir
        t.usage, t.tier = translation.usage, "llm"
        self.stats.add(translation.usage)  # a retry below adds its own usage (_retry_once)
        failure = self._compile_model_ir(t, t.request_ir, attempt=1)
        if failure is not None and failure.retryable and self.translator is not None:
            # Recoverable: the validator says exactly what is wrong. One retry with that feedback (same budget and
            # identical-retry protections as every retry) before anything is shown to the user.
            await self._retry_once(t, _compile_hint(failure), failure.details, trigger=f"compile:{failure.code}")
        t.uses_previous = bool(t.raw.pop("uses_previous", False)) if isinstance(t.raw, dict) else False
        trace.record("local_model", "interpreted" if t.ir_status == "compiled" else "rejected",
                     model=getattr(self.translator, "model_name", None),
                     inference_ms=translation.usage.inference_ms, prompt_tokens=translation.usage.prompt_tokens,
                     completion_tokens=translation.usage.completion_tokens,
                     action=t.raw.get("action") if isinstance(t.raw, dict) else None)  # fmt: skip
        return None

    def _resolve(self, t: Turn):
        started = time.perf_counter()
        mask = t.mask
        if t.tier in ("llm", "cache") and mask.model_persons:  # the model wrote person_N for the names it was not shown
            mask = dataclasses.replace(mask, persons={**mask.persons, **mask.model_persons})
        if t.collection_followup and mask.inherited_persons:
            # a genuine follow-up of a collection question may name the previous turn's people (its masked request
            # carries them as person_K); never counted as people THIS question names
            mask = dataclasses.replace(mask, model_persons={**mask.inherited_persons, **mask.model_persons})
        out = resolve_plan(t.raw, self.index, mask, t.question)
        t.timing["resolve_ms"] += round((time.perf_counter() - started) * 1000)
        return out

    def _validate(self, t: Turn, plan: QueryPlan):
        started = time.perf_counter()
        unknown: list[tuple[str, str]] = []
        if plan.entity not in (None, "resident", "staff") and t.tier in ("llm", "cache"):
            # values on fields whose values the data records: written as recorded ("quarterly reviews" → "Quarterly
            # Review"); a value recorded nowhere would silently match nothing
            spec_name = next((n for n, c in collections().items() if c.entity == plan.entity), None)
            plan, unknown = canonical_recorded_values(plan, (t.collection_values or {}).get(spec_name) or {})
        # a model plan's display fields are judged by the model's own quotes (grounding._ground_display_fields);
        # deterministic and template plans keep the attribute-word check alone
        evidence = display_evidence(t.request_ir) if t.tier == "llm" and t.ir_status == "compiled" else None
        out = self._ground(
            # a follow-up the SERVER recognised (collection_followup) may keep the previous conditions, like one the
            # model marked uses_previous
            plan, t.question, t.mask, t.scan, t.previous_filters if t.previous else None,
            t.uses_previous or t.collection_followup, t.structure, display_evidence=evidence, today=t.today_d,
        )
        if out.display_proof and t.model_trace:
            t.model_trace[-1]["projectionGrounding"] = dict(out.display_proof)
        if plan.entity not in (None, "resident", "staff") and t.tier in ("llm", "cache"):
            # a value the data records and the question names ("care plan", "zoom", "dentist") must be used: dropping
            # it answers a broader question
            spec_name = next((n for n, c in collections().items() if c.entity == plan.entity), None)
            # every value the plan uses, on any field: a recorded value written inside one ("Hospital" in the address
            # "St Mary Hospital") is part of that value, not a separate condition
            all_used = [str(v) for f in plan.filters.model_dump().values() if isinstance(f, dict)
                        for b in ("include", "exclude", "all_of") for v in (f.get(b) or []) if isinstance(v, str)]
            for name, known in ((t.collection_values or {}).get(spec_name) or {}).items():
                cond = getattr(plan.filters, name, None)
                used = {str(v).casefold() for b in ("include", "exclude", "all_of") for v in (getattr(cond, b, None) or [])}
                if name in (plan.group_by or []):
                    continue
                label = (collections()[spec_name].fields[name].label or name).lower()
                for value in known or []:
                    inside = any(len(u) > len(str(value)) and _names_phrase(u, str(value)) for u in all_used)
                    if str(value).casefold() not in used and not inside and _names_phrase(t.mask.for_model, str(value)):
                        out.missing.append(f'{label} "{value}" (the question names it)')
        if t.collection_followup and plan.entity and (t.previous_plan or {}).get("entity") == plan.entity:
            # a follow-up continues the previous question: dropping one of its conditions answers a broader question
            spec_now = next((c for c in collections().values() if c.entity == plan.entity), None)
            for name in (t.previous_filters or {}):
                if getattr(plan.filters, name, None) is None and name not in (plan.group_by or []):
                    label = (spec_now.fields[name].label or name) if spec_now and name in spec_now.fields else name
                    out.missing.append(f"the earlier condition on {label.lower()} (this question continues the previous one)")
        if unknown or t.unknown_values:
            spec = collections()[spec_name] if unknown else None
            for name, value in unknown:  # the model retries with the recorded values in hand
                f = spec.fields[name]
                known = ", ".join(((t.collection_values or {}).get(spec_name) or {}).get(name) or [])
                out.invented.append(f'{(f.label or name).lower()} "{value}" (not a recorded {(f.label or name).lower()}; '
                                    f"recorded: {known}). Keep the question's words as a condition on the field that "
                                    "holds them")  # fmt: skip
            # a retry that drops the question's text instead of placing it answers a broader question: never
            used = json.dumps(plan.filters.model_dump(mode="json", exclude_none=True)).casefold()
            for text in t.unknown_values:
                if text.casefold() not in used:
                    out.blocking.append(f'"{text}" from the question is not used')
            t.unknown_values = list(dict.fromkeys([*t.unknown_values, *(v for _, v in unknown)]))
        t.timing["validate_ms"] += round((time.perf_counter() - started) * 1000)
        return out

    async def _retry_once(self, t: Turn, hint: str, feedback: list[str], trigger: str = "validation") -> bool:
        """One more model attempt with feedback (never more than one per question). True when a plan came back."""
        if t.retried:  # the one retry is already spent (compile, role or grounding feedback): never a second one
            t.model_trace.append({"retry_skipped": True, "reason": "retry already used"})
            return False
        t.retried = True
        t.retry_info.update(trigger=trigger, problem_count=len(feedback))
        self.stats.completeness_retries += 1
        # problem counts only: the problem texts can quote resident or staff names
        log.warning("model plan rejected; retrying", extra={"query_id": t.query_id, "problem_count": len(feedback)})
        started = time.perf_counter()
        left = t.budget_left()
        if left < RETRY_MIN_BUDGET_S:  # the request's budget is spent: a doomed retry would only load the CPU
            t.model_trace.append({"attempt": 2, "error": "deadline", "feedback": feedback})
            t.retry_info.update(error="deadline", skipped=True)
            log.info("retry skipped: request budget spent", extra={"query_id": t.query_id, "left_s": round(left, 2)})
            return False
        try:
            retry_ir = (
                json.dumps(t.request_ir, sort_keys=True, separators=(",", ":")) if isinstance(t.request_ir, dict) else None
            )
            retry = await self.translator.translate(
                self._request(
                    t.mask.text,
                    t.today,
                    t.previous_json,
                    t.scan,
                    hint=t.mask.hide_names(hint),
                    brief=t.brief,
                    model_question=t.mask.for_model, collections=t.collections,
                    retry_ir_json=retry_ir,
                    timeout_s=left,
                )
            )
        except TranslatorUnavailable as exc:
            self.stats.llm_errors += 1
            self._count_call(t.calls, str(exc))
            t.model_trace.append({"attempt": 2, "error": str(exc), "feedback": feedback})
            t.retry_info["error"] = str(exc)
            t.timing["retry_ms"] += round((time.perf_counter() - started) * 1000)
            return False
        t.timing["retry_ms"] += round((time.perf_counter() - started) * 1000)
        self._count_call(t.calls, None)
        retry_ir_value = retry.request_ir
        failure = self._compile_model_ir(t, retry_ir_value, attempt=2, feedback=feedback)
        if t.model_trace and _normalised_plan(retry_ir_value) == _normalised_plan(t.model_trace[0].get("requestIR")):
            t.model_trace[-1]["identical_to_previous"] = True
            t.retry_info["identical_plan"] = True
            log.info("retry produced the same RequestIR", extra={"query_id": t.query_id})
        if failure is not None:
            t.retry_info["compile_error"] = failure.code
        self.stats.add(retry.usage)
        t.usage = t.usage + retry.usage
        if t.ir_status != "compiled":  # compiled: _compile_model_ir already stored the normalised IR
            t.request_ir = retry_ir_value
        t.uses_previous = bool(t.raw.pop("uses_previous", False)) if isinstance(t.raw, dict) else False
        return True

    async def _resolve_and_validate(self, t: Turn):
        """Resolve exact database values, run the grounding check, retry the model once when its mistake is fixable.
        Returns (resolve outcome, final plan, grounding result or None, grounding problems)."""
        trace = t.trace
        outcome = self._resolve(t)
        # A resident used as a caregiver/facility/room is a planning error a model can correct (the resident exists;
        # "couldn't find" would be wrong): one retry with that feedback.
        if outcome.problem and outcome.problem.startswith(("role:", "invented:", "unused:")) and t.tier == "llm" and outcome.hint:
            trigger = {"role:": "wrong_role", "invented:": "invented_reference", "unused:": "unused_person"}[
                outcome.problem.split(":")[0] + ":"
            ]
            if await self._retry_once(t, outcome.hint, [outcome.problem], trigger=trigger):
                outcome = self._resolve(t)
            if outcome.problem and outcome.problem.startswith(("role:", "invented:", "unused:")) and t.retried:
                # the model failed again on its one retry: the same question in the same context must not cost model
                # calls again (like a grounding failure below)
                self.failures.set(t.failure_key, {"problems": [outcome.problem], "message": outcome.plan.message})
        plan = outcome.plan
        grounding_problems: list[str] = []
        g = None
        if not outcome.problem:
            g = self._validate(t, plan)
            # Model plan failed the grounding check: retry once with the problems as feedback — but only when the
            # problems are ones a model can correct (a dropped or invented condition/field). Blocking problems
            # (unsupported structure, conversation context, schema/policy limits) go straight to the user.
            if not g.ok and t.tier == "llm" and not g.correctable:
                t.model_trace.append({"retry_skipped": True, "reason": g.blocking})
                log.info("model plan failed with a non-correctable problem; not retrying", extra={"query_id": t.query_id})
            if not g.ok and t.tier == "llm" and g.correctable and not t.retried:
                if await self._retry_once(t, g.hint(), g.problems()):
                    outcome = self._resolve(t)
                    plan = outcome.plan
                    if not outcome.problem:
                        g = self._validate(t, plan)
            if not outcome.problem:
                if g.ok:
                    plan = g.plan
                    if g.fixes:
                        log.info("plan canonicalised", extra={"query_id": t.query_id, "fixes": g.fixes})
                else:
                    grounding_problems = g.problems()
                    plan = QueryPlan(action="clarify", message=clarify_message(g))
                    if t.tier == "llm":  # remember: the same question in the same context must not cost model calls again
                        self.failures.set(t.failure_key, {"problems": grounding_problems, "message": plan.message})

        # What the user reads is always written by the backend, never by the model:
        #   • a comparison question gets the "not supported yet" explanation, whatever stopped it;
        #   • a model that answered "clarify"/"unsupported" by itself gets a fixed request to rephrase (its own wording
        #     can be wrong — "not a valid resident" for a resident that exists twice — or leak placeholders).
        if t.structure.is_comparison and not plan.is_data_query:
            kind = "reference" if t.structure.references else "cross_record"
            plan = QueryPlan(action="clarify", message=self.structure.messages[kind])
            t.fallback_reason = t.fallback_reason or f"unsupported:comparison:{kind}"
        elif (
            t.tier in ("llm", "cache")
            and not outcome.problem
            and not grounding_problems
            and plan.action in ("clarify", "unsupported")
        ):
            off_topic = self._off_topic(t)
            t.model_trace.append({"model_message_replaced": True, "action": plan.action, "off_topic": off_topic})
            if t.mask.unresolved_names and not t.collections:
                # the question names someone the caller cannot see: that is why nothing could be answered
                plan = QueryPlan(action="clarify", message=not_found_message(t.mask.unresolved_names, self._subject(t)))
            elif off_topic:
                # not a care question at all: say what the assistant is for (never "ask without that part")
                plan = QueryPlan(action="clarify", message=GATE_MESSAGE)
            else:
                failure = t.compile_failure
                quote = (t.request_ir or {}).get("action_evidence") if isinstance(t.request_ir, dict) else None
                if failure is None and plan.action == "unsupported" and t.tier == "llm" and isinstance(quote, str) and quote.strip():
                    # a care question asking for something the records lack, declined without listing it: the action
                    # quote (compiler-checked to be the user's own words) names it — "can't answer <their words>"
                    failure = {"code": "declared_unsupported", "quotes": [quote.strip()]}
                plan = QueryPlan(action="clarify", message=compile_failure_message(failure, t.mask, self._subject(t)))

        trace.record("resolve_values", "ok" if not outcome.problem else "clarify", duration_ms=t.timing["resolve_ms"],
                     problem=reason_code(outcome.problem), action=plan.action)  # fmt: skip
        if g is None:
            trace.skip("validate_plan", "values did not resolve")
        else:
            trace.record("validate_plan", "passed" if g.ok else "rejected", duration_ms=t.timing["validate_ms"],
                         missing=len(g.missing) or None, invented=len(g.invented) or None,
                         blocking=len(g.blocking) or None, fixes=len(g.fixes) or None)  # fmt: skip
        if t.retried:
            trace.record("model_retry", "retried", duration_ms=t.timing["retry_ms"], **t.retry_info)
        elif g is not None and not g.ok and t.tier == "llm" and not g.correctable:
            trace.record("model_retry", "skipped", reason="not correctable by a model")
        else:
            trace.skip("model_retry", "not needed")
        if outcome.problem:
            log.info("plan resolution: %s", outcome.problem)
        return outcome, plan, g, grounding_problems

    def _off_topic(self, t: Turn) -> bool:
        """After the model declined: is the question outside the care domain altogether (not a care question asking for
        something the records lack)? Existing classifiers only, no question lists:
          • care-domain evidence in the question → a care question: a named person, a reference to the previous turn,
            a registered field phrase (attribute words), a registered collection word, an entity noun, a staff word;
          • otherwise the topic gate's embedding verdict, when it ran: closer to its off-topic examples → off-topic
            (the gate blocks only when CLEARLY closer; here the model's decline is the second signal);
          • no gate and no care-domain evidence → off-topic."""
        m = t.mask
        # a pronoun points back only when there is an earlier turn ("will it rain" opens no conversation)
        refers_to_earlier_turn = t.refers_back and t.previous is not None
        if (m.placeholders or getattr(m, "persons", None) or getattr(m, "model_persons", None)
                or getattr(m, "family", None) or refers_to_earlier_turn):  # fmt: skip
            return False
        text = m.text
        if any(attr is not None for attr, _, _ in self.projection_detector.attributed_spans(text)):
            return False
        if collections_named(text):
            return False
        words = set(re.findall(r"[a-z]+", text.lower()))
        if words & self.reference_resolver.entity_nouns:
            return False
        cfg = staff_config()
        if cfg is not None and cfg.cue_in(text):
            return False
        verdict = t.topic
        if verdict is not None:
            return verdict.off_topic_score > verdict.resident_score
        return True

    def _count_call(self, calls: ModelCalls, error: str | None) -> None:
        calls.record(error)
        self.stats.model_calls_attempted += 1
        if self._external:
            self.stats.external_llm_calls += 1
        if error == "timeout":
            self.stats.model_calls_timed_out += 1

    def _compile_model_ir(
        self, t: Turn, ir: Any, attempt: int, feedback: list[str] | None = None
    ) -> IRCompilationError | None:
        """Normalise (meaning-preserving rewrites only), then compile one model RequestIR with the strict validator.

        Success: t.raw / t.request_ir / t.ir_status = "compiled", t.compile_failure cleared. Failure: t.raw becomes a
        clarification, t.compile_failure keeps the exact error, and the trace records code, details and capability.
        """
        normalized, rewrites = normalize_request_ir(ir) if isinstance(ir, dict) else (ir, [])
        try:
            # evidence is quoted from what the model read (staff names there are person_N)
            source = t.mask.for_model
            follow_up = t.previous is not None and (t.refers_back or t.collection_followup or normalized.get("uses_previous"))
            if follow_up and t.previous_question:
                # a follow-up's inherited conditions quote the PREVIOUS question's words ("active", "skilled nursing")
                source = f"{source}\n{t.previous_question}"
            _, plan = compile_request_ir(normalized, source, self.index.statuses, self.index.care_types)
        except IRCompilationError as exc:
            self._trace_model(t.query_id, t.model_trace, attempt, ir, t.mask, feedback=feedback,
                              error="unexecutable RequestIR")  # fmt: skip
            t.model_trace[-1]["compileError"] = {
                "code": exc.code, "details": exc.details, "retryable": exc.retryable, "capability": exc.capability,
            }  # fmt: skip
            if rewrites:
                t.model_trace[-1]["normalized"] = rewrites
            t.compile_failure = {"code": exc.code, "details": exc.details, "capability": exc.capability,
                                 "quotes": exc.quotes, "retryable": exc.retryable}  # fmt: skip
            t.raw = {"action": "clarify", "message": "I couldn't safely represent every part of that request."}
            t.ir_status = "rejected"
            log.info("model RequestIR rejected", extra={"query_id": t.query_id, "attempt": attempt,
                                                         "code": exc.code, "retryable": exc.retryable})  # fmt: skip
            return exc
        self._trace_model(t.query_id, t.model_trace, attempt, ir, t.mask, feedback=feedback, compiled_plan=plan)
        if rewrites:
            t.model_trace[-1]["normalized"] = rewrites
        t.raw, t.request_ir, t.ir_status, t.compile_failure = plan, normalized, "compiled", None
        return None

    def _trace_model(
        self, query_id: str, trace: list[dict], attempt: int, raw: Any, mask,
        feedback: list[str] | None = None, compiled_plan: dict | None = None, error: str | None = None,
    ) -> None:
        """Record the model's RequestIR and, when possible, its deterministic QueryPlan compilation.

        Resident references are redacted from server logs; the structured trace retains the masked model output.
        """
        entry: dict[str, Any] = {"attempt": attempt, "requestIR": copy.deepcopy(raw)}
        if compiled_plan is not None:
            entry["plan"] = copy.deepcopy(compiled_plan)
        if error:
            entry["error"] = error
        if feedback:
            entry["feedback"] = feedback  # the problems the retry was asked to fix
        trace.append(entry)
        log.info(
            "local model RequestIR generated",
            extra={
                "query_id": query_id,
                "attempt": attempt,
                "request_ir": _redact_for_log(raw),
                "compiled": compiled_plan is not None,
                **({"feedback_count": len(feedback)} if feedback else {}),
            },
        )

    def _ground(
        self, plan: QueryPlan, question: str, mask, scan: DateScan, previous_filters: dict | None, uses_previous=False,
        structure=None, display_evidence: dict[str, list[str]] | None = None, today=None,
    ):
        compiled = plan.model_dump(mode="json", exclude_none=True)
        result = check_plan(
            plan, question, mask, self.index, scan, self.date_anchors, previous_filters, uses_previous,
            missing_detector=self.missing_detector, reference_resolver=self.reference_resolver,
            projection_detector=self.projection_detector, structure=structure, display_evidence=display_evidence,
            today=today,
        )
        if result.dropped_display or result.canonical_dates:  # grounding's only deterministic changes (no model call)
            expected = apply_deterministic_fixes(plan.model_copy(deep=True), result)
            compiled = expected.model_dump(mode="json", exclude_none=True)
        if result.plan.model_dump(mode="json", exclude_none=True) != compiled:
            result.blocking.append("backend validation would change the compiled RequestIR plan")
        return result
