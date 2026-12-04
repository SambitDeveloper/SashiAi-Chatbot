"""The API response of one question, and the finished answers for questions that stop before any data is read
(off-topic, refused by policy, not supported for the caller's tools, access denied, model unavailable).
A mixin of QueryService (engine/service.py)."""

import logging
import time
from datetime import UTC, datetime
from typing import Any

from app.auth.guard import AccessDenied, current_principal
from app.auth.policy import access_policy
from app.engine.describe import GROUP_LABELS, describe_plan
from app.engine.messages import GATE_MESSAGE
from app.engine.responder import HELP_OPTIONS
from app.engine.steps import PIPELINE_LOGGER
from app.engine.turn import ModelCalls, Turn
from app.llm.translator import ModelUsage
from app.schema.plan import QueryPlan
from app.schema.registry import collection_of

log = logging.getLogger(PIPELINE_LOGGER)  # the whole question pipeline logs under one name (steps.py)


_CATEGORY = {
    "count": "RESIDENT_COUNT",
    "list": "RESIDENT_LIST",
    "breakdown": "RESIDENT_BREAKDOWN",
    "aggregate": "RESIDENT_AGGREGATE",
    "lookup": "RESIDENT_LOOKUP",
    "help": "HELP",
    "clarify": "AMBIGUOUS_QUERY",
    "unsupported": "OUT_OF_POLICY",
}


# staff plans (plan.entity == "staff") are labelled as staff questions
_STAFF_CATEGORY = {"count": "STAFF_COUNT", "list": "STAFF_LIST", "breakdown": "STAFF_BREAKDOWN", "lookup": "STAFF_LOOKUP"}


class ResultShaping:
    """Builds response dicts and counts them in the service's stats."""

    def _result(
        self, query_id, question, plan: QueryPlan, matched, total, response, tier, usage: ModelUsage, latency,
        model_trace: list[dict] | None = None, fallback_reason: str | None = None, calls: ModelCalls | None = None,
        request_ir_status: str = "not_run", validation_result: str = "not_run",
        response_generation: str = "template", subject: str | None = None,
    ) -> dict[str, Any]:
        """`subject`: who the question is about when the plan does not say (a clarification about staff / a person)."""
        calls = calls or ModelCalls()
        staff = plan.entity == "staff" or subject == "staff"
        interpretation = describe_plan(plan, lambda i: self.index.display_by_id.get(i, i))
        plan_json = plan.model_dump(mode="json", exclude_none=True)
        is_data = plan.is_data_query
        principal = current_principal()
        staff_options = getattr(self.repo, "staff_suggestions", None)
        options = response.get("clarificationOptions") or []
        if principal.kind == "staff" and staff_options and options and all(o in HELP_OPTIONS for o in options):
            # the general suggestions ("… by care type") may need data a staff member's tools do not provide
            response = {**response, "clarificationOptions": staff_options[: len(options)]}
        if principal.kind == "staff" and is_data and plan.entity in (None, "resident") and response.get("summaryText"):
            # R4: a staff member's resident answers cover their assigned residents only — said so, never "the census"
            response = {**response, "summaryText": response["summaryText"].replace(" in the census", "").rstrip()
                        + " " + access_policy().message("scoped_note")}  # fmt: skip
        # a registry collection read straight from the Care App: its category (resident_schema.yaml) and what ran
        spec = collection_of(plan.entity) if plan.entity not in (None, "resident", "staff") else None
        sourced_category = spec.category if spec else None
        tool_name = ("care_app.query_staff" if plan.entity == "staff" else "care_app.query_residents") if spec is None else (
            f"snf_mcp.run_query:{spec.source['collection']}" if principal.kind != "staff"
            else f"snf_mcp.{(getattr(self.repo, 'staff_tool_for', lambda _n: None)(spec.name) or 'not_supported')}")
        return {
            # who asked (app/auth): every answer says whose view of the data it is
            "caller": {"role": principal.kind, "name": principal.name or None, "facilityId": principal.facility_id,
                       "residentScope": "assigned" if principal.assignment() is not None else "all"},  # fmt: skip
            "queryId": query_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "userQuery": question,
            "tier": tier,
            "interpretation": interpretation,
            # Local model accounting: tokens are processed on this server (no per-token cost, no external call).
            "tokensConsumed": usage.total,
            "tokenUsage": {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
            "modelCalls": usage.calls,  # completed calls; attempts and timeouts are counted separately below
            **calls.api(),
            "model": getattr(self.translator, "model_name", None) if usage.calls or calls.attempted else None,
            "externalLlmCalls": calls.attempted if self._external else 0,
            # Why the deterministic planner did not answer (empty when it did), and every plan the local model
            # generated for this question, as generated (attempt 2 = the retry, with the feedback it was given).
            "fallbackReason": fallback_reason or None,
            "modelPlans": model_trace or [],
            "failureAttribution": {
                "model": (
                    "timeout" if calls.timed_out else "failed" if calls.failed else
                    "interpreted" if calls.succeeded else "not_used"
                ),
                "requestIR": request_ir_status,
                "validation": validation_result,
                "execution": "completed" if is_data else "not_run",
                "responseGeneration": response_generation,
            },
            "tokensSaved": 0,
            "pipelineLatencyMs": latency,
            "policy": {
                "passed": plan.action != "unsupported",
                "policyCategory": "OUT_OF_SCOPE" if plan.action == "unsupported" else (
                    f"{sourced_category}_INTENT" if sourced_category else "STAFF_INTENT" if staff else "RESIDENT_INTENT"),
                "violationReason": plan.message if plan.action == "unsupported" else None,
            },
            "intent": {
                "category": (f"{sourced_category}_QUERY" if sourced_category and is_data else None)
                or (_STAFF_CATEGORY.get(plan.action) if plan.entity == "staff" else None) or _CATEGORY[plan.action],
                "confidence": 1.0 if tier in ("cache", "direct", "template") else 0.9,
                "matchedPattern": " · ".join(interpretation) or plan.action,
                "parameters": plan_json,
                # Deterministic = resolved with no generative model: a direct planner answer or a cached plan.
                "isDeterministic": tier in ("cache", "direct", "template"),
                "tokensConsumed": usage.total,
            },
            "mcpCall": {
                "jsonrpc": "2.0",
                "id": query_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": plan_json},
            }
            if is_data
            else None,
            "mcpResponse": {
                "jsonrpc": "2.0",
                "id": query_id,
                "result": {
                    "tool": tool_name,
                    "data": {"matched": matched, "total": total},
                    "totalMatched": matched,
                    "filtersApplied": plan_json.get("filters", {}),
                    "executionTimeMs": latency,
                },
            }
            if is_data
            else None,
            "response": {**response, "isLlmInterpreted": tier == "llm"},
        }

    def _access_denied(self, t: "Turn", denied: AccessDenied | None, message: str | None = None) -> dict[str, Any]:
        """A refusal that names what is missing, never the data. Audited (no names, no rows)."""
        principal = current_principal()
        message = message or denied.message
        layer = denied.layer if denied is not None else "scope"
        calls = t.calls.attempted if getattr(t, "calls", None) is not None else 0
        log.info("authorization decision", extra={
            "query_id": t.query_id, "decision": "deny", "layer": layer, "principal_kind": principal.kind,
            "principal_id": principal.id, "facility_id": principal.facility_id, "policy_version": principal.policy_version(),
            "capability": denied.capability if denied is not None else None, "gate_miss": layer == "plan" and calls > 0,
        })  # fmt: skip
        t.trace.finish("refused", tier="auth", model_calls=calls)
        self.stats.queries += 1
        self.stats.by_tier["auth"] += 1
        plan = QueryPlan(action="unsupported", message=message)
        response = {"headline": "Not available", "summaryText": message, "count": 0, "isAccessDenied": True}
        latency = round((time.perf_counter() - t.started) * 1000)
        usage = getattr(t, "usage", None) or ModelUsage()
        result = self._result(t.query_id, t.question, plan, 0, 0, response, "auth", usage, latency)
        result["policy"] = {"passed": False, "policyCategory": "ACCESS_DENIED", "violationReason": message}
        result["authorization"] = {"decision": "deny", "layer": layer,
                                   "capability": denied.capability if denied is not None else None}  # fmt: skip
        return result

    def _reference_unresolved(
        self, query_id: str, question: str, trace, message: str, options: list[dict[str, str]],
        reason: str = "back_reference",
    ) -> dict[str, Any]:
        """A back-reference ("her", "that resident") the stored conversation cannot settle: several fit, none fits, or
        memory is unavailable. The user is asked who they mean; nothing ran (no model call, no data read)."""
        self.stats.queries += 1
        self.stats.by_tier["direct"] += 1
        plan = QueryPlan(action="clarify", message=message)
        response = {"headline": "Who do you mean?", "summaryText": message, "count": 0, "needsClarification": True,
                    **({"clarificationOptions": options} if options else {})}  # fmt: skip
        trace.finish("clarified", tier="direct", model_calls=0, reason=reason)
        latency = round((time.perf_counter() - trace.started) * 1000)
        return self._result(query_id, question, plan, 0, 0, response, "direct", ModelUsage(), latency,
                            validation_result="not_run", subject="person")  # fmt: skip

    def _gated(self, query_id: str, question: str, started: float) -> dict[str, Any]:
        self.stats.queries += 1
        self.stats.by_tier["gate"] += 1
        plan = QueryPlan(action="unsupported", message=GATE_MESSAGE)
        response = {
            "headline": "Not available",
            "summaryText": GATE_MESSAGE,
            "count": 0,
            "isPolicyViolation": True,
            "clarificationOptions": HELP_OPTIONS[:3],
        }
        latency = round((time.perf_counter() - started) * 1000)
        log.info("query filtered locally", extra={"query_id": query_id, "tier": "gate", "latency_ms": latency})
        return self._result(query_id, question, plan, 0, 0, response, "gate", ModelUsage(), latency)

    def _out_of_scope(self, query_id: str, question: str, started: float, terms: list[str]) -> dict[str, Any]:
        message = (
            f"Resident records here don't include {terms[0]} information. I can help with resident counts, status, "
            "care type, facility, room, caregiver, age and admission or discharge dates."
        )
        return self._not_available(query_id, question, started, message)

    def _not_supported(self, query_id: str, question: str, started: float, fields: tuple[str, ...]) -> dict[str, Any]:
        """The caller is allowed to ask this, but the tools their role uses cannot provide it (NotSupported): a data
        limitation, labelled NOT_SUPPORTED and never as a policy violation or an authorization denial."""
        labels = [GROUP_LABELS.get(f, f.replace("_", " ").title()) for f in fields]
        what = (" and ".join(labels) + " data isn't") if labels else "That isn't"
        message = f"{what} available to the assistant for your role yet: the Care App doesn't provide it."
        result = self._not_available(query_id, question, started, message)
        result["response"] = {**result["response"], "headline": "Not supported yet", "isPolicyViolation": False,
                              "isNotSupported": True}  # fmt: skip
        result["policy"] = {"passed": True, "policyCategory": "NOT_SUPPORTED", "violationReason": None}
        result["intent"] = {**result["intent"], "category": "NOT_SUPPORTED"}
        return result

    def _not_available(self, query_id: str, question: str, started: float, message: str) -> dict[str, Any]:
        self.stats.queries += 1
        self.stats.by_tier["gate"] += 1
        plan = QueryPlan(action="unsupported", message=message)
        response = {
            "headline": "Not available",
            "summaryText": message,
            "count": 0,
            "isPolicyViolation": True,
            "clarificationOptions": HELP_OPTIONS[:3],
        }
        latency = round((time.perf_counter() - started) * 1000)
        log.info("query refused by policy", extra={"query_id": query_id, "tier": "gate", "latency_ms": latency})
        return self._result(query_id, question, plan, 0, 0, response, "gate", ModelUsage(), latency)

    def _unavailable(
        self, query_id: str, question: str, started: float, message: str,
        model_trace: list[dict] | None = None, fallback_reason: str | None = None, calls: ModelCalls | None = None,
        request_ir_status: str = "not_run",
    ) -> dict[str, Any]:
        self.stats.queries += 1
        self.stats.by_tier["unavailable"] += 1
        plan = QueryPlan(action="clarify", message=message)
        response = {"headline": "Assistant unavailable", "summaryText": message, "count": 0, "needsClarification": True}
        latency = round((time.perf_counter() - started) * 1000)
        return self._result(
            query_id, question, plan, 0, 0, response, "unavailable", ModelUsage(), latency,
            model_trace=model_trace, fallback_reason=fallback_reason, calls=calls,
            request_ir_status=request_ir_status,
            validation_result="not_run",
        )
