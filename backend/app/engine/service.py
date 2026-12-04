"""Query service: question → mask → RequestIR → QueryPlan compiler → shared validation → data source → answer.

Order of planners: the deterministic planner (no model), then a stored semantic plan template (engine/
semantic_cache.py: found by meaning, every slot refilled from THIS question, then the same validator), then the
configured model (LLM_PROVIDER: local Qwen or Bedrock) only when neither can safely interpret the question. Model IR and
deterministic plans use the same compiler, resolver (exact database values), Pydantic validation and grounding check
(engine/grounding.py) before the read-only executor runs.

QueryService owns all state and runs the pipeline (steps 01-19, engine/steps.py). Its stages live in their own modules:
  engine/planning.py      steps 07-15: fast path, plan template, failure cache, model, resolve, validate, retry
  engine/model_input.py   what the model is given (schema context, relation sections, analysis brief)
  engine/fast_answers.py  questions about one named person, and registry collections, without any model
  engine/results.py       the response dict, and the answers for questions that stop early (refusals, unavailable)
  engine/turn.py          what one question carries through the stages (Turn), and the counters (Stats, ModelCalls)
  engine/messages.py      the backend's own wording for every non-data answer
"""

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
import secrets
import time
from contextvars import ContextVar
from datetime import date
from typing import Any

import yaml

from app.auth.gate import check_question
from app.auth.guard import AccessDenied, current_principal, require, use_principal
from app.auth.policy import access_policy
from app.auth.principal import SYSTEM, Principal
from app.core.config import Settings
from app.core.stores import TTLCache
from app.data.repository import (
    CallerRefused,
    DataUnavailable,
    NotSupported,
    ResidentRepository,
    SessionExpired,
    SourceUnreachable,
)
from app.domain.caller import CallerContext, use_caller
from app.domain.relations import family_relation, plan_uses_family
from app.domain.scope import assignment_scope, facility_scope
from app.domain.staff import staff_config
from app.engine.executor import execute
from app.engine.fast_answers import FastAnswers
from app.engine.grounding import out_of_scope_terms, scan_question
from app.engine.messages import NOT_SUPPORTED_MESSAGE, not_found_message
from app.engine.model_input import ModelInput
from app.engine.phraser import ResponsePhraser
from app.engine.planning import PlanningStages
from app.engine.responder import build_response
from app.engine.results import ResultShaping
from app.engine.semantic_cache import Compatibility, QuestionView, SemanticPlanCache
from app.engine.steps import StepTrace, reason_code
from app.engine.turn import Stats, Turn, TurnRecord
from app.llm.translator import QueryTranslator
from app.nlu import placeholders as ph
from app.nlu.direct_query import DirectQueryBuilder
from app.nlu.intent_router import DEFAULT_ROUTES_FILE, SemanticIntentRouter
from app.nlu.missing_values import MissingValueDetector
from app.nlu.person_question import PersonQuestionParser
from app.nlu.projection import ProjectionDetector
from app.nlu.references import ReferenceResolver
from app.nlu.structure import StructureAnalyzer
from app.nlu.topic_gate import TopicGate
from app.nlu.vocabulary import EntityIndex, MaskResult
from app.schema import RESIDENT_SCHEMA_FILE
from app.schema.plan import STAFF_RELATION_FIELDS, QueryPlan
from app.schema.registry import collections, collections_named

log = logging.getLogger(__name__)

_RESIDENT_ID = re.compile(r"\bRES[-_ ]?\d{3,6}\b", re.IGNORECASE)
_REQUEST_INDEX: "ContextVar[EntityIndex | None]" = ContextVar("request_index", default=None)
# the Turn of the question being handled in this task: read only to report what a stopped question had used
_ACTIVE_TURN: "ContextVar[Turn | None]" = ContextVar("active_turn", default=None)
_REQUEST_IR_VERSION = "request-ir-v3"
# What a stored plan template's meaning depends on besides the vocabulary: the plan model and the resident view mapping.
# Any change here makes every stored template incompatible (semantic_cache.Compatibility).
_SCHEMA_HASH = hashlib.sha256(
    (json.dumps(QueryPlan.model_json_schema(), sort_keys=True) + RESIDENT_SCHEMA_FILE.read_text(encoding="utf-8")).encode()
).hexdigest()[:16]


def _cache_key(today: str, masked_question: str, previous_json: str | None, context: str = "") -> str:
    """`context`: vocabulary/schema version, data scope and model identity — when any changes, nothing is reused."""
    normalised = " ".join(masked_question.lower().split())
    return hashlib.sha256(f"{today}\n{normalised}\n{previous_json or ''}\n{context}".encode()).hexdigest()


def _bindings(mask: Any) -> str:
    """Who every placeholder of a masked question stands for (a hash, no names). "What room is resident_1 in?" reads
    the same for every resident: a failure remembered for one must never be replayed for another (failure cache)."""
    people = {
        "residents": {k: sorted(v) for k, v in (getattr(mask, "placeholders", {}) or {}).items()},
        **{kind: {k: json.dumps(v, sort_keys=True, default=str) for k, v in (getattr(mask, kind, {}) or {}).items()}
           for kind in ("family", "persons", "model_persons", "inherited_persons")},
    }  # fmt: skip
    return hashlib.sha256(json.dumps(people, sort_keys=True).encode()).hexdigest()[:16]


def _limit_mask(mask: MaskResult, visible: set[str]) -> None:
    """Keep only candidates the caller may see: residents by id, family members by their resident's id (staff names
    are not resident data; the plan check decides whether staff may be asked about)."""

    def rid(c) -> str:
        return str(c if isinstance(c, str) else (c.get("residentId") or c.get("id") or "")).upper()

    mask.placeholders = {k: [i for i in v if str(i).upper() in visible] for k, v in mask.placeholders.items()}
    mask.family = {k: [c for c in v if rid(c) in visible] for k, v in mask.family.items()}
    for named in (mask.persons, mask.model_persons):
        for cands in named.values():
            for kind in ("residents", "family"):
                if cands.get(kind):
                    cands[kind] = [c for c in cands[kind] if rid(c) in visible]


def _session_cache_key(session_id: str, context: str) -> str:
    """Bind caller-selected conversation IDs to this service's configured data scope."""
    return hashlib.sha256(f"{context}\n{session_id}".encode()).hexdigest()


class QueryService(PlanningStages, ModelInput, FastAnswers, ResultShaping):
    """Answers one question at a time (`handle`). The stage mixins hold no state of their own: every attribute they
    use is set here, in __init__."""

    def __init__(
        self,
        repo: ResidentRepository,
        translator: QueryTranslator | None,
        settings: Settings,
        gate: TopicGate | None = None,
        intent_router: SemanticIntentRouter | None = None,
        semantic_cache: SemanticPlanCache | None = None,
    ):
        self.repo = repo
        self.semantic_cache = semantic_cache
        self.translator = translator
        # Off-server model (LLM_PROVIDER=bedrock)? Drives externalLlmCalls and the planner/response labels only.
        self._external = bool(getattr(translator, "external", False))
        self._model_label = "bedrock_gemma" if self._external else "local_qwen"
        self.settings = settings
        self.gate = gate
        self.intent_router = intent_router
        # Optional: the local model rewrites the template summary (fact-checked; template kept on any miss).
        self.phraser = (
            ResponsePhraser(translator, settings.llm_phrasing_timeout_seconds, settings.llm_phrasing_max_tokens)
            if translator is not None and settings.llm_response_phrasing
            else None
        )
        self.direct_builder = (
            DirectQueryBuilder(intent_router.config)
            if intent_router is not None and settings.direct_answers_enabled
            else None
        )
        routes = intent_router.config if intent_router is not None else _load_routes(settings)
        self.routes = routes
        direct = routes.get("direct") or {}
        self.person_questions = PersonQuestionParser(direct.get("person_questions"), direct.get("lookup_attributes"))
        # Question structure (subjects, references, comparisons): shared by the pre-check below and the validator.
        self.structure = StructureAnalyzer(routes)
        # Stage 1: comparisons with another resident (or among residents) are not supported yet. They are answered
        # with a clear message before any planner runs, so they never cost a model call and never execute.
        self.precheck_comparisons = True
        direct_cfg = routes.get("direct", {})
        self.default_number_field = direct_cfg.get("default_number_field")
        self.lookup_attribute_words = direct_cfg.get("lookup_attributes", {})
        # Date-field anchor words, shared by the deterministic planner and the grounding check (one source of truth).
        self.missing_detector = MissingValueDetector(routes)
        self.reference_resolver = ReferenceResolver(routes)
        self.projection_detector = ProjectionDetector(routes)
        self.date_anchors: dict[str, list[str]] = {
            f: [str(w).lower() for w in words] for f, words in (direct_cfg.get("date_fields") or {}).items()
        }
        # Questions whose model plan failed validation: asking the same thing in the same context again costs no
        # model calls. Keyed by an exact fingerprint (incl. conversation context, schema/vocabulary version, data scope,
        # model identity), with the conversation lifetime. (The exact-fingerprint SUCCESSFUL-plan cache was replaced by
        # the semantic template cache on 2026-11-18; this failure cache is a different mechanism and stays.)
        self.failures = TTLCache(settings.cache_max_entries, settings.session_ttl_seconds)
        self.vocab_version = ""
        self.sessions = TTLCache(settings.session_max_entries, settings.session_ttl_seconds)
        self.stats = Stats()
        self.index: EntityIndex | None = None
        # a restricted caller's own view of the names (only the residents they may see), rebuilt at most every
        # principal.cache_ttl_seconds (app/auth/access_policy.yaml)
        self._caller_indexes = TTLCache(256, float(access_policy().setting("cache_ttl_seconds", 60)))
        self._refresh_task: asyncio.Task | None = None

    @property
    def index(self) -> EntityIndex | None:
        """The names this request may resolve against: the caller's own view when restricted (app/auth), else all."""
        return _REQUEST_INDEX.get() or self._index

    @index.setter
    def index(self, value: EntityIndex | None) -> None:
        self._index = value

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.refresh_vocabulary()
        self._refresh_task = asyncio.create_task(self._refresh_loop())

    async def stop(self) -> None:
        if self._refresh_task:
            self._refresh_task.cancel()

    async def refresh_vocabulary(self) -> None:
        vocab = await self.repo.vocabulary()
        self._vocab = vocab  # the shared values; a restricted caller's index narrows only the names (_index_for)
        self.index = EntityIndex(vocab)
        # schema/vocabulary version: changes whenever the values the planners resolve against change
        self.vocab_version = hashlib.sha256(
            json.dumps(dataclasses.asdict(vocab), sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def _template_compat(self) -> Compatibility:
        """What a stored plan template must match to be reusable here. The vocabulary part covers only the values a
        template's meaning depends on (statuses, care types); residents, rooms, facilities and caregivers are slots,
        so adding one does not invalidate every template."""
        s = self.settings
        vocab = hashlib.sha256(
            json.dumps([sorted(self._index.statuses), sorted(self._index.care_types)]).encode()
        ).hexdigest()[:16]
        return Compatibility(
            request_ir_version=_REQUEST_IR_VERSION,
            vocabulary_hash=vocab,
            schema_hash=_SCHEMA_HASH,
            model_version=s.model_version_tag,
            embedding_model=s.topic_gate_model,
        )

    @property
    def cache_context(self) -> str:
        """Everything besides the question and the conversation that decides how a question is interpreted."""
        s = self.settings
        scope = s.data_source  # the caller's facility and identity are part of `caller` below
        model = s.model_version_tag
        # the caller's effective rules (app/auth): a remembered failure or a conversation never crosses callers
        caller = current_principal().policy_version()
        return f"{_REQUEST_IR_VERSION}|{self.vocab_version}|{scope}|{model}|{caller}"

    async def _refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.vocab_refresh_seconds)
            try:
                await self.refresh_vocabulary()
            except Exception:  # keep serving with the previous index
                log.exception("vocabulary refresh failed")

    @property
    def ready(self) -> bool:
        return self.index is not None

    # ------------------------------------------------------------------ main entry
    async def handle(
        self, question: str, session_id: str | None = None, caller: CallerContext | None = None,
        principal: Principal | None = None, record: TurnRecord | None = None,
    ) -> dict[str, Any]:
        """Answer one question. Every pipeline step is logged as step-01 … step-19 (app/engine/steps.py).
        `caller`: facility scope and family permissions (default: from Settings, today's unrestricted behaviour).
        `principal`: who is asking (app/auth; default: no identity = unrestricted). Their modules and resident scope
        narrow `caller`, every query (row scope) and the names this request may resolve.
        `record`: the stored conversation's view of this question (app/memory; engine/turn.py TurnRecord). Given, the
        previous turn comes from it instead of the per-process session cache, and the service fills its outputs."""
        principal = principal or SYSTEM
        caller = principal.caller(caller or CallerContext.from_settings(self.settings))
        with (facility_scope(caller.facilities), assignment_scope(principal.assignment()), use_caller(caller),
              use_principal(principal)):  # fmt: skip
            index_token = _REQUEST_INDEX.set(await self._index_for(principal, caller))
            try:
                if record is not None:
                    record.index = self.index
                return await self._handle_scoped(question, session_id, record)
            finally:
                _REQUEST_INDEX.reset(index_token)

    def _masking_index(self) -> EntityIndex:
        """The names a question is masked with. Normally the FULL shared index (a name the caller may not see is still
        hidden from the model). With per-user data (snf_mcp) the shared index is empty by design (names load per
        caller with their first request), so it would mask nothing: there, the caller's own index, which holds every
        name this caller can name."""
        if getattr(self.repo, "per_caller", False) and self.index is not None:
            return self.index
        return self._index

    async def caller_index(self, principal: Principal | None = None) -> EntityIndex | None:
        """The names `principal` may resolve right now (their own view when restricted): conversation memory re-checks
        stored mentions against it before showing or reusing them."""
        principal = principal or SYSTEM
        caller = principal.caller(CallerContext.from_settings(self.settings))
        with (facility_scope(caller.facilities), assignment_scope(principal.assignment()), use_caller(caller),
              use_principal(principal)):  # fmt: skip
            return await self._index_for(principal, caller) or self._index

    async def browse(self, filters, sort, limit: int, principal: Principal | None = None) -> list[dict]:
        """The data browser's resident list, under the same guardrails as a question (Residents module, row scope)."""
        principal = principal or SYSTEM
        caller = principal.caller(CallerContext.from_settings(self.settings))
        with facility_scope(caller.facilities), assignment_scope(principal.assignment()), use_principal(principal):
            require(["residents"], "plan")
            return await self.repo.find(filters, sort=sort, limit=limit)

    async def _index_for(self, principal: Principal, caller: CallerContext) -> EntityIndex | None:
        """Restricted callers resolve names only among what they may see (their residents and those residents' family);
        built from the repository's vocabulary inside the request's scope, cached per caller."""
        per_caller = getattr(self.repo, "per_caller", False)  # snf_mcp: every user's data is their own
        if not per_caller and principal.unrestricted and caller.facilities is None:
            return None  # the shared index
        key = f"{principal.policy_version()}|{sorted(caller.facilities) if caller.facilities is not None else '*'}"
        index = self._caller_indexes.get(key)
        if index is None:
            # only WHO they may see is narrowed (residents and those residents' family members); statuses, care types,
            # facilities, rooms and staff stay the shared values, so a condition such as "memory care" is always
            # understood (in the caller's scope it may simply match nobody)
            mine = await self.repo.vocabulary()  # inside the request's row scope
            index = EntityIndex(mine if per_caller else  # snf_mcp: names AND values come from this caller's data
                                dataclasses.replace(self._vocab, residents=mine.residents, family_members=mine.family_members))
            self._caller_indexes.set(key, index)
        return index

    async def _handle_scoped(self, question: str, session_id: str | None, record: TurnRecord | None) -> dict[str, Any]:
        query_id = f"q_{secrets.token_hex(6)}"
        received = time.perf_counter()
        trace = StepTrace(query_id, log)
        trace.record("receive_question", "received", chars=len(question),
                     in_conversation=bool(session_id) or record is not None)  # fmt: skip
        turn_token = _ACTIVE_TURN.set(None)
        try:
            result = await self._handle(question, session_id, query_id, trace, record)
        except asyncio.CancelledError as exc:  # stopped by the user or a disconnect (api/cancellation.py)
            self._report_cancelled(query_id, trace, received, exc)
            raise  # never swallowed: whoever cancelled the task decides what the client gets
        except (SessionExpired, SourceUnreachable, CallerRefused):
            raise  # not about the question: the API answers 401 / 503 / 403 (app/api/errors.py)
        except NotSupported as exc:  # allowed, but the caller's tools cannot provide it: a data limitation
            log.info("not supported for this caller's tools", extra={"query_id": query_id, "reason": str(exc)[:200]})
            trace.finish("not_supported", tier="gate")
            return self._not_supported(query_id, question, received, exc.fields)
        except DataUnavailable as exc:  # the MCP server has no tool for this data (or refused it)
            log.warning("data not available through MCP", extra={"query_id": query_id, "reason": str(exc)[:200]})
            trace.finish("refused", tier="gate")
            return self._not_available(query_id, question, received, NOT_SUPPORTED_MESSAGE)
        except Exception as exc:
            trace.finish("failed", error=type(exc).__name__, failure_stage=trace.current_step)
            log.info("query completed", extra={"query_id": query_id, "outcome": "failed", "error": type(exc).__name__,
                                               "total_ms": round((time.perf_counter() - received) * 1000)})  # fmt: skip
            raise
        finally:
            _ACTIVE_TURN.reset(turn_token)
        # One summary line per question: total time from receiving the question to the finished response (every stage,
        # including model calls, retries and the database), plus where the time went. No question text or names.
        response = result.get("response") or {}
        log.info(
            "query completed",
            extra={
                "query_id": query_id,
                "total_ms": round((time.perf_counter() - received) * 1000),
                "tier": result.get("tier"),
                "outcome": "clarified" if response.get("needsClarification") else "answered",
                "model_calls": result.get("modelCallsAttempted"),
                "model_timeouts": result.get("modelCallsTimedOut"),
                "fallback_reason": reason_code(result.get("fallbackReason")),  # category only: details can quote names
            },
        )
        return result

    def _report_cancelled(self, query_id: str, trace: StepTrace, received: float, exc: asyncio.CancelledError) -> None:
        """One log line and the step trace's outcome for a stopped question: where it stopped and what it had used.
        Tokens are those of COMPLETED model calls; a Bedrock request in flight when it stopped may still be billed."""
        t = _ACTIVE_TURN.get()
        stage = trace.current_step
        calls = t.calls.trace() if t is not None else {}
        model_calls = t.usage.calls if t is not None else 0
        self.stats.cancelled += 1
        trace.finish("cancelled", stage=stage, model_calls=model_calls, **calls)
        log.info("query cancelled", extra={
            "query_id": query_id, "source": exc.args[0] if exc.args else None, "stage": stage,
            "model_calls_attempted": calls.get("model_calls_attempted", 0),
            "model_calls_succeeded": calls.get("model_calls_succeeded", 0),
            "tokens_consumed": t.usage.total if t is not None else 0,
            "latency_ms": round((time.perf_counter() - received) * 1000),
        })  # fmt: skip

    async def _handle(
        self, question: str, session_id: str | None, query_id: str, trace: StepTrace, record: TurnRecord | None = None
    ) -> dict[str, Any]:
        """The pipeline as named stages (the step numbers are app/engine/steps.py)."""
        if record is not None and record.bind is not None:
            # back-references to an earlier turn ("her", "that resident"): bound to ONE person, or asked about
            probe = self._masking_index().mask(question, family=self.settings.family_name_resolution_enabled)
            binding = record.bind(question, probe, self.index)
            if binding.message is not None:
                return self._reference_unresolved(query_id, question, trace, binding.message, binding.options)
            if binding.question:
                question, record.bound = binding.question, list(binding.bound)
        t = self._prepare(question, session_id, query_id, trace, record)  # 02 mask · 03 structure · 04 memory
        _ACTIVE_TURN.set(t)
        ambiguous = await self._detect_collections(t)  # beds, rides, care conferences ... (the collection registry)
        if ambiguous:  # several collections fit equally and nothing in the conversation decides: ask, never guess
            labels = [collections()[n].label for n in ambiguous]
            return self._reference_unresolved(
                query_id, question, trace, f"Do you mean {', '.join(labels[:-1])} or {labels[-1]}?",
                [{"label": label[:1].upper() + label[1:], "query": f"{question.rstrip(' ?.')} ({label})"} for label in labels],
                reason="ambiguous_collection")  # fmt: skip
        if t.collections:
            mask = self._collection_mask(t)  # people's names hidden: "Sam Driver" names no ride
            for name in t.collections:  # the one that explains every word answers
                answered = await self._answer_collection(t, collections()[name], mask)
                if answered is not None:
                    return answered  # else the normal path: the model gets the collection's registry section
        stopped = await self._screen(t)  # 05 topic · 06 policy
        if stopped is not None:
            return stopped
        stopped = self._authorize_question(t)  # E: the caller's modules, before any model call (app/auth)
        if stopped is not None:
            return stopped
        try:
            return await self._handle_authorized(t)
        except AccessDenied as denied:  # C: a plan needing what the caller cannot read (right before execution)
            return self._access_denied(t, denied)

    async def _handle_authorized(self, t: "Turn") -> dict[str, Any]:
        m = t.mask
        # a question about a registry collection may name places ("rides going to St Mary Hospital"): never read as an
        # unknown person there — the collection's own values and the model decide
        if m.unresolved_names and not t.collections and not (m.placeholders or m.persons or m.model_persons or m.family):
            # the question names someone the caller cannot see, and nobody else: say so (no model call, no data read)
            # instead of letting any later stage answer about a namesake
            return self._reference_unresolved(t.query_id, t.question, t.trace,
                                              not_found_message(m.unresolved_names, self._subject(t)), [],
                                              reason="unknown_person")  # fmt: skip
        stopped = await self._answer_person(t)  # "Who is Jone?": the people we know, no model (logged as 09 fast path)
        if stopped is not None:
            return stopped
        await self._plan_deterministic(t)  # 07 comparison · 08 intent · 09 fast path
        await self._plan_from_template(t)  # 10 semantic cache
        self._plan_from_failure_cache(t)  # 11 failure cache
        self._compile_direct(t)
        stopped = await self._plan_with_model(t)  # 12 local model
        if stopped is not None:
            return stopped
        outcome, plan, g, grounding_problems = await self._resolve_and_validate(t)  # 13 resolve · 14 validate · 15 retry
        return await self._answer(t, outcome, plan, g, grounding_problems)  # 16 execute · 17 answer · 18 remember · 19

    # ------------------------------------------------------------------ stages
    def _prepare(
        self, question: str, session_id: str | None, query_id: str, trace: StepTrace, record: TurnRecord | None = None
    ) -> Turn:
        started = time.perf_counter()
        assert self.index is not None, "service not started"
        today = self.settings.today()
        today_d = date.fromisoformat(today)
        trace.start("mask_names")
        # every known name is masked with the FULL index (no name the caller cannot see ever reaches the model as
        # text); a restricted caller's candidates are then limited to what they may see (app/auth): an out-of-scope
        # name is answered exactly like an unknown one. Per-user data (snf_mcp) has no shared names: the caller's own.
        masker = self._masking_index()
        mask = masker.mask(question, family=self.settings.family_name_resolution_enabled)
        if self.index is not masker:
            _limit_mask(mask, set(self.index.display_by_id))
        if record is not None:
            if record.bound:
                _narrow_to_bound(mask, record.bound)  # a bound "her" names exactly one record, whatever shares the name
            record.named = _named_people(mask)
        trace.record("mask_names", "ok", residents_masked=len(mask.placeholders),
                     ambiguous_names=sum(1 for ids in mask.placeholders.values() if len(ids) > 1))  # fmt: skip
        scan = scan_question(mask.text, today_d)
        trace.start("question_structure")
        structure = self.structure.analyse(mask.text)
        trace.record(
            "question_structure", "comparison" if structure.is_comparison else "ok",
            operations=structure.operations, subjects=len(structure.subjects), references=len(structure.references),
            comparisons=[f"{c.field}:{c.op}" for c in structure.comparisons] or None,
            cross_record=bool(structure.cross_record) or None, dates_found=len(scan.dates),
        )  # fmt: skip

        # the previous turn: from the stored conversation (app/memory) when there is one, else the per-process cache
        session_key = _session_cache_key(session_id, self.cache_context) if session_id and record is None else None
        previous_entry = record.previous if record is not None else self.sessions.get(session_key) if session_key else None
        previous = previous_entry.get("request_ir") if previous_entry else None
        previous_plan = previous_entry.get("plan") if previous_entry else None
        previous_filters = dict((previous_plan or {}).get("filters") or {}) if previous_plan else {}
        previous_json = json.dumps(previous, sort_keys=True, separators=(",", ":")) if previous else None
        inherited = dict((previous_entry or {}).get("persons") or {})
        if inherited:  # a follow-up may reuse the previous turn's person_N: keep their candidates, number new ones after
            mask.inherited_persons = inherited
            mask.renumber_model_persons(max((int(k.split("_")[1]) for k in inherited), default=0))
        trace.record("conversation_memory", "previous_plan" if previous else "none",
                     previous_action=(previous or {}).get("action"))  # fmt: skip
        return Turn(
            question=question, session_id=session_id, query_id=query_id, trace=trace, started=started,
            budget_s=self.settings.llm_request_budget_seconds or self.settings.llm_timeout_seconds,
            today=today, today_d=today_d, mask=mask, scan=scan, structure=structure, session_key=session_key,
            previous=previous, previous_filters=previous_filters, previous_json=previous_json, previous_plan=previous_plan,
            previous_question=(previous_entry or {}).get("question"),
            failure_key=_cache_key(today, mask.text, previous_json, f"{self.cache_context}|{_bindings(mask)}"),
            refers_back=self.reference_resolver.resolve(mask.text, previous is not None).refers_to_previous,
            template_view=QuestionView(
                mask.text, list(mask.placeholders), scan, self.index, self.date_anchors, dict(mask.placeholders)
            ),
            template_compat=self._template_compat() if self.semantic_cache is not None else None, record=record,
        )  # fmt: skip

    def _remember(self, t: Turn, plan: QueryPlan, data, request_ir: dict | None = None,
                  persons: dict | None = None) -> bool:  # fmt: skip
        """What a follow-up of the NEXT turn builds on ("how many of them …"), saved by EVERY path that answered with
        data (model, fast path, collection fast path): the executed plan, the masked request the next model call reads
        (names only as placeholders) and the people behind those placeholders. Kept per session and caller policy
        (session key / conversation memory), never trusted for authorization: the next plan is checked again under
        the caller of that turn. Only data answers replace it."""
        if not plan.is_data_query:
            if t.record is not None:
                t.record.plan, t.record.data = plan, data
            return False
        portable, carried, question = self._portable_request(t, request_ir if request_ir is not None else t.request_ir)
        followup = {
            "plan": plan.model_dump(mode="json", exclude_none=True),
            # what the next model call reads as the previous plan: names only as placeholders that stay valid there
            "request_ir": t.mask.hide_names_in(portable),
            # the question it answered (masked the same way): a follow-up may quote its words as evidence
            "question": question,
            "persons": {**t.mask.inherited_persons, **t.mask.persons, **t.mask.model_persons, **(persons or {}), **carried},
        }
        if t.session_key:
            self.sessions.set(t.session_key, followup)
        if t.record is not None:  # the stored conversation keeps it with this turn (app/memory)
            t.record.plan, t.record.data, t.record.followup = plan, data, followup
        return bool(t.session_id or t.record is not None)

    @staticmethod
    def _portable_request(t: Turn, request_ir) -> tuple[Any, dict, str]:
        """A request that stays meaningful in the NEXT turn: resident_N / family_N are numbered per question (the next
        question's own resident_1 is someone else), so each becomes person_K — numbered after every person_N already
        known — everywhere in the request, its quotes included, and the people behind it are carried as person_K's
        candidates (resolved again, and authorised again, in the turn that uses them)."""
        question = t.mask.for_model
        if not isinstance(request_ir, dict):
            return request_ir, {}, question
        text = json.dumps(request_ir)
        found = list(dict.fromkeys(re.findall(r"\b(?:resident|family)_\d+\b", text + " " + question)))
        if not found:
            return request_ir, {}, question
        taken = [int(k.split("_")[1]) for k in (*t.mask.persons, *t.mask.model_persons, *t.mask.inherited_persons)
                 if re.fullmatch(r"person_\d+", k)]  # fmt: skip
        number, carried = max(taken, default=0), {}
        for key in found:
            number += 1
            new = f"person_{number}"
            carried[new] = {"residents": list(t.mask.placeholders.get(key) or []), "staff": [],
                            "family": list((getattr(t.mask, "family", {}) or {}).get(key) or [])}
            text = re.sub(rf"\b{re.escape(key)}\b", new, text)
            question = re.sub(rf"\b{re.escape(key)}\b", new, question)
        return json.loads(text), carried, question

    async def _screen(self, t: Turn) -> dict[str, Any] | None:
        """Topic check and policy check, before any planning. A finished result when the question stops here."""
        trace = t.trace
        # Questions that mention a specific resident are about residents by definition, so they skip the topic check;
        # so do questions the collection registry recognises (a ride, a meeting type, a destination ...).
        if self.gate and not t.mask.placeholders and not _RESIDENT_ID.search(t.question) and not t.collections:
            trace.start("topic_check")
            verdict = await asyncio.to_thread(self.gate.check, t.question)
            t.topic = verdict  # kept: if the model later declines, it tells a care question from an off-topic one
            trace.record("topic_check", "blocked" if verdict.blocked else "passed", method="embedding (bge-small)",
                         resident_score=round(verdict.resident_score, 3), off_topic_score=round(verdict.off_topic_score, 3))  # fmt: skip
            if verdict.blocked:
                result = self._gated(t.query_id, t.question, t.started)
                trace.finish("off_topic", tier="gate", model_calls=0)
                return result
        else:
            trace.skip("topic_check", "topic check disabled" if not self.gate else "names a resident")
        # Policy check: topics the resident records do not hold are refused deterministically (no model call).
        oos = out_of_scope_terms(t.question)
        trace.record("policy_check", "refused" if oos else "passed", topics=oos or None)
        if oos:
            result = self._out_of_scope(t.query_id, t.question, t.started, oos)
            trace.finish("refused_by_policy", tier="gate", model_calls=0)
            return result
        return None


    async def _answer(self, t: Turn, outcome, plan: QueryPlan, g, grounding_problems: list[str]) -> dict[str, Any]:
        """Execute the read-only query, build the answer, remember (template + conversation) and log the result."""
        trace = t.trace
        # A plan becomes a reusable template only when it came from the fast path or the model (not from a template),
        # compiled, resolved and passed validation unchanged, is a standalone data question — and only AFTER it
        # executed and answered (below). There is no review step (decided 2026-11-18): every later reuse is re-validated
        # against the new question, and a wrong template can be switched off with `revoked: true`.
        template_candidate = (
            self.semantic_cache is not None
            and t.tier in ("direct", "llm")
            and t.ir_status == "compiled"
            # a text match ("starts with A") is not a slot the template cache can refill: storing it would keep "A"
            # literally and could serve it for "starts with B". Such plans are never stored as templates.
            and not plan.filters.has_text_match
            # family CONDITIONS are not template slots (a relation "son" or a count "at least 3" would be kept literally
            # and served for "daughter" / "at least 5"). Showing family members is fine: the resident is a slot and
            # the attribute is fixed, like "what is X's room?"
            and not plan_uses_family(plan.filters, sort_field=plan.sort.field if plan.sort else None)
            # staff questions are model-only for now: a role word or a staff name is not a template slot
            and plan.entity != "staff"
            and not any(getattr(plan.filters, n) is not None for n in STAFF_RELATION_FIELDS)
            and not outcome.problem
            and not grounding_problems
            and g is not None
            and g.ok
            and plan.is_data_query
            and not t.uses_previous
            and not t.refers_back
        )
        # Model-written text (a clarifying question or "not available" reason) may contain the resident_N placeholders
        # the model saw; show the user the names they actually typed instead.
        if plan.message and t.mask.originals:
            plan.message = _unmask(plan.message, t.mask.all_originals)

        trace.start("execute_query")
        exec_started = time.perf_counter()
        data = await execute(plan, self.repo)
        db_ms = round((time.perf_counter() - exec_started) * 1000)
        trace.record("execute_query", "ok" if plan.is_data_query else "no_query", duration_ms=db_ms, action=plan.action,
                     matched=data.matched, rows=len(data.rows) + len(data.looked_up or []))  # fmt: skip
        trace.start("build_answer")
        response = build_response(plan, data)
        phrasing = None
        if self.phraser is not None:
            response, phrasing = await self.phraser.phrase(t.question, plan, response, total=data.total)
        trace.record("build_answer", "clarification" if response.get("needsClarification") else "answered",
                     phrasing=phrasing.status if phrasing else None, phrasing_reason=phrasing.reason if phrasing else None,
                     phrasing_ms=phrasing.ms if phrasing else None)  # fmt: skip
        template_recorded: bool | None = None
        template_skip: str | None = None
        if template_candidate and not response.get("needsClarification"):  # executed and answered
            # the RESOLVED plan (exact database values; resident ids are mapped back to the question's placeholders):
            # validation passed it unchanged (_ground blocks any rewrite), so it is exactly what was executed
            template_skip = self.semantic_cache.record(
                plan.model_dump(mode="json", exclude_none=True), t.template_view, t.template_compat,
                source="fast_path" if t.tier == "direct" else "local_model",
            )  # fmt: skip
            template_recorded = template_skip is None
        saved = self._remember(t, plan, data)
        trace.record("remember", "ok", template_recorded=template_recorded,
                     template_skip=template_skip.split(":")[0] if template_skip else None,
                     template_used=t.template_id, conversation_saved=saved)  # fmt: skip

        latency = round((time.perf_counter() - t.started) * 1000)
        self.stats.queries += 1
        self.stats.by_tier[t.tier] += 1
        documents_fetched = len(data.rows) + len(data.looked_up or [])
        log.info(
            "query handled",
            extra={
                "query_id": t.query_id,
                "selectedTier": "deterministic" if t.tier in ("cache", "direct", "template") else t.tier,
                "plannerName": {"direct": "direct_query", "cache": "failure_cache", "template": "semantic_template",
                                "llm": self._model_label}.get(t.tier, t.tier),
                "plannerDecision": "answered" if t.tier in ("direct", "cache", "template") else "fallback",
                "fallbackReason": t.fallback_reason or None,
                "modelCalls": t.usage.calls,
                **t.calls.api(),
                "externalLlmCalls": t.calls.attempted if self._external else 0,
                "inferenceMs": t.usage.inference_ms,
                "resolvedAction": plan.action,
                "resolvedFilters": plan.model_dump(mode="json", exclude_none=True).get("filters") or {},
                "validationResult": outcome.problem or ("grounding" if grounding_problems else "ok"),
                "databaseExecutionTimeMs": db_ms,
                "documentsFetched": documents_fetched,
                "responseGenerationMethod": f"template+{self._model_label}" if phrasing and phrasing.status == "phrased" else "template",
                "matched": data.matched,
                "latency_ms": latency,
            },
        )  # fmt: skip
        trace.finish(
            "clarified" if response.get("needsClarification") else "answered",
            tier=t.tier, model_calls=t.usage.calls, matched=data.matched, **t.calls.trace(),
        )
        return self._result(
            t.query_id, t.question, plan, data.matched, data.total, response, t.tier, t.usage, latency,
            model_trace=t.model_trace, fallback_reason=t.fallback_reason, calls=t.calls,
            request_ir_status=t.ir_status,
            validation_result="passed" if g and g.ok else "rejected" if g else "not_run",
            response_generation="phrased" if phrasing and phrasing.status == "phrased" else "template",
            subject=None if plan.is_data_query else self._subject(t),  # a clarification: who the question is about
        )

    # ------------------------------------------------------------------ who the question is about, and may they ask it
    def _subject(self, t: Turn) -> str:
        """Who a question is about, for the backend's own messages: staff (a staff word or a recognised staff name),
        family (a family word or family member), a registry collection the question names (its records: "bed",
        "transport request"), otherwise residents."""
        named = collections_named(t.question)
        if len(named) == 1:
            spec = collections()[named[0]]
            return spec.one or spec.label
        cfg = staff_config()
        staff_named = any((c or {}).get("staff") for c in {**t.mask.persons, **t.mask.model_persons}.values())
        about_residents = re.search(r"\b(?:residents?|patients?)\b", t.question, re.I) and not t.mask.model_persons
        if (staff_named or (cfg is not None and cfg.cue_in(t.question))) and not about_residents:
            return "staff"
        rel = family_relation()
        if t.mask.family or (rel is not None and rel.cue_in(t.question, t.mask.text)):
            return "family"
        return "resident"

    def _authorize_question(self, t: "Turn") -> dict[str, Any] | None:
        """E (app/auth/gate.py): the question's own words → the capabilities it needs; one the caller lacks is refused
        here, before the fast path or any model call. A staff member with no residents is told so (resident
        questions only)."""
        principal = current_principal()
        if principal.unrestricted:
            return None
        asked = self.person_questions.parse(t.question)
        gate = check_question(t.question, principal, names_resident=bool(t.mask.placeholders),
                              app_sections=bool(asked and asked.sections))  # fmt: skip
        if gate.denied is not None:
            return self._access_denied(t, gate.denied)
        if any(not ids for ids in t.mask.placeholders.values()):
            # a resident's name the caller may not see (masked, so it never reached a model): not found, 0 tokens
            return self._access_denied(t, None, access_policy().message("resident_not_in_scope"))
        resident_caps = {"residents", "resident_details", "family", "care_team"}
        if (principal.kind == "staff" and any(set(rule) <= resident_caps for rule in gate.needed)
                and self.index is not None and not self.index.display_by_id):  # fmt: skip
            return self._access_denied(t, None, access_policy().message("no_residents"))
        return None


def _narrow_to_bound(mask: MaskResult, bound: list[dict[str, str]]) -> None:
    """A back-reference bound to ONE record (app/memory) was written into the question as that person's name: the
    placeholder for that name may stand for that record only (a namesake is never a candidate)."""
    for b in bound:
        label = b["label"].lower()
        if b["kind"] == "resident":
            for k, original in mask.originals.items():
                if original.lower() == label and b["key"].upper() in [str(i).upper() for i in mask.placeholders.get(k, [])]:
                    mask.placeholders[k] = [b["key"].upper()]
        elif b["kind"] == "staff":
            name = b["key"].split("|", 1)[0]
            for persons in (mask.persons, mask.model_persons):
                for k, cands in persons.items():
                    if (mask.entity_originals.get(k) or "").lower() == label and name in (cands.get("staff") or []):
                        persons[k] = {"staff": [name], "residents": [], "family": []}


def _named_people(mask: MaskResult) -> list[tuple[str, str]]:
    """The people a question named unambiguously: a resident name with one candidate, a staff name that is nobody
    else's (conversation memory keeps them as the turn's mentions)."""
    named = [("resident", ids[0]) for ids in mask.placeholders.values() if len(ids) == 1]
    for persons in (mask.persons, mask.model_persons):
        for cands in persons.values():
            staff = cands.get("staff") or []
            if len(staff) == 1 and not cands.get("residents") and not cands.get("family"):
                named.append(("staff", staff[0]))
    return list(dict.fromkeys(named))


def _load_routes(settings: Settings) -> dict:
    path = settings.semantic_router_routes_file or DEFAULT_ROUTES_FILE
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except OSError:
        log.warning("routes file %s not found; date anchors disabled", path)
        return {}


def _unmask(text: str, originals: dict[str, str]) -> str:
    """resident_1 / family_1 / person_1 → the name the user typed for that placeholder."""
    return ph.unmask(text, originals)

