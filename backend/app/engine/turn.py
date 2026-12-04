"""What ONE question carries through the pipeline (Turn), and the service's counters (Stats, ModelCalls)."""

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.engine.grounding import DateScan
from app.engine.semantic_cache import Compatibility, QuestionView
from app.engine.steps import StepTrace
from app.llm.translator import ModelUsage


@dataclass
class Stats:
    queries: int = 0
    by_tier: dict[str, int] = field(
        default_factory=lambda: {"llm": 0, "cache": 0, "template": 0, "gate": 0, "direct": 0, "unavailable": 0, "auth": 0}
    )
    model_calls: int = 0  # local Qwen inferences (no per-token cost)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    inference_ms: int = 0
    llm_errors: int = 0
    completeness_retries: int = 0  # model retried after failing the grounding check
    external_llm_calls: int = 0  # requests sent to an off-server model (LLM_PROVIDER=bedrock); 0 with the local model
    model_calls_attempted: int = 0  # every request sent (or queued) to the local model, whatever its outcome
    model_calls_timed_out: int = 0
    cancelled: int = 0  # questions stopped by the user or a disconnect (api/cancellation.py)

    def add(self, u: ModelUsage) -> None:
        self.model_calls += u.calls
        self.prompt_tokens += u.prompt_tokens
        self.completion_tokens += u.completion_tokens
        self.inference_ms += u.inference_ms


@dataclass
class ModelCalls:
    """Local-model requests made for ONE question: attempted = succeeded + timed_out + failed.

    `model_calls` / `modelCalls` (ModelUsage.calls) count only completed calls, so a question whose only call timed out
    reported model_calls=0 as if the model was never asked. These counters say what happened to each attempt.
    failed = no free slot within the deadline ("overloaded"), unreachable, HTTP error, invalid or truncated output.
    """

    attempted: int = 0
    succeeded: int = 0
    timed_out: int = 0
    failed: int = 0

    def record(self, error: str | None) -> None:
        self.attempted += 1
        if error is None:
            self.succeeded += 1
        elif error == "timeout":
            self.timed_out += 1
        else:
            self.failed += 1

    def trace(self) -> dict[str, int]:
        return {
            "model_calls_attempted": self.attempted,
            "model_calls_succeeded": self.succeeded,
            "model_calls_timed_out": self.timed_out,
            "model_calls_failed": self.failed,
        }

    def api(self) -> dict[str, int]:
        return {
            "modelCallsAttempted": self.attempted,
            "modelCallsSucceeded": self.succeeded,
            "modelCallsTimedOut": self.timed_out,
            "modelCallsFailed": self.failed,
        }


@dataclass
class Turn:
    """Everything one question carries through the pipeline stages of QueryService._handle."""

    question: str
    session_id: str | None
    query_id: str
    trace: StepTrace
    started: float
    budget_s: float  # one model-time budget per question, counted from arrival (Settings.llm_request_budget_seconds)
    today: str
    today_d: date
    mask: Any
    scan: DateScan
    structure: Any
    session_key: str | None
    previous: dict | None
    previous_filters: dict
    previous_json: str | None
    failure_key: str  # a failed interpretation is tied to the exact conversation context
    refers_back: bool  # a follow-up ("of them"): plan templates are never used or stored for it
    template_view: QuestionView
    template_compat: Compatibility | None
    template_id: str | None = None
    usage: ModelUsage = field(default_factory=ModelUsage)
    calls: "ModelCalls" = field(default_factory=lambda: ModelCalls())
    tier: str = "llm"
    raw: Any = None
    request_ir: Any = None
    ir_status: str = "not_used"
    uses_previous: bool = False
    fallback_reason: str = ""  # why the deterministic planner did not answer this question (observability)
    brief: str | None = None  # the analysis brief the local model gets (nlu/brief.py)
    model_trace: list = field(default_factory=list)  # each model RequestIR and its deterministic compiled plan
    intent: Any = None
    topic: Any = None  # the topic gate's verdict (GateResult: resident vs off-topic similarity) when the gate ran
    # the previous turn's executed plan (conversation memory), and the registry collection this question is about
    # (service._detect_collections): its own words, or the previous turn's collection for a genuine follow-up
    previous_plan: dict | None = None
    previous_question: str | None = None  # the previous turn's question, masked as its stored request
    collections: tuple = ()
    collection_followup: bool = False  # this question continues the previous turn's query (its filters are inherited)
    previous_collection: str | None = None
    collection_values: dict = field(default_factory=dict)  # collection → field → values recorded in the data
    unknown_values: list = field(default_factory=list)  # question text a model plan used as a value recorded nowhere
    retried: bool = False
    retry_info: dict = field(default_factory=dict)
    # the last RequestIR compile failure: {code, details, capability, quotes, retryable}; drives the retry feedback and
    # the backend-written message when no executable plan is left (never the model's own wording)
    compile_failure: dict | None = None
    timing: dict = field(default_factory=lambda: {"resolve_ms": 0, "validate_ms": 0, "retry_ms": 0})
    record: "TurnRecord | None" = None  # conversation memory's view of this question (None: no stored conversation)

    def budget_left(self) -> float:
        return self.budget_s - (time.perf_counter() - self.started)


@dataclass
class Binding:
    """What conversation memory decided about a question's back-references ("her", "that resident").

    No back-reference: everything empty, the question runs as typed. Bound: `question` is the question with the
    reference replaced by the person's name, and `bound` names who it is (only that record may answer for the name).
    Not resolvable (several fits, none, memory unavailable): `message` (+ `options`) is asked instead; nothing runs."""

    question: str | None = None
    bound: list[dict[str, str]] = field(default_factory=list)  # [{kind: resident|staff, key, label}]
    message: str | None = None
    options: list[dict[str, str]] = field(default_factory=list)  # [{label, query}]: the same question per person


@dataclass
class TurnRecord:
    """The contract between QueryService and conversation memory (app/memory) for ONE question. The engine never
    imports the memory package: memory fills the inputs, the service fills the outputs.

    Inputs:  previous = the follow-up state of the previous turn ({request_ir, plan, persons}), instead of the
             per-process session cache; bind = decides the question's back-references (memory/references.py).
    Outputs: what memory stores with the turn (mentions, disclosures, the next turn's follow-up state)."""

    previous: dict | None = None
    bind: Any = None  # Callable[[str, MaskResult, EntityIndex], Binding] | None
    # filled by the service
    bound: list[dict[str, str]] = field(default_factory=list)
    named: list[tuple[str, str]] = field(default_factory=list)  # (resident|staff, key) the question named unambiguously
    plan: Any = None  # the QueryPlan that answered (None: stopped before planning)
    data: Any = None  # its ExecutionData (None: no data read)
    index: Any = None  # the caller's EntityIndex this question was resolved against (labels, revalidation)
    followup: dict | None = None  # the state a list follow-up of the NEXT turn builds on

