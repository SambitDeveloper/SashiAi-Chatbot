"""Stored answers are shown again only after re-checking them against the caller's CURRENT access.

Used for the chat page's history and for idempotent replays (a retried request returns its stored answer). Thread
ownership alone never authorizes an old answer:
  • every capability the answer needed (its disclosures) must still be granted;
  • every person it was about (its mentions) must still be among what the caller may see.
If any check fails, or the caller's view cannot be loaded, the answer is replaced by a notice (fail closed). The
question stays visible as the user's own words, with the names of people they can no longer see hidden.
"""

from datetime import datetime
from typing import Any

from app.auth.policy import access_policy
from app.auth.principal import Principal
from app.memory.models import TurnPayload
from app.memory.references import still_visible
from app.nlu.vocabulary import EntityIndex

HIDDEN_MESSAGE = "Hidden because your access has changed."
NAME_HIDDEN = "[name hidden]"


def allowed(payload: TurnPayload, principal: Principal, index: EntityIndex | None) -> tuple[bool, list[str]]:
    """(may the stored answer be shown, labels of mentioned people the caller can no longer see)."""
    capabilities = access_policy().capabilities
    for capability in payload.disclosures:
        if capability not in capabilities or not principal.can(capability):
            return False, [m.label for m in payload.mentions]
    if index is None:
        return False, [m.label for m in payload.mentions]
    gone = [m.label for m in payload.mentions if not still_visible(m, index)]
    return not gone, gone


def shown_question(payload: TurnPayload, hidden_labels: list[str]) -> str:
    question = payload.question
    for label in sorted(set(hidden_labels), key=len, reverse=True):
        question = question.replace(label, NAME_HIDDEN)
    return question


def hidden_result(question: str, at: datetime | None) -> dict[str, Any]:
    """A notice in the response shape the chat page renders (src/types/resident.ts QueryExecutionResult)."""
    stamp = (at or datetime.now()).isoformat()
    return {
        "queryId": "hidden", "timestamp": stamp, "userQuery": question, "tier": "auth",
        "interpretation": [], "tokensConsumed": 0, "tokensSaved": 0, "pipelineLatencyMs": 0,
        "policy": {"passed": False, "policyCategory": "ACCESS_DENIED", "violationReason": HIDDEN_MESSAGE},
        "intent": {"category": "OUT_OF_POLICY", "confidence": 1.0, "matchedPattern": "hidden", "parameters": {},
                   "isDeterministic": True, "tokensConsumed": 0},
        "mcpCall": None, "mcpResponse": None,
        "response": {"headline": "Hidden", "summaryText": HIDDEN_MESSAGE, "count": 0, "isAccessDenied": True,
                     "isLlmInterpreted": False},
    }  # fmt: skip


def shown(payload: TurnPayload, principal: Principal, index: EntityIndex | None, at: datetime | None) -> tuple[str, dict, bool]:
    """(question, result, hidden) as the caller may see them now."""
    ok, gone = allowed(payload, principal, index)
    question = shown_question(payload, gone)
    if ok:
        return question, {**payload.result, "userQuery": question}, False
    return question, hidden_result(question, at), True
