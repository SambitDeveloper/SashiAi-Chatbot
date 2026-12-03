"""The data shapes of conversation memory.

Stored (MongoDB, app/memory/store.py):
  conversations  {_id, owner{userKey, facilityId}, wrappedDek{alg, kv, scope, kid, nonce, ct}, version, fence, nextSeq, inflight, lastCommitted,
                  createdAt, lastActivityAt, expiresAt}
  turns          {_id, conversationId, requestId, requestHash, status, seq, fence, fromVersion, payload (encrypted),
                  createdAt, expiresAt}
Decrypted only in memory, for one request: TurnPayload.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

TurnStatus = Literal["reserved", "prepared", "committed", "abandoned"]
MentionKind = Literal["resident", "staff"]


@dataclass(frozen=True)
class Mention:
    """Who an answered turn was about. `key` identifies the record (a resident id, or a staff member's
    "name|designation"); it is stored only inside the encrypted payload. `label` is what the user saw."""

    kind: MentionKind
    key: str
    label: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "key": self.key, "label": self.label}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Mention":
        return cls(kind=data["kind"], key=str(data["key"]), label=str(data["label"]))


@dataclass
class TurnPayload:
    """One question and its answer, as encrypted in the turn document."""

    question: str  # exactly as the user typed it (real names; never sent to a model from here)
    result: dict[str, Any]  # the API response the user saw (QueryExecutionResult)
    mentions: list[Mention] = field(default_factory=list)
    mention_counts: dict[str, int] = field(default_factory=dict)  # per kind, including those beyond the stored cap
    disclosures: list[str] = field(default_factory=list)  # capabilities the answer needed (re-checked on replay)
    followup: dict[str, Any] | None = None  # the previous-plan state a list follow-up ("of them") builds on
    bound: list[dict[str, str]] = field(default_factory=list)  # back-references resolved in this turn

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "result": self.result,
            "mentions": [m.as_dict() for m in self.mentions],
            "mentionCounts": self.mention_counts,
            "disclosures": self.disclosures,
            "followup": self.followup,
            "bound": self.bound,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnPayload":
        return cls(
            question=str(data.get("question") or ""),
            result=data.get("result") or {},
            mentions=[Mention.from_dict(m) for m in data.get("mentions") or []],
            mention_counts={str(k): int(v) for k, v in (data.get("mentionCounts") or {}).items()},
            disclosures=[str(c) for c in data.get("disclosures") or []],
            followup=data.get("followup"),
            bound=list(data.get("bound") or []),
        )


@dataclass
class Conversation:
    id: str
    wrapped_dek: dict[str, Any] | str  # app/memory/keys.py: {alg, kv, scope, kid, nonce, ct} (legacy: text)
    version: int
    fence: int
    next_seq: int
    inflight: dict[str, Any] | None
    last_committed: dict[str, Any] | None

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> "Conversation":
        return cls(
            id=doc["_id"], wrapped_dek=doc["wrappedDek"], version=int(doc.get("version") or 0),
            fence=int(doc.get("fence") or 0), next_seq=int(doc.get("nextSeq") or 1), inflight=doc.get("inflight"),
            last_committed=doc.get("lastCommitted"),
        )  # fmt: skip


@dataclass
class StoredTurn:
    id: str
    conversation_id: str
    request_id: str
    request_hash: str
    status: TurnStatus
    created_at: datetime
    seq: int | None = None
    fence: int | None = None
    from_version: int | None = None
    payload: dict[str, Any] | None = None  # encrypted form

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> "StoredTurn":
        return cls(
            id=doc["_id"], conversation_id=doc["conversationId"], request_id=doc["requestId"],
            request_hash=doc["requestHash"], status=doc["status"], created_at=doc["createdAt"], seq=doc.get("seq"),
            fence=doc.get("fence"), from_version=doc.get("fromVersion"), payload=doc.get("payload"),
        )  # fmt: skip


@dataclass
class RecentTurn:
    """A committed turn of the look-back window, decrypted."""

    seq: int
    created_at: datetime
    payload: TurnPayload
