"""Back-references to ONE person or record of an earlier turn ("Who is her care manager?", "that resident's room"),
settled from the people the last turns were about (steps 05-08 of the design).

Detection (pure text, works without memory):
  • a singular person pronoun (he, him, his, she, her, hers) with no person named before it in the same question;
  • a demonstrative + a kind noun ("that resident", "this staff member"), or + a registry collection word
    ("that ride", "the same conference").
Plural references ("them", "these residents") are not handled here: they keep the previous-plan follow-up.

Binding (look-back window: the last N committed turns within H hours, newest first):
  walk the window, stop at the FIRST turn that mentions anyone of the wanted kind;
  exactly one such mention → re-check it against the caller's current names → the name replaces the reference;
  several → ask which one; none in the window, gone from the caller's view, or memory unavailable → ask who.
Gender is never a signal ("her" may be any resident or staff member), and recency only orders the options shown.
v1 binds people (residents, staff). A reference to a registry record ("that ride") is asked about.
"""

import re
from dataclasses import dataclass

from app.engine.turn import Binding
from app.memory.models import Mention, RecentTurn
from app.nlu.vocabulary import EntityIndex, MaskResult
from app.schema.registry import collections

PERSON_KINDS = frozenset({"resident", "staff"})
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_PLACEHOLDER = re.compile(r"\b(?:resident|family|person)_\d+\b")

UNAVAILABLE_MESSAGE = "I can't use our earlier conversation right now. Who do you mean? Please say their name."
WHO_MESSAGE = "Who do you mean? Please say their name."
STAFF_WHO_MESSAGE = "Which staff member do you mean? Please say their name."
RESIDENT_WHO_MESSAGE = "Which resident do you mean? Please say their name."
MAX_OPTIONS = 5


@dataclass(frozen=True)
class BackReference:
    start: int  # span in the ORIGINAL question
    end: int
    kinds: frozenset[str]  # what it may stand for: resident / staff, or a registry entity ("ride")
    possessive: bool  # rewritten as "<name>'s"


class BackReferenceResolver:
    def __init__(self, routes: dict):
        cfg = (routes.get("direct") or {}).get("memory_references") or {}
        self.pronouns = {str(w).lower() for w in cfg.get("person_pronouns") or []}
        self.possessives = {str(w).lower() for w in cfg.get("possessive_pronouns") or []}
        self.object_followers = {str(w).lower() for w in cfg.get("object_followers") or []}
        # noun phrase → every kind it is listed under ("person" may be a resident or a staff member, like "her")
        nouns: dict[str, frozenset[str]] = {}
        for kind, words in (cfg.get("kind_nouns") or {}).items():
            for w in words or []:
                key = " ".join(str(w).lower().split())
                nouns[key] = nouns.get(key, frozenset()) | {kind}
        # registry records read straight from the Care App (rides, conferences …): "that ride" points back to one
        self.collection_nouns: dict[str, tuple[str, str]] = {}  # word → (entity, the record's name)
        for spec in collections().values():
            if spec.source:
                for w in spec.words:
                    self.collection_nouns.setdefault(" ".join(w.lower().split()), (spec.entity, spec.one or spec.label))
        phrases = sorted({*nouns, *self.collection_nouns}, key=len, reverse=True)
        demonstratives = sorted((" ".join(str(d).lower().split()) for d in cfg.get("demonstratives") or []), key=len,
                                reverse=True)  # fmt: skip
        self._kind_of = nouns
        self._demonstrative = (
            re.compile(r"\b(?:" + "|".join(r"\s+".join(map(re.escape, d.split())) for d in demonstratives) + r")\s+("
                       + "|".join(r"\s+".join(map(re.escape, p.split())) for p in phrases) + r")\b")
            if demonstratives and phrases else None
        )  # fmt: skip

    # ------------------------------------------------------------------ 05 detect
    def detect(self, question: str, probe: MaskResult) -> list[BackReference]:
        low = question.lower()
        refs: list[BackReference] = []
        if self._demonstrative is not None:
            for m in self._demonstrative.finditer(low):
                noun = " ".join(m.group(1).split())
                if noun in self._kind_of:
                    kinds = self._kind_of[noun]
                else:
                    kinds = frozenset({self.collection_nouns[noun][0]})
                refs.append(BackReference(m.start(), m.end(), kinds, possessive=False))
        taken = [(r.start, r.end) for r in refs]
        for start, end, word in self._unanchored_pronouns(low, probe):
            if any(s <= start < e for s, e in taken):
                continue
            refs.append(BackReference(start, end, PERSON_KINDS, self._possessive(word, low, end)))
        return sorted(refs, key=lambda r: r.start)

    def _unanchored_pronouns(self, low: str, probe: MaskResult) -> list[tuple[int, int, str]]:
        """Pronouns with no person named before them in this question (those refer within it: "Mary Jones and her
        room"). The k-th occurrence of a pronoun is the same word in the original and the masked text."""
        masked = probe.for_model.lower()
        anchored: dict[str, list[bool]] = {}
        seen_person = False
        for m in re.finditer(_PLACEHOLDER.pattern + r"|" + _WORD.pattern, masked):
            word = m.group(0)
            if _PLACEHOLDER.fullmatch(word):
                seen_person = True
            elif word in self.pronouns:
                anchored.setdefault(word, []).append(seen_person)
        out: list[tuple[int, int, str]] = []
        count: dict[str, int] = {}
        for m in _WORD.finditer(low):
            word = m.group(0)
            if word not in self.pronouns:
                continue
            i = count.get(word, 0)
            count[word] = i + 1
            flags = anchored.get(word) or []
            if i < len(flags) and not flags[i]:
                out.append((m.start(), m.end(), word))
        return out

    def _possessive(self, word: str, low: str, end: int) -> bool:
        if word in self.possessives:
            return True
        if word != "her":
            return False
        nxt = _WORD.search(low, end)
        between = low[end : nxt.start()] if nxt else low[end:]
        if nxt is None or re.search(r"[?.!,;:]", between):
            return False  # "tell me about her?"
        return nxt.group(0) not in self.object_followers  # "her room" → possessive; "call her today" → object

    # ------------------------------------------------------------------ 06-08 look back, revalidate, decide
    def bind(self, question: str, probe: MaskResult, index: EntityIndex | None,
             window: list[RecentTurn] | None) -> Binding:  # fmt: skip
        """`window`: the look-back turns, newest first; None = memory is unavailable."""
        refs = self.detect(question, probe)
        if not refs:
            return Binding()
        wanted = frozenset().union(*(r.kinds for r in refs))
        records = wanted - PERSON_KINDS
        if records:  # "that ride": v1 binds people only
            name = next(n for e, n in self.collection_nouns.values() if e in records)
            return Binding(message=f"Which {name} do you mean? Please describe it, for example with the resident's "
                                   "name and the date.")  # fmt: skip
        who = RESIDENT_WHO_MESSAGE if wanted == {"resident"} else STAFF_WHO_MESSAGE if wanted == {"staff"} else WHO_MESSAGE
        if window is None:
            return Binding(message=UNAVAILABLE_MESSAGE)
        for turn in window:
            count = sum(turn.payload.mention_counts.get(k, 0) for k in wanted)
            if count == 0:
                continue  # this turn was about nobody of that kind: look further back
            fits = [m for m in turn.payload.mentions if m.kind in wanted]
            visible = [m for m in fits if index is not None and still_visible(m, index)]
            if count == 1 and len(fits) == 1:
                if not visible:  # gone from the caller's view since: never reused, never named
                    return Binding(message=who)
                return Binding(question=rewrite(question, refs, visible[0].label), bound=[visible[0].as_dict()])
            if not visible:
                return Binding(message=who)
            labels = list(dict.fromkeys(m.label for m in visible))[:MAX_OPTIONS]
            listed = ", ".join(labels[:-1]) + f" or {labels[-1]}" if len(labels) > 1 else labels[0]
            return Binding(message=f"Who do you mean: {listed}?",
                           options=[{"label": label, "query": rewrite(question, refs, label)} for label in labels])  # fmt: skip
        return Binding(message=who)


def still_visible(mention: Mention, index: EntityIndex) -> bool:
    """The mentioned record is still among what the caller may see right now (step 07)."""
    if mention.kind == "resident":
        return mention.key.upper() in index.display_by_id
    if mention.kind == "staff":
        name, _, designation = mention.key.partition("|")
        return index.has_staff(name, designation or None)
    return False


def rewrite(question: str, refs: list[BackReference], label: str) -> str:
    """The question with every back-reference replaced by the name ("her room" → "Mary Jones's room")."""
    out = question
    for r in sorted(refs, key=lambda r: r.start, reverse=True):
        out = out[: r.start] + (f"{label}'s" if r.possessive else label) + out[r.end :]
    return out
