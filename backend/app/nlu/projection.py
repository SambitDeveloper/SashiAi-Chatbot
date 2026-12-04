"""Projection detection: which attributes does the question ask to SEE (as opposed to filter by)?

Shared by the deterministic planner (to build `fields`) and the grounding check (to verify a model plan neither drops
nor invents requested output fields). Configuration only (intent_routes.yaml): the attribute words
(`lookup_attributes`) and the role cues (`projection`).

The role comes from the phrase's position in the sentence, independently for every occurrence, so one attribute can
be both a condition and a projection ("residents in room 101 and show their room numbers"):
  • shown — the phrase follows a display verb or a possessive (articles may sit in between), or continues a list of
    shown attributes ("room and caregiver");
  • a condition — the phrase is directly bound to a value of that attribute ("room 101", "caregiver Sarah Jenkins",
    "age over 80", "admission date last month"); such an occurrence is never shown, whatever precedes it.
"""

import re
from dataclasses import dataclass, field

from app.nlu.grammar import parse_dates, parse_number_ranges

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[,&=:]")


def _inflected(words: list[str]) -> list[str]:
    """Regex parts for a configured phrase. The leading word of a multi-word phrase is a verb in phrasal forms
    ("look after", "moved in", "cares for"), so it matches any of its inflections (looks / looking / looked,
    move / moves / moving); words under four letters and single-word phrases stay exact."""
    parts = [re.escape(w) for w in words]
    head = words[0]
    if len(words) > 1 and head.isalpha() and len(head) >= 4:
        stem = re.sub(r"(?:ing|ed|es|s)$", "", head)
        stem = stem[:-1] if stem.endswith("e") else stem
        forms = ["e", "es", "ed", "ing", "d"] + (["", "s"] if len(stem) >= 4 else [])
        parts[0] = re.escape(stem) + "(?:" + "|".join(f for f in forms if f) + ")" + ("?" if "" in forms else "")
    return parts


def inflected_phrase(phrase: str) -> str:
    """Regex for one configured attribute phrase, its leading verb in any inflection ("moved in" ~ "move in")."""
    return r"\s+".join(_inflected(phrase.split()))


@dataclass
class ProjectionMention:
    attribute: str | None  # None: an identity word ("name", "names") — always shown, but it continues a list
    span: tuple[int, int]
    cue_spans: list[tuple[int, int]] = field(default_factory=list)  # display verb / possessive / joiner words


class ProjectionDetector:
    def __init__(self, routes_config: dict):
        direct = routes_config.get("direct") or {}
        cfg = direct.get("projection") or {}
        self.verbs = [" ".join(str(w).lower().split()) for w in cfg.get("display_verbs") or []]
        self.possessives = {str(w).lower() for w in cfg.get("possessives") or []}
        self.determiners = {str(w).lower() for w in cfg.get("determiners") or []}
        self.joiners = {str(w).lower() for w in cfg.get("joiners") or []}
        self.value_links = {str(w).lower() for w in cfg.get("value_links") or []}
        self.entity_words = {str(w).lower() for w in cfg.get("entity_words") or []}
        self.condition_cues = {str(w).lower() for w in cfg.get("condition_cues") or []}
        words = [(attr, " ".join(str(w).lower().split())) for attr, ws in (direct.get("lookup_attributes") or {}).items() for w in ws]
        # identity words name what every result row already shows (the resident's name); they produce no field but
        # are part of a list of shown attributes ("show the name, age and room")
        words += [(None, " ".join(str(w).lower().split())) for w in cfg.get("identity_words") or []]
        words.sort(key=lambda aw: len(aw[1]), reverse=True)  # longest phrase first ("room number" before "room")
        self.phrases = [
            (attr, re.compile(r"(?<![a-z])" + r"\s+".join(_inflected(w.split())) + r"(?:e?s)?(?![a-z])"))
            for attr, w in words
        ]
        # Closed-class words already configured above (and the clause boundaries of `structure`): they carry no field
        # meaning, so model evidence made only of them justifies no display field. No list of its own.
        clause = ((direct.get("structure") or {}).get("clause_boundaries")) or []
        self.function_words = frozenset(
            {w for verb in self.verbs for w in verb.split()}
            | self.possessives | self.determiners | self.joiners | self.value_links | self.entity_words
            | self.condition_cues | {str(w).lower() for w in clause}
            | {w for attr, phrase in words if attr is None for w in phrase.split()}  # identity words ("name")
        )

    # ------------------------------------------------------------------ public
    def attributed_spans(self, text: str, blocked: list[bool] | None = None) -> list[tuple[str | None, int, int]]:
        """Every attribute phrase in `text` with the field it names, whatever its role (shown or condition), longest
        phrase first so "primary care physician" is one phrase, not "care". Sorted by position."""
        low = text.lower()
        taken = [False] * len(low)
        found: list[tuple[str | None, int, int]] = []
        for attr, pattern in self.phrases:
            for m in pattern.finditer(low):
                s, e = m.span()
                if any(taken[s:e]) or (blocked and any(blocked[s:e])):
                    continue
                found.append((attr, s, e))
                for i in range(s, e):
                    taken[i] = True
        found.sort(key=lambda x: x[1])
        return found

    def scan(self, text: str, blocked: list[bool] | None = None, values: dict[str, list[int]] | None = None):
        """Projection mentions in `text`. `blocked` marks characters that are not attribute words (resident names,
        "no caregiver" missing-value phrases); `values[attribute]` lists start offsets of recognised values of that
        attribute (a phrase directly followed by one is a condition, not a projection)."""
        low = text.lower()
        tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(low)]
        found = self.attributed_spans(text, blocked)

        mentions: list[ProjectionMention] = []
        last_end = -1
        for attr, s, e in found:
            if attr is not None and (
                self._bound_to_value(low, tokens, e, (values or {}).get(attr, [])) or self._condition_follows(tokens, e)
            ):
                last_end = -1  # a condition interrupts a list of shown attributes
                continue
            cues = self._cue_before(low, tokens, s, last_end)
            if cues is not None:
                mentions.append(ProjectionMention(attr, (s, e), cues))
                last_end = e
            else:
                last_end = -1
        return mentions

    # ------------------------------------------------------------------ helpers
    def _bound_to_value(self, low: str, tokens, end: int, value_starts: list[int]) -> bool:
        if not value_starts:
            return False
        pos = end
        for word, s, e in tokens:
            if s < end:
                continue
            if s in value_starts:
                return True
            if word in self.value_links:
                pos = e
                continue
            break
        return pos in value_starts or any(abs(v - pos) <= 1 for v in value_starts)

    def _cue_before(self, low: str, tokens, start: int, last_end: int) -> list[tuple[int, int]] | None:
        """The cue words that make the phrase starting at `start` a projection, or None."""
        before = [t for t in tokens if t[2] <= start]
        cues: list[tuple[int, int]] = []
        i = len(before) - 1
        # walk back over determiners, possessives and the entity word used as a modifier ("the resident names")
        while i >= 0 and (
            before[i][0] in self.determiners | self.possessives | self.entity_words or self._entity_possessive(before[i][0])
        ):
            cues.append((before[i][1], before[i][2]))
            # "their room numbers", "each resident's room" (a possessive is a cue by itself)
            if before[i][0] in self.possessives or self._entity_possessive(before[i][0]):
                return [*cues, *self._verb_ending_at(before, i - 1)]
            i -= 1
        if i < 0:
            return None
        word, s, e = before[i]
        verb = self._verb_ending_at(before, i)  # "show the room", "along with caregivers"
        if verb:
            return [*cues, *verb]
        if word in self.joiners and last_end >= 0 and last_end <= s:  # "room and caregiver"
            return [*cues, (s, e)]
        return None


    def _entity_possessive(self, word: str) -> bool:
        """'resident's' (the tokenizer keeps "'s"; "residents'" arrives as "residents", a modifier)."""
        return word.endswith("'s") and word[:-2] in self.entity_words

    def _condition_follows(self, tokens, end: int) -> bool:
        """The attribute is directly followed by a condition cue ("room numbers starting with A")."""
        nxt = next((w for w, s, _ in tokens if s >= end), None)
        return nxt in self.condition_cues

    def _verb_ending_at(self, tokens, i: int) -> list[tuple[int, int]]:
        """Spans of the display verb whose last word is tokens[i] (longest verb first), or []."""
        for verb in sorted(self.verbs, key=lambda v: len(v.split()), reverse=True):
            vw = verb.split()
            if i - len(vw) + 1 >= 0 and [t[0] for t in tokens[i - len(vw) + 1 : i + 1]] == vw:
                return [(t[1], t[2]) for t in tokens[i - len(vw) + 1 : i + 1]]
        return []


def value_spans(question: str, index, today=None, dates=None, numbers=None) -> dict[str, list[tuple[int, int]]]:
    """Character spans of recognised attribute values in the question, per attribute. Values come from the live
    vocabulary and the date/number grammar, never from fixed lists."""
    low = question.lower()
    out: dict[str, list[tuple[int, int]]] = {}

    def add(attr: str, text: str) -> None:
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(text.lower()) + r"(?![a-z0-9])", low):
            out.setdefault(attr, []).append(m.span())

    for text in index.mentioned_caregivers(question):
        add("primary_caregiver", text)
    for text in index.mentioned_wings(question):  # the text as written ("FACILITY_12")
        add("facility", text)
    for status in index.statuses:
        add("status", status)
    for care in index.care_types:
        add("care_type", care.replace("_", " "))
    for g in ("female", "male", "other"):
        add("gender", g)
    for m in re.finditer(r"(?<![a-z0-9])[a-z]{0,3}-?\d[\w-]*", low):  # room-like tokens: "101", "mc-101"
        out.setdefault("room_number", []).append(m.span())
    for n in numbers if numbers is not None else parse_number_ranges(low):
        out.setdefault("age", []).append((n.start, n.end))
    for d in dates if dates is not None else (parse_dates(low, today) if today else []):
        for attr in ("admission_date", "discharge_date", "created_date"):
            out.setdefault(attr, []).append((d.start, d.end))
    return out


def value_starts(question: str, index, today=None, dates=None, numbers=None) -> dict[str, list[int]]:
    """Start offsets of recognised attribute values in the question, per attribute (for the condition/projection
    decision)."""
    spans = value_spans(question, index, today=today, dates=dates, numbers=numbers)
    return {attr: [s for s, _ in found] for attr, found in spans.items()}
