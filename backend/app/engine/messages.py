"""The backend's own wording for answers that are not data: refusals, clarifications and declined questions.

Every message the user reads when no data answer is possible is written here, never by a model."""

from typing import Any

from app.nlu import placeholders as ph

NOT_SUPPORTED_MESSAGE = "That isn't supported yet: the Care App does not provide this data to the assistant."


GATE_MESSAGE = (
    "That doesn't look like a question about residents. I can help with resident counts, status, care type, "
    "facility, room, caregiver, age and admission or discharge dates."
)


OR_ACROSS_FIELDS_MESSAGE = (
    "I can't combine conditions on different fields with OR in one question. Please ask them separately, e.g. "
    "'How many residents have no caregiver?' and 'How many residents have no room?'."
)


MODEL_DECLINED_MESSAGE = (
    "I couldn't work out a safe way to answer that from the resident records. Please rephrase it, for example: "
    "'active residents in memory care admitted last month' or 'what is <resident name>'s room?'."
)


DECLINED_MESSAGES = {
    "resident": MODEL_DECLINED_MESSAGE,
    "staff": "I couldn't work out a safe way to answer that from the staff records. Please rephrase it, for example: "
    "'what is <staff name>'s designation?' or 'how many active physicians are there?'.",
    "family": "I couldn't work out a safe way to answer that from the family records. Please rephrase it, for example: "
    "'who are <resident name>'s family members?'.",
}


def not_found_message(names: list[str], subject: str = "resident") -> str:
    """A name the user typed matches no one they can see (misspelled, deleted, another facility). Quotes only the user's
    own words, never a candidate with a similar name."""
    who = {"staff": "staff member", "family": "family member"}.get(subject, subject)
    quoted = " or ".join(f'"{n}"' for n in dict.fromkeys(names[:2]))
    return f"I couldn't find a {who} named {quoted}. Please check the spelling or use their full name."


def clarify_message(g) -> str:
    if g.blocking:  # say exactly what cannot be done; a rephrase of the same thing would not help
        return "I can't answer that as asked: " + "; ".join(g.blocking) + "."
    return (
        f"I couldn't map every part of your question safely ({'; '.join(g.problems())}). "
        "Please rephrase it, for example: 'active residents in memory care admitted last month'."
    )


def compile_failure_message(failure: dict | None, mask: Any, subject: str = "resident") -> str:
    """What the user reads when no executable plan is left. Written by the backend; quotes are the user's own words.
    `subject`: who the question is about (resident / staff / family), so the example fits the question."""
    declined = DECLINED_MESSAGES.get(subject) or (
        MODEL_DECLINED_MESSAGE if subject == "resident" else
        f"I couldn't work out a safe way to answer that from the {subject} records. Please rephrase it more simply.")
    if not failure:
        return declined

    def unmask(text: str) -> str:
        return ph.unmask(text, getattr(mask, "all_originals", None) or getattr(mask, "originals", {}) or {})

    quotes = [unmask(q) for q in failure.get("quotes") or []][:2]
    shown = " and ".join(f'"{q}"' for q in quotes)
    if failure.get("capability"):
        return (f"I can't answer that yet: {failure['capability']} isn't supported. You can ask the question without "
                "that part, or split it into simpler questions.")  # fmt: skip
    if failure.get("code") == "declared_ambiguous" and shown:
        return f"Could you clarify what you mean by {shown}? I want to be sure I answer the right question."
    if failure.get("code") == "declared_unsupported" and shown:
        return (f"The {subject} records can't answer {shown}. You can "
                "ask the question without that part, or rephrase it.")  # fmt: skip
    return declined
