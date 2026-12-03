"""Errors of the memory layer. The API maps them to HTTP statuses (app/api/errors.py)."""


class ConversationMemoryError(Exception):
    """Base class of every memory error."""


class MemoryUnavailable(ConversationMemoryError):
    """The memory database or the key service cannot be used right now. Stand-alone questions are still answered;
    a question that points back gets a clarifying question instead of a guess."""


class ConversationBusy(ConversationMemoryError):
    """Another request of the same conversation holds its lease (a double submit, or a retry while the first attempt
    is still running). HTTP 409: the client retries later with the SAME request_id."""


class RequestReused(ConversationMemoryError):
    """A request_id was sent again with a different question. HTTP 422: nothing was executed."""


class TamperedData(ConversationMemoryError):
    """A stored payload failed authentication (changed bytes, or moved to another conversation or turn)."""
