"""Exception handlers: every error leaves the API as {"error": "<message for the user>"} with a fitting status."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.data.repository import CallerRefused, DataUnavailable, SessionExpired, SourceUnreachable
from app.engine.messages import NOT_SUPPORTED_MESSAGE
from app.memory.errors import ConversationBusy, RequestReused

log = logging.getLogger(__name__)

SESSION_EXPIRED_MESSAGE = "Your session has expired. Please sign in again."
UNREACHABLE_MESSAGE = "The assistant can't reach the Care App right now. Please try again in a moment."
CALLER_REFUSED_HINT = "Check the selected facility, or ask an administrator for access."
RATE_LIMITED_MESSAGE = "Too many requests. Please wait a moment and try again."
UNHANDLED_MESSAGE = "Something went wrong. Please try again."
BUSY_MESSAGE = "Your previous message is still being answered. Please wait a moment."
REUSED_MESSAGE = "This message id was already used for a different question."


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(_: Request, __: RateLimitExceeded):
        return JSONResponse({"error": RATE_LIMITED_MESSAGE}, status_code=429)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        field_name = ".".join(str(p) for p in first.get("loc", [])[1:]) or "request"
        return JSONResponse({"error": f"{field_name}: {first.get('msg', 'invalid')}"}, status_code=400)

    @app.exception_handler(SessionExpired)
    async def session_expired(_: Request, exc: SessionExpired):  # snf_mcp rejected the access token (401)
        log.warning("access token rejected by the data source", extra={"reason": str(exc)[:300]})
        return JSONResponse({"error": SESSION_EXPIRED_MESSAGE}, status_code=401)

    @app.exception_handler(CallerRefused)
    async def caller_refused(_: Request, exc: CallerRefused):  # snf_mcp refused this user for this facility
        log.warning("caller refused by the data source", extra={"reason": exc.reason[:300]})
        return JSONResponse({"error": f"{exc.reason.rstrip('.')}. {CALLER_REFUSED_HINT}"}, status_code=403)

    @app.exception_handler(SourceUnreachable)
    async def source_unreachable(_: Request, exc: SourceUnreachable):  # snf_mcp down, wrong URL, timeout, 5xx
        log.warning("data source unreachable", extra={"reason": str(exc)[:300]})
        return JSONResponse({"error": UNREACHABLE_MESSAGE}, status_code=503)

    @app.exception_handler(DataUnavailable)
    async def data_unavailable(_: Request, exc: DataUnavailable):  # any route: snf_mcp unreachable, refused or no tool
        log.warning("data not available through MCP: %s", exc)
        return JSONResponse({"error": NOT_SUPPORTED_MESSAGE}, status_code=503)

    @app.exception_handler(ConversationBusy)
    async def conversation_busy(_: Request, exc: ConversationBusy):  # the client retries with the same request_id
        log.info("conversation busy", extra={"reason": str(exc)[:200]})
        return JSONResponse({"error": BUSY_MESSAGE}, status_code=409)

    @app.exception_handler(RequestReused)
    async def request_reused(_: Request, exc: RequestReused):
        return JSONResponse({"error": REUSED_MESSAGE}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse({"error": UNHANDLED_MESSAGE}, status_code=500)
