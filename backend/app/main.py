"""FastAPI application factory and entry point.

Run locally:   uv run uvicorn app.main:app --reload --port 8000

create_app wires the parts together; each part lives in its own module:
  components (data source, model, caches) → app/bootstrap.py
  middleware → app/api/middleware.py · error responses → app/api/errors.py
  routes → app/api/routes.py · built web UI → app/api/frontend.py
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import add_error_handlers
from app.api.frontend import mount_frontend
from app.api.middleware import add_middleware
from app.api.routes import limiter, protected, public
from app.bootstrap import (
    build_intent_router,
    build_memory,
    build_repository,
    build_semantic_cache,
    build_topic_gate,
    build_translator,
)
from app.core.config import Settings, get_settings
from app.core.logging_setup import configure_logging
from app.data.repository import ResidentRepository
from app.engine.service import QueryService
from app.llm.translator import QueryTranslator
from app.nlu.topic_gate import TopicGate

log = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    repo: ResidentRepository | None = None,
    translator: QueryTranslator | None = None,
    gate: TopicGate | None = None,
    use_default_translator: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repository = repo or build_repository(settings)
        await repository.init()
        model = (
            translator if translator is not None else (build_translator(settings) if use_default_translator else None)
        )
        topic_gate = gate if gate is not None else build_topic_gate(settings)
        intent_router = build_intent_router(settings)
        semantic_cache = build_semantic_cache(settings, topic_gate)
        cache_connect_task = None
        if semantic_cache is not None:  # a cold Atlas connection takes seconds: open it before the first question

            async def connect_cache():
                try:
                    await semantic_cache.store.connect()
                    log.info("semantic plan cache connected")
                except Exception as exc:  # questions still work: every lookup is a miss until Atlas is reachable
                    log.warning("semantic plan cache not reachable at startup: %s", type(exc).__name__)

            cache_connect_task = asyncio.create_task(connect_cache())
        service = QueryService(
            repository, model, settings, gate=topic_gate, intent_router=intent_router, semantic_cache=semantic_cache
        )
        await service.start()
        memory = build_memory(settings, service)  # conversation memory (app/memory); None when MEMORY_ENABLED=false
        sweeper_task = None
        if memory is not None:
            from app.memory.sweeper import run_sweeper

            await memory.start()
            sweeper_task = asyncio.create_task(run_sweeper(memory.store, settings.memory_lease_seconds))
        app.state.memory = memory
        # Warm the local model's prompt cache in the background (a cold first read of the prompt takes minutes on a
        # CPU), then keep watching: if llama-server restarts, its cache is empty again and is re-warmed automatically.
        async def warm_and_watch():
            await model.warm_up(service.schema_context(), settings.today())
            await model.keep_warm(service.schema_context, settings.today)

        warm_task = asyncio.create_task(warm_and_watch()) if hasattr(model, "keep_warm") else (
            asyncio.create_task(model.warm_up(service.schema_context(), settings.today())) if hasattr(model, "warm_up") else None
        )  # fmt: skip
        # Load the embedding model in the background: the API is usable at once; until it is ready, questions skip
        # the topic check and the deterministic planner and go to the local model.
        gate_task = asyncio.create_task(topic_gate.start()) if topic_gate and not topic_gate.ready else None
        router_task = asyncio.create_task(intent_router.start()) if intent_router else None
        app.state.settings = settings
        app.state.service = service
        log.info(
            "resident query API started",
            extra={
                "data_source": repository.name,
                "llm": model is not None,
                "provider": getattr(model, "provider", None),
                "model": getattr(model, "model_name", None),
                "llm_server": (getattr(model, "endpoint", None) or settings.llm_server_url) if model is not None else None,
                "topic_check": topic_gate is not None,
                "semantic_router": intent_router is not None,
            },
        )
        yield
        for task in (gate_task, router_task, warm_task, cache_connect_task, sweeper_task):
            if task and not task.done():
                task.cancel()
        await service.stop()
        if memory is not None:
            await memory.stop()
        if semantic_cache is not None:
            await semantic_cache.drain()
            await semantic_cache.store.close()
        if hasattr(model, "close"):
            await model.close()
        await repository.close()

    app = FastAPI(
        title="Care App Resident Query API",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/api/docs" if settings.environment != "production" else None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.limiter = limiter
    app.state.memory = None  # set at startup when MEMORY_ENABLED
    add_middleware(app, settings)
    add_error_handlers(app)
    app.include_router(public)
    app.include_router(protected)
    mount_frontend(app, settings)  # last: its catch-all route must not shadow the API
    return app


app = create_app()
