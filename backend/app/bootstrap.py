"""Builds the application's components from Settings: data source, model client and semantic plan cache.

Each builder constructs exactly what the configuration asks for; app/main.py wires them into the service at startup.
"""

import logging

from app.core.config import Settings
from app.data.repository import ResidentRepository
from app.llm.translator import QueryTranslator
from app.nlu.topic_gate import TopicGate

log = logging.getLogger(__name__)


def build_repository(settings: Settings) -> ResidentRepository:
    """Answers always come from our snf_mcp server's tools; the in-memory test data is refused outside tests."""
    if settings.data_source == "memory":
        if settings.environment != "test":
            raise RuntimeError("DATA_SOURCE=memory is for tests only. Set DATA_SOURCE=mcp and SNF_MCP_*.")
        from app.data.memory_repository import MemoryResidentRepository

        return MemoryResidentRepository()
    from app.data.snf_mcp_repository import SnfMcpRepository

    # the access token and facility come from the UI with every request (api/routes.py forward_credentials)
    return SnfMcpRepository(settings.snf_mcp_url, settings.snf_mcp_timeout_seconds,
                            log_responses=settings.snf_mcp_log_responses)  # fmt: skip


def build_translator(settings: Settings) -> QueryTranslator | None:
    """The model client for LLM_PROVIDER: "local" = Qwen on llama-server (private network), "bedrock" = Gemma 4 on AWS
    Bedrock (bedrock-mantle). Exactly one is built; there is no fallback from one to the other."""
    if not settings.llm_enabled:
        log.warning("LLM_ENABLED=false: only questions the deterministic planner resolves will be answered")
        return None
    if settings.llm_provider == "bedrock":
        from app.llm.bedrock_translator import BedrockTranslator

        return BedrockTranslator(settings)
    from app.llm.qwen_translator import QwenTranslator

    return QwenTranslator(settings)


def build_topic_gate(settings: Settings) -> TopicGate | None:
    """The local topic check (off when TOPIC_GATE_ENABLED=false)."""
    if not settings.topic_gate_enabled:
        return None
    return TopicGate(settings.topic_gate_margin, model_name=settings.topic_gate_model,
                     cache_dir=settings.topic_gate_cache_dir)  # fmt: skip


def build_intent_router(settings: Settings):
    """The semantic intent router (off unless SEMANTIC_ROUTER_ENABLED)."""
    if not settings.semantic_router_enabled:
        return None
    from app.nlu.intent_router import DEFAULT_ROUTES_FILE, SemanticIntentRouter

    return SemanticIntentRouter(
        settings.semantic_router_routes_file or DEFAULT_ROUTES_FILE, cache_dir=settings.topic_gate_cache_dir
    )


def build_semantic_cache(settings: Settings, topic_gate: TopicGate | None):
    """The semantic plan template cache (off unless PLAN_CACHE_ENABLED). Uses its own Atlas connection string and the
    topic gate's already-loaded BGE model (a private instance of the same model only when the gate is disabled)."""
    if not settings.plan_cache_enabled:
        return None
    from app.engine.semantic_cache import AtlasTemplateStore, SemanticPlanCache
    from app.nlu.topic_gate import FastEmbedEmbedder

    own: list = []

    def embedder():
        if topic_gate is not None and topic_gate.embedder is not None:
            return topic_gate.embedder
        if not own:
            own.append(FastEmbedEmbedder(settings.topic_gate_model, settings.topic_gate_cache_dir))
        return own[0]

    store = AtlasTemplateStore(
        settings.plan_cache_mongodb_uri,
        settings.plan_cache_database,
        settings.plan_cache_collection,
        settings.plan_cache_vector_index,
        settings.plan_cache_timeout_seconds,
        ttl_seconds=settings.plan_cache_ttl_hours * 3600,
    )
    log.info(
        "semantic plan cache enabled",
        extra={"database": settings.plan_cache_database, "collection": settings.plan_cache_collection,
               "index": settings.plan_cache_vector_index, "threshold": settings.plan_cache_similarity_threshold},
    )  # fmt: skip
    return SemanticPlanCache(
        store,
        embedder,
        threshold=settings.plan_cache_similarity_threshold,
        top_k=settings.plan_cache_top_k,
        max_candidates=settings.plan_cache_max_candidates,
        timeout_s=settings.plan_cache_timeout_seconds,
        embedding_model=settings.topic_gate_model,
        store_templates=settings.plan_cache_store_templates,
    )
