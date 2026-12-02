"""
The HTTP API, built with FastAPI.

Public endpoints (wire-compatible with the original Node.js backend, so the existing
browser widget and WordPress plugin work unchanged):

    GET  /v1/config        widget configuration (names, copy, colours)
    POST /v1/chat          ask a question, get the whole answer
    POST /v1/chat/stream   the same, streamed as Server-Sent Events

Operational endpoints:

    GET  /health           liveness  - is the process up?
    GET  /health/ready     readiness - can it answer? (Qdrant, knowledge base, history store)
    GET  /health/info      which site profile and techniques are active (no secrets)
    GET  /metrics          Prometheus metrics (token-protected, off by default)
    GET  /widget/...       the browser widget bundle
    GET  /admin            chat playground, evaluation dashboard, vector explorer (password)
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from shopsage import __version__, metrics
from shopsage.api.errors import (
    NotFound,
    PayloadTooLarge,
    RateLimited,
    Unauthorized,
    ValidationFailed,
    envelope,
    install_error_handlers,
    to_app_error,
)
from shopsage.api.rate_limit import ConcurrencyGuard, TokenBucket
from shopsage.logging_setup import configure_logging, get_logger, request_id_var
from shopsage.services import Services, close_services, get_services
from shopsage.settings import PROJECT_ROOT, get_settings

logger = get_logger(__name__)

MAX_BODY_BYTES = 64 * 1024
KEEPALIVE_SECONDS = 15
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_STARTED = time.time()


# --- Request body --------------------------------------------------------------------


class ChatRequest(BaseModel):
    # Unknown fields are rejected: they are a client bug or an attempt to smuggle a
    # parameter into the model call.
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    conversationId: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")  # noqa: N815 - wire name

    @field_validator("message")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be empty")
        return value


# --- Application factory ---------------------------------------------------------------


def create_app(services: Services | None = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    services = services or get_services()
    profile = services.profile

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        missing = settings.missing_llm_settings()
        if missing:
            # Fail at boot, not on a customer's first question.
            raise RuntimeError(
                f"Missing required settings: {', '.join(missing)} (see .env.example)"
            )
        logger.info(
            "server ready",
            extra={
                "fields": {
                    "site": profile.identity.site_id,
                    "qdrant": "embedded" if services.store.embedded else "server",
                    "history": settings.conversation_store,
                }
            },
        )
        yield
        await close_services()

    app = FastAPI(
        title="ShopSage RAG API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    install_error_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-Id", "X-Site-Id"],
        expose_headers=["X-Request-Id"],
        allow_credentials=False,  # the API uses no cookies: immune to CSRF by design
    )

    bucket = TokenBucket(settings.rate_limit_max_requests, settings.rate_limit_window_ms / 1000)
    streams = ConcurrencyGuard(
        settings.max_concurrent_streams_per_client, settings.max_concurrent_streams
    )

    def client_key(request: Request) -> str:
        if settings.trust_proxy and (forwarded := request.headers.get("x-forwarded-for")):
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    # --- Middleware: request id, size limit, rate limit, logging, metrics ---------------

    @app.middleware("http")
    async def per_request(request: Request, call_next):
        inbound = request.headers.get("x-request-id", "")
        request_id = inbound if _REQUEST_ID.match(inbound) else str(uuid.uuid4())
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        path = request.url.path
        route = path if path.startswith(("/v1", "/health", "/metrics")) else "/other"
        headers: dict[str, str] = {}
        try:
            if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
                return _error_response(PayloadTooLarge("Request body is larger than 64 kB"))

            # Only the public API is rate limited; health checks never are.
            if (
                path.startswith("/v1")
                and settings.rate_limit_enabled
                and request.method != "OPTIONS"
            ):
                decision = bucket.take(client_key(request))
                headers = {
                    "RateLimit-Limit": str(decision.limit),
                    "RateLimit-Remaining": str(decision.remaining),
                    "RateLimit-Reset": str(decision.reset_seconds),
                }
                if not decision.allowed:
                    metrics.requests_rejected.labels("rate_limited").inc()
                    error = RateLimited(
                        "Too many requests; please slow down",
                        headers={**headers, "Retry-After": str(decision.retry_after)},
                    )
                    return _error_response(error)

            response = await call_next(request)
            for name, value in headers.items():
                response.headers[name] = value
            response.headers["X-Request-Id"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            metrics.http_duration.labels(route, request.method).observe(elapsed)
            request_id_var.reset(token)

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        route = path if path.startswith(("/v1", "/health", "/metrics")) else "/other"
        metrics.http_requests.labels(route, request.method, str(response.status_code)).inc()
        if path.startswith(("/v1", "/health")):
            logger.info(
                f"{request.method} {path}", extra={"fields": {"status": response.status_code}}
            )
        return response

    # --- Health ------------------------------------------------------------------------

    no_store = {"Cache-Control": "no-store"}

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": settings.service_name,
                "version": __version__,
                "uptimeSeconds": round(time.time() - _STARTED),
            },
            headers=no_store,
        )

    @app.get("/health/ready")
    async def ready() -> JSONResponse:
        async def check(name: str, probe) -> dict:
            started = time.perf_counter()
            try:
                await asyncio.wait_for(probe(), timeout=3)
                return {
                    "name": name,
                    "status": "up",
                    "latencyMs": round((time.perf_counter() - started) * 1000),
                }
            except Exception as error:  # noqa: BLE001
                return {"name": name, "status": "down", "error": str(error)[:200]}

        async def knowledge_base() -> None:
            if await services.store.count(profile.identity.site_id) == 0:
                raise RuntimeError("the knowledge base is empty (run: shopsage ingest)")

        # The LLM gateway is deliberately NOT probed: it is metered, and a readiness
        # check that bills per call, every few seconds, forever, is a bill nobody agreed to.
        checks = await asyncio.gather(
            check("qdrant", services.store.ping),
            check("knowledge-collection", knowledge_base),
            check("conversation-store", services.conversations.ping),
        )
        healthy = all(item["status"] == "up" for item in checks)
        return JSONResponse(
            {
                "status": "ok" if healthy else "degraded",
                "service": settings.service_name,
                "checks": list(checks),
            },
            status_code=200 if healthy else 503,
            headers=no_store,
        )

    @app.get("/health/info")
    async def info() -> JSONResponse:
        retrieval = profile.retrieval
        return JSONResponse(
            {
                "service": settings.service_name,
                "environment": settings.app_env,
                "site": {
                    "siteId": profile.identity.site_id,
                    "companyName": profile.identity.company_name,
                    "assistantName": profile.identity.assistant_name,
                },
                "localization": profile.localization.model_dump(by_alias=True),
                "enabledFeatures": [
                    name for name, on in profile.features.model_dump(by_alias=True).items() if on
                ],
                "retrieval": {
                    "queryRewriting": retrieval.query_rewriting,
                    "multiQuery": retrieval.multi_query,
                    "hybridSearch": retrieval.hybrid_search,
                    "metadataFiltering": retrieval.metadata_filtering,
                    "reranking": retrieval.reranking,
                    "contextCompression": retrieval.context_compression,
                    "chunkingStrategy": profile.ingestion.chunking_strategy,
                },
            },
            headers=no_store,
        )

    # --- Public API ----------------------------------------------------------------------

    @app.get("/v1/config")
    async def widget_config() -> JSONResponse:
        identity, prompts, branding = profile.identity, profile.prompts, profile.branding
        body = {
            "assistantName": identity.assistant_name,
            "companyName": identity.company_name,
            "locale": profile.localization.locale,
            "welcomeMessage": profile.render(prompts.welcome_message),
            "fallbackMessage": profile.render(prompts.fallback_message),
            "quickReplies": [profile.render(reply) for reply in prompts.quick_replies],
            "branding": branding.model_dump(by_alias=True, exclude_none=True),
            "limits": {"maxUserMessageLength": profile.conversation.max_user_message_length},
            "features": {"streaming": profile.features.streaming},
        }
        if identity.support_url:
            body["supportUrl"] = identity.support_url
        return JSONResponse(body, headers={"Cache-Control": "public, max-age=300, must-revalidate"})

    def validated(body: ChatRequest) -> ChatRequest:
        limit = profile.conversation.max_user_message_length
        if len(body.message) > limit:
            raise ValidationFailed(
                f"message must be at most {limit} characters", details={"field": "message"}
            )
        return body

    @app.post("/v1/chat")
    async def chat(body: ChatRequest) -> JSONResponse:
        body = validated(body)
        reply = await services.assistant.chat(body.message, body.conversationId)
        return JSONResponse(reply.to_wire())

    @app.post("/v1/chat/stream")
    async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        if not profile.features.streaming:
            raise NotFound("Streaming is not enabled for this site")
        body = validated(body)
        release = streams.acquire(client_key(request))  # 429 / 503 before the stream opens
        events = services.assistant.chat_stream(body.message, body.conversationId)
        return StreamingResponse(
            _sse(events, release),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    # --- Metrics ----------------------------------------------------------------------------

    if settings.metrics_enabled:

        @app.get("/metrics")
        async def prometheus(request: Request) -> Response:
            expected = f"Bearer {settings.metrics_token.get_secret_value()}"
            if request.headers.get("authorization") != expected:
                raise Unauthorized("Missing or invalid credentials")
            return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # --- Static widget + admin UI -------------------------------------------------------------

    widget_dir = PROJECT_ROOT / "static" / "widget"
    if widget_dir.exists():
        app.mount("/widget", StaticFiles(directory=widget_dir), name="widget")

    if settings.admin_enabled:
        import gradio as gr

        from shopsage.ui.dashboard import DASHBOARD_CSS, THEME, build_dashboard

        password = settings.admin_password.get_secret_value()
        app = gr.mount_gradio_app(
            app,
            build_dashboard(services),
            path="/admin",
            auth=(settings.admin_username, password) if password else None,
            theme=THEME,
            css=DASHBOARD_CSS,
            footer_links=[],
        )

        @app.get("/", include_in_schema=False)
        async def root() -> RedirectResponse:
            return RedirectResponse("/admin")

    return app


async def _sse(events: AsyncIterator[dict], release) -> AsyncIterator[str]:
    """
    Turn assistant events into Server-Sent Events, with a keepalive comment every
    15 seconds so proxies don't close a quiet connection mid-answer.

    A producer task reads events into a queue; this generator waits on the queue with
    a timeout. (Timing out directly on the event iterator would cancel it mid-answer.)
    """
    queue: asyncio.Queue = asyncio.Queue()
    done = object()

    async def produce() -> None:
        try:
            async for event in events:
                await queue.put(event)
        except Exception as error:  # noqa: BLE001 - reported to the client as an `error` event
            await queue.put(error)
        finally:
            await queue.put(done)

    producer = asyncio.create_task(produce())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_SECONDS)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if item is done:
                break
            if isinstance(item, Exception):
                logger.error("stream failed after it began", exc_info=item)
                yield _event("error", envelope(to_app_error(item)))
                break
            yield _event(item["type"], _wire(item))
    finally:
        producer.cancel()  # the client disconnected: stop generating (and paying for) tokens
        release()


def _wire(event: dict) -> dict:
    kind = event["type"]
    if kind == "start":
        return {"conversationId": event["conversationId"], "messageId": event["messageId"]}
    if kind == "tool":
        return {"name": event["name"], "phase": event["phase"]}
    if kind == "delta":
        return {"text": event["text"]}
    if kind == "done":
        return event["reply"].to_wire()
    return {key: value for key, value in event.items() if key != "type"}


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _error_response(error) -> JSONResponse:
    headers = {**error.headers, "X-Request-Id": request_id_var.get()}
    return JSONResponse(envelope(error), status_code=error.status, headers=headers)
