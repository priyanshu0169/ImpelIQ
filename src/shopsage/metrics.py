"""
Prometheus metrics, published at GET /metrics (when METRICS_ENABLED=true).

The most useful one is `assistant_turns_total{outcome=...}`: an assistant that
answers "I don't know" to everything returns HTTP 200 just like a healthy one.
Only counting *grounded* vs *no_answer* turns tells the two apart.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

# A private registry, so only our metrics are exposed (not every library's).
REGISTRY = CollectorRegistry()

http_requests = Counter(
    "http_requests_total",
    "HTTP requests by route and status",
    ["route", "method", "status"],
    registry=REGISTRY,
)
http_duration = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration",
    ["route", "method"],
    registry=REGISTRY,
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
assistant_turns = Counter(
    "assistant_turns_total",
    "Assistant turns by outcome: grounded | no_answer | conversational | failed | abandoned",
    ["outcome", "streamed"],
    registry=REGISTRY,
)
assistant_turn_duration = Histogram(
    "assistant_turn_duration_seconds",
    "Whole-turn latency",
    ["streamed"],
    registry=REGISTRY,
    buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60),
)
# NOTE: despite its name this measures request start -> first answer text event, i.e.
# retrieval included (and the canned no-answer text counts). Kept unchanged for existing
# dashboards; the model's own TTFT is `assistant_model_time_to_first_token_seconds`.
time_to_first_token = Histogram(
    "assistant_time_to_first_token_seconds",
    "What a streaming customer waits for",
    registry=REGISTRY,
    buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 12, 20),
)
# The answering model's own latency: answer stream requested -> first generated text.
# Observed once per model answer (not for no-answer turns, where the model is not
# called). No labels: nothing about the query, user, URL or document is recorded.
model_time_to_first_token = Histogram(
    "assistant_model_time_to_first_token_seconds",
    "Answering model: stream requested to first generated text",
    registry=REGISTRY,
    buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20),
)
retrieval_stage_duration = Histogram(
    "retrieval_stage_duration_seconds",
    "Latency of each retrieval stage",
    ["stage"],
    registry=REGISTRY,
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8),
)
llm_tokens = Counter(
    "llm_tokens_total", "Tokens used by the answering model", ["model", "kind"], registry=REGISTRY
)
requests_rejected = Counter(
    "requests_rejected_total",
    "Refused requests: rate_limited | at_capacity",
    ["reason"],
    registry=REGISTRY,
)
