"""The transport: content-type and size checks, redirects, retries, rate limiting."""

import httpx
import pytest

from shopsage.scraper import fetching
from shopsage.scraper.fetching import USER_AGENT, FetchError, HttpFetcher, RateLimiter


class Sleeps:
    """Records requested sleeps instead of waiting."""

    def __init__(self):
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def fetcher_for(handler, sleep=None):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, HttpFetcher(client, sleep=sleep or Sleeps())


async def test_returns_html_with_user_agent_and_final_url_after_redirect():
    seen_agents = []

    def handler(request):
        seen_agents.append(request.headers["user-agent"])
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://example.com/new"})
        return httpx.Response(
            200,
            text="<p>hi</p>",
            headers={"content-type": "text/html; charset=utf-8", "last-modified": "yesterday"},
        )

    client, fetcher = fetcher_for(handler)
    async with client:
        page = await fetcher.fetch_page("https://example.com/old")
    assert page.html == "<p>hi</p>"
    assert page.final_url == "https://example.com/new"
    assert page.last_modified == "yesterday"
    assert seen_agents == [USER_AGENT, USER_AGENT]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, text="missing", headers={"content-type": "text/html"}),
        httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}),
        httpx.Response(
            200, text="x", headers={"content-type": "text/html", "content-length": "99999999"}
        ),
    ],
)
async def test_non_pages_are_none_not_errors(response):
    client, fetcher = fetcher_for(lambda request: response)
    async with client:
        assert await fetcher.fetch_page("https://example.com/x") is None


async def test_enforces_size_on_bytes_actually_received(monkeypatch):
    monkeypatch.setattr(fetching, "MAX_BYTES", 10)
    client, fetcher = fetcher_for(
        lambda request: httpx.Response(200, text="x" * 50, headers={"content-type": "text/html"})
    )
    async with client:
        assert await fetcher.fetch_page("https://example.com/x") is None


async def test_missing_content_type_is_treated_as_html():
    client, fetcher = fetcher_for(lambda request: httpx.Response(200, content=b"<p>ok</p>"))
    async with client:
        assert (await fetcher.fetch_page("https://example.com/x")).html == "<p>ok</p>"


async def test_retries_transient_status_then_succeeds():
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(503, headers={"retry-after": "4"})
        return httpx.Response(200, text="<p>ok</p>", headers={"content-type": "text/html"})

    sleeps = Sleeps()
    client, fetcher = fetcher_for(handler, sleeps)
    async with client:
        page = await fetcher.fetch_page("https://example.com/x")
    assert page is not None
    assert len(attempts) == 3
    assert sleeps.calls == [4.0, 4.0]  # the server's Retry-After was honoured


async def test_network_errors_retry_then_raise_fetch_error():
    attempts = []

    def handler(request):
        attempts.append(1)
        raise httpx.ConnectError("connection refused", request=request)

    sleeps = Sleeps()
    client, fetcher = fetcher_for(handler, sleeps)
    async with client:
        with pytest.raises(FetchError):
            await fetcher.fetch_page("https://example.com/x")
        # Support files never raise: absent is absent.
        assert await fetcher.fetch_text("https://example.com/robots.txt") is None
    assert len(attempts) == 6
    assert sleeps.calls[:2] == [1.0, 2.0]  # exponential backoff


async def test_rate_limiter_spaces_requests():
    now = [100.0]
    sleeps = Sleeps()
    limiter = RateLimiter(2, sleep=sleeps, clock=lambda: now[0])

    await limiter.acquire()  # first request goes immediately
    await limiter.acquire()  # same instant: must wait half a second
    now[0] += 5  # a long pause means no wait
    await limiter.acquire()
    assert sleeps.calls == [0.5]
