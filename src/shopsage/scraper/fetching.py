"""
The crawler's transport: polite, bounded HTTP fetching.

This module knows nothing about the site profile. It answers one question per URL -
"what came back?" - and leaves scope decisions (allowed hosts, include/exclude) to
the crawler, which re-checks the final URL after redirects.

Outcomes, and how they are reported:

* A usable page                     -> `FetchedPage`
* Not a page to ingest (404, a PDF,
  a body too large to be prose)     -> `None`. A routine outcome of crawling, not a failure.
* The server could not be reached
  even after retries                -> `FetchError`. The crawler counts it as a failed page;
                                       if *every* request fails it gives up on the run.
"""

from __future__ import annotations

import asyncio
import codecs
import time
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx

from shopsage.logging_setup import get_logger

logger = get_logger(__name__)

# Identifies the crawler, so a site operator can find us in their logs - and block us
# in robots.txt with a group for "ShopSageBot" if they want to.
USER_AGENT = "ShopSageBot/1.0 (+https://github.com/shopsage)"

# A total budget per request (connect + headers + body), not just per socket read:
# a server that drips one byte a second must not stall the whole crawl.
REQUEST_TIMEOUT_SECONDS = 15.0

# A page larger than this is a download, a data dump or a mistake, not prose.
MAX_BYTES = 5_000_000

MAX_REDIRECTS = 10

# Content types worth parsing as a page.
HTML_TYPES = ("text/html", "application/xhtml+xml")

# Statuses that mean "try again shortly", not "this page does not exist".
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
MAX_ATTEMPTS = 3  # the first try plus two retries
RETRY_BASE_DELAY_SECONDS = 1.0  # 1s, then 2s
MAX_RETRY_DELAY_SECONDS = 30.0  # never let a Retry-After header park the crawl for hours

Sleep = Callable[[float], Awaitable[None]]


class FetchError(Exception):
    """The server could not be reached (network error or timeout), even after retries."""


@dataclass(frozen=True)
class FetchedPage:
    html: str
    # After redirects, so a page reached by two paths is stored once, under the
    # location the server considers authoritative.
    final_url: str
    last_modified: str | None = None


class RateLimiter:
    """
    Space requests at least `1 / requests_per_second` seconds apart.

    Politeness is not optional: a crawler is an unannounced visitor to someone's
    production website, and an impolite one gets its IP blocked.

    A minimum interval rather than a token bucket, on purpose: a bucket allows a
    burst, and a burst is exactly what a small server cannot absorb.
    """

    def __init__(
        self,
        requests_per_second: float,
        *,
        sleep: Sleep = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval = 1.0 / requests_per_second
        self._sleep = sleep
        self._clock = clock
        self._next_allowed_at = 0.0

    async def acquire(self) -> None:
        """Wait until the next request may go out."""
        now = self._clock()
        wait = self._next_allowed_at - now
        # Scheduled from the slot, not from when the response finished, so a slow
        # response does not add its own latency to the gap before the next request.
        self._next_allowed_at = max(now, self._next_allowed_at) + self.interval
        if wait > 0:
            await self._sleep(wait)


class _RejectAllCookies(DefaultCookiePolicy):
    """Never store a cookie: every page is fetched as a first-time anonymous visitor."""

    def set_ok(self, cookie, request) -> bool:
        return False


def create_http_client() -> httpx.AsyncClient:
    """
    The HTTP client a real crawl uses.

    Cookies are refused so a crawl is stateless: a session cookie set by one page
    would otherwise change what the next page shows (a cart, a consent state, an A/B
    variant). Response headers can be up to 100 KiB in httpx (the h11 default the
    Node.js version had to raise from 16 KiB), which comfortably covers sites with
    huge consent-manager cookies.
    """
    return httpx.AsyncClient(
        headers={"user-agent": USER_AGENT},
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS),
        cookies=CookieJar(policy=_RejectAllCookies()),
    )


@dataclass(frozen=True)
class _Body:
    """A successful (2xx) response, read in full within the size limit."""

    content: bytes
    final_url: str
    encoding: str
    last_modified: str | None


class HttpFetcher:
    """
    Fetches pages and support files (robots.txt, sitemaps) through one client.

    `limiter` is attached by the crawler once robots.txt has been read - a site's
    own Crawl-delay may require a slower rate than the profile configured. While it
    is None (only for the robots.txt requests themselves) requests are not spaced.
    """

    def __init__(self, client: httpx.AsyncClient, *, sleep: Sleep = asyncio.sleep) -> None:
        self._client = client
        self._sleep = sleep
        self.limiter: RateLimiter | None = None

    async def fetch_page(self, url: str) -> FetchedPage | None:
        """Fetch one HTML page. None = not a page to ingest; raises FetchError if unreachable."""
        body = await self._download(
            url, headers={"accept": "text/html,application/xhtml+xml"}, require_html=True
        )
        if body is None:
            return None
        return FetchedPage(
            html=body.content.decode(body.encoding, errors="replace"),
            final_url=body.final_url,
            last_modified=body.last_modified,
        )

    async def fetch_text(self, url: str) -> str | None:
        """
        Fetch a support file such as robots.txt or a sitemap. Never raises.

        Any failure means "absent": a site with no robots.txt answers 404, and that
        means "no restrictions", not "stop". Gzipped sitemaps (`sitemap.xml.gz`) are
        decompressed transparently.
        """
        try:
            body = await self._download(url, headers={}, require_html=False)
        except FetchError:
            return None
        if body is None:
            return None
        content = body.content
        if content[:2] == b"\x1f\x8b":  # the gzip magic number
            content = _gunzip_bounded(content)
            if content is None:
                logger.debug(
                    "support file could not be decompressed", extra={"fields": {"url": url}}
                )
                return None
        return content.decode(body.encoding, errors="replace")

    # --- Internals -----------------------------------------------------------------

    async def _download(self, url: str, *, headers: dict, require_html: bool) -> _Body | None:
        """GET with retries for transient failures. None = answered, but not usable."""
        request_headers = {"user-agent": USER_AGENT, **headers}
        attempt = 0
        while True:
            attempt += 1
            if self.limiter is not None:
                await self.limiter.acquire()  # retries are requests too, and are spaced
            try:
                async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
                    async with self._client.stream(
                        "GET", url, headers=request_headers, follow_redirects=True
                    ) as response:
                        retryable = response.status_code in RETRYABLE_STATUSES
                        if not retryable or attempt >= MAX_ATTEMPTS:
                            return await _read(response, url, require_html=require_html)
                        delay = _retry_delay(attempt, response.headers.get("retry-after"))
                        reason = f"status {response.status_code}"
            except (httpx.TransportError, TimeoutError) as error:
                # DNS failure, refused connection, reset socket, timeout: transient
                # enough to be worth another attempt.
                if attempt >= MAX_ATTEMPTS:
                    raise FetchError(f"{url} is unreachable: {_describe(error)}") from error
                delay = _retry_delay(attempt, None)
                reason = _describe(error)
            except httpx.HTTPError as error:
                # Too many redirects, an undecodable body: the server answered, but
                # not with a page. Retrying would get the same answer.
                _log_not_usable(url, _describe(error))
                return None

            logger.debug(
                "retrying request",
                extra={
                    "fields": {"url": url, "attempt": attempt, "reason": reason, "delay": delay}
                },
            )
            await self._sleep(delay)


async def _read(response: httpx.Response, url: str, *, require_html: bool) -> _Body | None:
    if not response.is_success:
        _log_not_usable(url, f"status {response.status_code}")
        return None

    content_type = response.headers.get("content-type", "").lower()
    # An absent content-type is treated as HTML: some CMSs omit it, and the parser
    # copes with whatever arrives.
    if require_html and content_type and not any(kind in content_type for kind in HTML_TYPES):
        _log_not_usable(url, f"content-type {content_type}")
        return None

    declared = response.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BYTES:
        _log_not_usable(url, "declared too large")
        return None

    # Content-Length is a hint a server may omit or lie about, so the limit is also
    # enforced on the bytes actually received - one misbehaving endpoint must not be
    # able to exhaust memory.
    chunks: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > MAX_BYTES:
            _log_not_usable(url, "body too large")
            return None
        chunks.append(chunk)

    return _Body(
        content=b"".join(chunks),
        final_url=str(response.url),
        encoding=_encoding_of(response),
        last_modified=response.headers.get("last-modified"),
    )


def _encoding_of(response: httpx.Response) -> str:
    """The charset the server declared, if it is a real codec; UTF-8 otherwise."""
    declared = response.charset_encoding
    if declared:
        try:
            return codecs.lookup(declared).name
        except LookupError:
            pass
    return "utf-8"


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    """Exponential backoff, or the server's own Retry-After when it gave one."""
    delay = RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1)
    if retry_after:
        requested = _parse_retry_after(retry_after.strip())
        if requested is not None:
            delay = requested
    return max(0.0, min(delay, MAX_RETRY_DELAY_SECONDS))


def _parse_retry_after(value: str) -> float | None:
    # Either a number of seconds or an HTTP date.
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return (when - datetime.now(UTC)).total_seconds()


def _gunzip_bounded(content: bytes) -> bytes | None:
    """Decompress gzip without letting a "zip bomb" expand past MAX_BYTES."""
    try:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        result = decompressor.decompress(content, MAX_BYTES + 1)
    except zlib.error:
        return None
    return None if len(result) > MAX_BYTES else result


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _log_not_usable(url: str, reason: str) -> None:
    logger.debug("response not usable", extra={"fields": {"url": url, "reason": reason}})
