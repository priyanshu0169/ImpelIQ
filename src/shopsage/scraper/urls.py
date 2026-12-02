"""
URL handling for the crawler: normalisation, scope filtering and classification.

Everything here is a pure function of strings, so it is cheap to test and has no
view of the network.

Normalisation exists because a crawler that skips it visits one page many times:
`/help`, `/help/`, `/help#top` and `/help?utm_source=x` are four strings and one
page. On a site with a tracking parameter in every internal link, that is the
difference between crawling 200 pages and spending `max_pages` on 200 copies of the
homepage.

The rules mirror the browser URL parser (WHATWG) that the original Node.js crawler
used, so both projects produce the *same string* for the same page - document ids
are derived from it, and a different spelling would be a different document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, quote_plus, urljoin, urlsplit, urlunsplit

from shopsage.site_profile import ClassifyRule

# Parameters that identify a *referral*, not a page. Deliberately a fixed list
# rather than "drop everything unrecognised": a site's own routing may use any
# parameter name, and discarding it would make real content unreachable.
_TRACKING_PARAMETERS = re.compile(
    r"^(utm_.*|gclid|gbraid|wbraid|fbclid|msclkid|mc_(cid|eid)|_ga|ref)$", re.IGNORECASE
)

_DEFAULT_PORTS = {"http": 80, "https": 443}

# Characters a browser leaves alone in a path: every printable ASCII character except
# the few it percent-encodes. `%` is kept so existing escapes are not double-encoded.
_PATH_SAFE = "".join(chr(code) for code in range(0x21, 0x7F) if chr(code) not in '"#<>?`{}')

# Leading/trailing junk a browser strips from an href before parsing it.
_SURROUNDING_JUNK = "".join(chr(code) for code in range(0x21))


def normalize_url(candidate: str | None, base: str | None = None) -> str | None:
    """
    Reduce a URL to a canonical form for de-duplication.

    * Fragment dropped - it never reaches the server, so it cannot name a different page.
    * Tracking parameters dropped - added by link builders, never by routing.
    * Remaining query kept, keys sorted - `?page=2` often *is* a different page, and
      sorting makes two orderings of one query a single URL.
    * Trailing slash removed, except on the root, where it *is* the path.
    * Host lower-cased, path left alone - hosts are case-insensitive, paths usually not.

    Returns None for anything that is not an http(s) URL (mailto:, tel:, javascript:,
    garbage), so callers can simply skip it.
    """
    if not isinstance(candidate, str):
        return None

    # Browsers ignore surrounding whitespace and embedded tabs/newlines in an href.
    cleaned = re.sub(r"[\t\n\r]", "", candidate.strip(_SURROUNDING_JUNK))
    cleaned = _backslashes_to_slashes(cleaned)
    if base is not None:
        cleaned = urljoin(base, cleaned)
    if not cleaned:
        return None

    try:
        parts = urlsplit(cleaned)
        scheme = parts.scheme.lower()
        if scheme not in _DEFAULT_PORTS:
            return None  # mailto:, tel:, javascript:, data: ... are not pages
        host = _canonical_host(parts.hostname)
        port = parts.port  # raises ValueError for a nonsense port
    except ValueError:
        return None
    if not host:
        return None

    netloc = host
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{host}:{port}"
    if parts.username is not None:
        # Rare, but a browser keeps credentials in the URL, so we do too.
        userinfo = parts.username + (f":{parts.password}" if parts.password is not None else "")
        netloc = f"{userinfo}@{netloc}"

    path = quote(_remove_dot_segments(parts.path or "/"), safe=_PATH_SAFE)
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"

    return urlunsplit((scheme, netloc, path, _canonical_query(parts.query), ""))


def origin_of(url: str) -> str:
    """`https://example.com` for `https://example.com/any/path?x=1` (no credentials)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    default_port = _DEFAULT_PORTS.get(parts.scheme)
    if parts.port is not None and parts.port != default_port:
        host = f"{host}:{parts.port}"
    return f"{parts.scheme}://{host}"


def host_of(url: str) -> str | None:
    """The lower-cased host of a URL, or None when it is not a usable http(s) URL."""
    normalized = normalize_url(url)
    return urlsplit(normalized).hostname if normalized else None


def path_of(url: str) -> str:
    """The path component only (no query) - what robots.txt rules are matched against."""
    return urlsplit(url).path or "/"


class UrlFilter:
    """
    Decide which URLs a crawl may visit, from the site profile alone.

    Order matters and is not arbitrary:

    1. **Host** - a crawler with no host restriction follows a footer link and starts
       crawling the internet. With no `allowed_hosts` it defaults to the hosts of the
       seeds, so the safe behaviour is the one you get by not thinking about it.
    2. **Exclude** - checked before include, so exclude always wins. An operator who
       adds `/checkout` to exclude expects it gone, whatever include says.
    3. **Include** - an empty list means "no opinion", not "nothing"; otherwise the
       simplest config (one start URL) would silently crawl zero pages.

    Patterns are tested against the *normalised absolute* URL, so they can match the
    host as well as the path, whether the link was written relative or absolute.
    """

    def __init__(
        self,
        *,
        start_urls: Sequence[str] = (),
        sitemaps: Sequence[str] = (),
        include: Sequence[str] = (),
        exclude: Sequence[str] = (),
        allowed_hosts: Sequence[str] = (),
    ) -> None:
        self._include = [re.compile(pattern) for pattern in include]
        self._exclude = [re.compile(pattern) for pattern in exclude]
        self.allowed_hosts: list[str] = _resolve_allowed_hosts(
            allowed_hosts, [*start_urls, *sitemaps]
        )

    def is_crawlable(self, url: str) -> bool:
        if not self._is_host_allowed(url):
            return False
        # `search`, not `match`: a pattern like "/blog/tag/" may appear anywhere.
        if any(pattern.search(url) for pattern in self._exclude):
            return False
        return not self._include or any(pattern.search(url) for pattern in self._include)

    def _is_host_allowed(self, url: str) -> bool:
        host = host_of(url)
        if host is None:
            return False
        # Subdomains count: content often lives on `help.` or `blog.`. The leading dot
        # stops `notexample.com` from passing as `example.com`.
        return any(
            host == allowed or host.endswith(f".{allowed}") for allowed in self.allowed_hosts
        )


def classify_url(url: str, rules: Iterable[ClassifyRule], default: str) -> str:
    """
    The content type for a URL: the first matching classify rule wins, else `default`.

    Without these rules a whole site is one content type, which makes content type
    useless as a retrieval filter for any site that keeps FAQs, policies and a blog
    on one domain.
    """
    for rule in rules:
        if re.search(rule.pattern, url):
            return rule.content_type
    return default


@dataclass(frozen=True)
class FrontierEntry:
    """One URL waiting to be crawled, and how many links away from a seed it is."""

    url: str
    depth: int


# --- Helpers ----------------------------------------------------------------------------


def _resolve_allowed_hosts(configured: Sequence[str], seeds: Sequence[str]) -> list[str]:
    if configured:
        return [host.lower() for host in configured]
    hosts = (host_of(url) for url in seeds)
    return list(dict.fromkeys(host for host in hosts if host))  # unique, in order


def _canonical_host(hostname: str | None) -> str | None:
    if not hostname:
        return None
    host = hostname.lower()
    if ":" in host:  # IPv6 literals keep their brackets in a URL
        return f"[{host}]"
    if not host.isascii():
        # Browsers turn international domain names into their ASCII ("punycode") form.
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return None
    if any(character in host for character in " <>\"'`{}|\\^%"):
        return None
    return host


def _backslashes_to_slashes(value: str) -> str:
    # Browsers treat "\" as "/" in http(s) URLs - but only before the query/fragment.
    cut = min((index for index in (value.find("?"), value.find("#")) if index != -1), default=-1)
    if cut == -1:
        return value.replace("\\", "/")
    return value[:cut].replace("\\", "/") + value[cut:]


def _remove_dot_segments(path: str) -> str:
    """Resolve `.` and `..` segments (RFC 3986 section 5.2.4), as a browser does."""
    output: list[str] = []
    segments = path.split("/")
    for index, segment in enumerate(segments):
        is_last = index == len(segments) - 1
        if segment in (".", "%2e", "%2E"):
            if is_last:
                output.append("")
            continue
        if segment.lower() in ("..", ".%2e", "%2e.", "%2e%2e"):
            if len(output) > 1:
                output.pop()
            if is_last:
                output.append("")
            continue
        output.append(segment)
    result = "/".join(output)
    return result if result.startswith("/") else "/" + result


def _canonical_query(query: str) -> str:
    """Drop tracking parameters and sort the rest by key (a stable sort, like a browser)."""
    if not query:
        return ""
    pairs = [
        (key, value)
        for key, value in parse_qsl(query, keep_blank_values=True)
        if not _TRACKING_PARAMETERS.match(key)
    ]
    pairs.sort(key=lambda pair: pair[0])
    return "&".join(f"{_form_encode(key)}={_form_encode(value)}" for key, value in pairs)


def _form_encode(value: str) -> str:
    # The browser's form encoding: space becomes "+", only A-Z a-z 0-9 * - . _ are kept.
    return quote_plus(value, safe="*").replace("~", "%7E")
