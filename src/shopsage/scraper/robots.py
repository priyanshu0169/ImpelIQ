"""
robots.txt: parse a site's crawling rules into a decision function.

Hand-written rather than `urllib.robotparser`, because the standard library parser
does not understand the `*` wildcard or the `$` end anchor - and real sites use
both (`Disallow: /*.pdf$`). Ignoring them would make us fetch pages a site asked
us not to.

A deliberately small subset of the format: user-agent groups, `Allow`, `Disallow`,
`Crawl-delay` and `Sitemap`. Two rules that are easy to get wrong and matter:

* **The longest matching rule wins, and `Allow` beats `Disallow` on a tie.** That is
  how a site says "none of /admin except /admin/help". First-match-wins would ignore
  exactly the exceptions a site went out of its way to grant.
* **A group naming our user-agent replaces the `*` group; it does not add to it.**
  Merging them would apply rules a site aimed at someone else.

An empty `Disallow:` means "allow everything" - it is not a prefix match on "", which
would block the entire site.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotsRules:
    """What one robots.txt (or several, merged) allows."""

    is_allowed: Callable[[str], bool] = lambda path: True
    crawl_delay_seconds: float | None = None
    sitemaps: tuple[str, ...] = ()


# Applies when robots.txt is missing, empty or unreadable: a 404 means "no rules".
ALLOW_EVERYTHING = RobotsRules()


@dataclass(frozen=True)
class _Rule:
    pattern: str
    allow: bool
    regex: re.Pattern[str]


@dataclass
class _Group:
    agents: list[str] = field(default_factory=list)
    rules: list[_Rule] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)


def parse_robots(contents: str | None, user_agent: str) -> RobotsRules:
    """
    Parse robots.txt `contents` for the crawler identified by `user_agent`.

    The user-agent is matched case-insensitively as a prefix, so a group for
    `ShopSageBot` applies to `ShopSageBot/1.0 (+https://...)`.
    """
    if not isinstance(contents, str) or not contents.strip():
        return ALLOW_EVERYTHING

    groups = _collect_groups(contents)
    sitemaps = tuple(value for name, value in _directives(contents) if name == "sitemap" and value)
    group = _select_group(groups, user_agent)

    if group is None:
        return RobotsRules(sitemaps=sitemaps)

    rules = tuple(group.rules)
    return RobotsRules(
        is_allowed=lambda path: _decide(rules, path),
        # Last directive wins, which is how every crawler treats a repeated field.
        crawl_delay_seconds=group.delays[-1] if group.delays else None,
        sitemaps=sitemaps,
    )


def merge_robots(rules: Sequence[RobotsRules]) -> RobotsRules:
    """
    Combine the robots.txt of several origins, conservatively.

    A crawl may span `example.com` and `help.example.com`, each with its own file.
    A path is fetched only if **every** origin allows it, and the largest crawl-delay
    wins. Being stricter than needed costs a little coverage; being laxer than a site
    asked for is a breach of its rules.
    """
    delays = [rule.crawl_delay_seconds for rule in rules if rule.crawl_delay_seconds is not None]
    sitemaps = dict.fromkeys(sitemap for rule in rules for sitemap in rule.sitemaps)
    return RobotsRules(
        is_allowed=lambda path: all(rule.is_allowed(path) for rule in rules),
        crawl_delay_seconds=max(delays) if delays else None,
        sitemaps=tuple(sitemaps),
    )


# --- Parsing ----------------------------------------------------------------------------


def _directives(contents: str) -> Iterator[tuple[str, str]]:
    """Yield (field, value) pairs, with comments removed and field names lower-cased."""
    for raw_line in contents.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        name, separator, value = line.partition(":")
        if separator:
            yield name.strip().lower(), value.strip()


def _collect_groups(contents: str) -> list[_Group]:
    groups: list[_Group] = []
    current: _Group | None = None
    expecting_agents = False

    for name, value in _directives(contents):
        if name == "user-agent":
            # Consecutive User-agent lines share one group of rules.
            if current is None or not expecting_agents:
                current = _Group()
                groups.append(current)
            current.agents.append(value.lower())
            expecting_agents = True
            continue

        if current is None:
            continue  # rules before any User-agent line belong to nobody
        expecting_agents = False
        _apply_directive(current, name, value)

    return groups


def _apply_directive(group: _Group, name: str, value: str) -> None:
    # An empty Disallow (or Allow) is not a rule at all - see the module docstring.
    if name in ("disallow", "allow") and value:
        group.rules.append(_Rule(pattern=value, allow=name == "allow", regex=_compile(value)))
    elif name == "crawl-delay":
        try:
            seconds = float(value)
        except ValueError:
            return  # "Crawl-delay: soon" is ignored, not fatal
        if seconds >= 0 and seconds != float("inf"):
            group.delays.append(seconds)


def _select_group(groups: list[_Group], user_agent: str) -> _Group | None:
    """The first group naming us specifically, else the `*` group, else none."""
    agent = user_agent.lower()
    for group in groups:
        if any(candidate != "*" and agent.startswith(candidate) for candidate in group.agents):
            return group
    return next((group for group in groups if "*" in group.agents), None)


# --- Matching ---------------------------------------------------------------------------


def _decide(rules: tuple[_Rule, ...], path: str) -> bool:
    best: _Rule | None = None
    for rule in rules:
        if not rule.regex.match(path):
            continue
        # Longest pattern wins; on equal length, Allow wins.
        if (
            best is None
            or len(rule.pattern) > len(best.pattern)
            or (len(rule.pattern) == len(best.pattern) and rule.allow)
        ):
            best = rule
    return True if best is None else best.allow


def _compile(pattern: str) -> re.Pattern[str]:
    """`*` matches anything, a trailing `$` anchors the end; everything else is literal."""
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    source = ".*".join(re.escape(literal) for literal in body.split("*"))
    # `\Z` rather than `$`: Python's `$` also matches before a trailing newline.
    return re.compile(source + (r"\Z" if anchored else ""), re.DOTALL)
