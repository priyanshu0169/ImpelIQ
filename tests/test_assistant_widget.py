"""
The visitor-facing assistant widget (static/widget/assistant): served by the existing app,
self-contained, free of unsafe DOM APIs, and tested against fixtures that match the real API.

The widget's own logic tests are JavaScript (tests/widget/*.test.mjs, Node's built-in test
runner - no npm packages); they run here when Node is installed. The real-browser tests
(tests/widget/browser/run.mjs) need Chrome and are run separately - see README.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from shopsage.rag.assistant import AssistantReply
from shopsage.rag.models import Source
from shopsage.settings import PROJECT_ROOT
from shopsage.site_profile import load_site_profile

WIDGET = PROJECT_ROOT / "static" / "widget" / "assistant"
FIXTURES = PROJECT_ROOT / "tests" / "widget" / "fixtures.mjs"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


@pytest.fixture(scope="module")
def http():
    """The real app, built offline: only the static mount and /v1/config are exercised."""
    import shopsage.api.app as app_module

    profile = load_site_profile(PROJECT_ROOT / "config" / "site-profile.json")
    return TestClient(app_module.create_app(SimpleNamespace(profile=profile)))


def _fixtures() -> dict:
    script = (
        f"import {{ CONFIG, SCENARIOS }} from {json.dumps(FIXTURES.as_uri())};"
        "process.stdout.write(JSON.stringify({ CONFIG, SCENARIOS }));"
    )
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout)


def test_widget_files_are_served_next_to_the_existing_bundle(http):
    for name in sorted(path.name for path in WIDGET.glob("*.js")):
        response = http.get(f"/widget/assistant/{name}")
        assert response.status_code == 200, name
        assert "javascript" in response.headers["content-type"], name
    # The existing bundle is untouched and still served.
    assert http.get("/widget/shopsage.min.js").status_code == 200


def test_widget_modules_are_self_contained_and_avoid_unsafe_dom_apis():
    modules = {path.name: path.read_text(encoding="utf-8") for path in WIDGET.glob("*.js")}
    assert "impelsys-assistant.js" in modules

    unsafe = re.compile(
        r"\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML|document\.write|\beval\(|new Function\("
    )
    for name, source in modules.items():
        for target in re.findall(r"""^\s*import\s[^'"]*['"]([^'"]+)['"]""", source, re.M):
            assert target.startswith("./"), f"{name} imports {target}: only local modules allowed"
            assert target[2:] in modules, f"{name} imports missing module {target}"
        assert not unsafe.search(source), f"{name} uses an unsafe DOM API"
        assert not re.search(r"\blocalStorage\s*[.\[]", source), (
            f"{name} must not persist beyond the tab"
        )


@needs_node
def test_fixture_config_is_the_real_config(http):
    assert _fixtures()["CONFIG"] == http.get("/v1/config").json()


@needs_node
def test_fixture_events_match_the_real_wire_format():
    wire_keys = set(
        AssistantReply(conversation_id="c", message_id="m", answer="a").to_wire().keys()
    )
    for name, scenario in _fixtures()["SCENARIOS"].items():
        if not isinstance(scenario, list):
            continue
        for step in scenario:
            if "event" not in step:
                continue
            assert step["event"] in {"start", "tool", "delta", "done", "error"}, name
            data = step["data"]
            if step["event"] == "done":
                assert set(data) == wire_keys, name
                for source in data["sources"]:
                    Source.model_validate(source)
            elif step["event"] == "start":
                assert set(data) == {"conversationId", "messageId"}, name
            elif step["event"] == "tool":
                assert set(data) == {"name", "phase"}, name
            elif step["event"] == "delta":
                assert set(data) == {"text"}, name
            else:
                assert set(data["error"]) >= {"code", "message", "requestId"}, name


@needs_node
def test_widget_logic_tests_pass():
    result = subprocess.run(
        [NODE, "--test", "tests/widget/logic.test.mjs"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
