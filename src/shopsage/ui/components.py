"""
The console's design system: tokens, the Gradio theme, the CSS, and the small HTML
builders every tab uses (KPI cards, status and health indicators, tooltips, metric
meters, callouts, steppers, timelines, flow strips, expandable stage cards, tables).

Everything returns plain HTML strings or pandas frames, so it is easy to test and the
tabs stay declarative. Text arguments are escaped by the builder unless the docstring
says the argument is HTML built by the caller.
"""

from __future__ import annotations

import json
from html import escape
from urllib.parse import quote

import pandas as pd

from shopsage.evaluation.run_catalog import (
    ARCHIVED,
    COMPLETE,
    INCOMPLETE,
    UNREADABLE,
    MetricRow,
)

# Colour thresholds for the evaluation cards (green / amber / red).
THRESHOLDS = {
    "ratio": (0.9, 0.75),  # MRR, nDCG (0..1)
    "percent": (90.0, 75.0),  # coverage, hit rate, refusal accuracy, pass rate
    "score": (4.5, 4.0),  # judge scores (1..5)
}

NOT_AVAILABLE = "n/a"

# --- Design tokens -------------------------------------------------------------------------------
#
# One set of tokens for the whole console. The Gradio theme (build_theme) styles Gradio's
# own controls - blocks, inputs, buttons, tabs - and DASHBOARD_CSS styles the HTML this
# package renders (.ss-*). Both read the same palette, light and dark, so a table built in
# Python and a dropdown built by Gradio sit on the same surfaces with the same borders.
# Dark is the default (see THEME_BOOT_JS); light stays fully supported.

PALETTE = {
    # light, dark
    "canvas": ("#f4f6fa", "#090d14"),
    "surface": ("#ffffff", "#0f151f"),
    "surface_2": ("#f3f5f9", "#0c121b"),
    "surface_3": ("#e9eef5", "#16202d"),
    "border": ("#e2e7ef", "#1e2a3a"),
    "border_strong": ("#cbd3df", "#2b3a50"),
    "text": ("#101828", "#e8edf4"),
    "muted": ("#556074", "#98a4b8"),
    "subtle": ("#7d889b", "#6e7b90"),
    "accent": ("#3b5bdb", "#7c94f7"),
    "accent_hover": ("#2f4bc0", "#98abfa"),
    "accent_soft": ("#ebf0fe", "#172041"),
    "violet": ("#6d3fd1", "#b49bfa"),
    "violet_soft": ("#f1ebfd", "#221a3d"),
}

# Spacing (px), radii and type scale used by the CSS below - kept here as the reference.
SPACE = (4, 8, 12, 16, 20, 24, 32)
RADIUS = {"control": 8, "card": 12, "pill": 999}
TYPE = {"page": 22, "section": 15, "body": 14, "small": 12.5, "kpi": 26}


def build_theme():
    """The console's Gradio theme: neutral slate surfaces, one restrained indigo accent."""
    import gradio as gr

    p = {name: light for name, (light, _) in PALETTE.items()}
    d = {name: dark for name, (_, dark) in PALETTE.items()}
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
        font=["Inter", "Segoe UI", "ui-sans-serif", "system-ui", "Roboto", "sans-serif"],
        font_mono=["JetBrains Mono", "Cascadia Code", "ui-monospace", "Consolas", "monospace"],
    ).set(
        body_background_fill=p["canvas"],
        body_background_fill_dark=d["canvas"],
        body_text_color=p["text"],
        body_text_color_dark=d["text"],
        body_text_color_subdued=p["muted"],
        body_text_color_subdued_dark=d["muted"],
        background_fill_primary=p["surface"],
        background_fill_primary_dark=d["surface"],
        background_fill_secondary=p["surface_2"],
        background_fill_secondary_dark=d["surface_2"],
        border_color_primary=p["border"],
        border_color_primary_dark=d["border"],
        block_background_fill=p["surface"],
        block_background_fill_dark=d["surface"],
        block_border_color=p["border"],
        block_border_color_dark=d["border"],
        block_border_width="1px",
        block_radius="12px",
        block_shadow="none",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_text_color=p["muted"],
        block_label_text_color_dark=d["muted"],
        block_label_text_weight="600",
        block_label_border_width="0px",
        block_title_text_color=p["muted"],
        block_title_text_color_dark=d["muted"],
        block_title_text_weight="600",
        block_info_text_color=p["subtle"],
        block_info_text_color_dark=d["subtle"],
        panel_background_fill=p["surface_2"],
        panel_background_fill_dark=d["surface_2"],
        input_background_fill=p["surface"],
        input_background_fill_dark=d["surface_2"],
        input_border_color=p["border_strong"],
        input_border_color_dark=d["border"],
        input_border_color_focus=p["accent"],
        input_border_color_focus_dark=d["accent"],
        input_radius="8px",
        checkbox_label_background_fill=p["surface"],
        checkbox_label_background_fill_dark=d["surface_2"],
        checkbox_background_color_selected=p["accent"],
        checkbox_background_color_selected_dark=d["accent"],
        slider_color=p["accent"],
        slider_color_dark=d["accent"],
        button_primary_background_fill=p["accent"],
        button_primary_background_fill_dark=d["accent"],
        button_primary_background_fill_hover=p["accent_hover"],
        button_primary_background_fill_hover_dark=d["accent_hover"],
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#0b0f17",
        button_secondary_background_fill=p["surface"],
        button_secondary_background_fill_dark=d["surface_2"],
        button_secondary_background_fill_hover=p["surface_3"],
        button_secondary_background_fill_hover_dark=d["surface_3"],
        button_secondary_border_color=p["border_strong"],
        button_secondary_border_color_dark=d["border"],
        button_large_radius="8px",
        button_small_radius="8px",
        color_accent=p["accent"],
        color_accent_soft=p["accent_soft"],
        color_accent_soft_dark=d["accent_soft"],
        link_text_color=p["accent"],
        link_text_color_dark=d["accent"],
        code_background_fill_dark=d["surface_2"],
        table_even_background_fill_dark=d["surface"],
        table_odd_background_fill_dark=d["surface_2"],
        shadow_drop="none",
        container_radius="12px",
        layout_gap="14px",
    )


# --- Icons -------------------------------------------------------------------------------------
#
# A small stroke icon set (24 x 24, currentColor), drawn for this console. Used inline in
# HTML (icon()) and as CSS masks for Gradio's own buttons and tabs (icon_mask()).

ICONS = {
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
    "server": '<rect x="2" y="3" width="20" height="8" rx="2"/><rect x="2" y="13" width="20" height="8" rx="2"/><path d="M6 7h.01M6 17h.01"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "cloud": '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "alert": '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4M12 17h.01"/>',
    "x-circle": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
    "minus-circle": '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/>',
    "help-circle": '<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.35-4.35"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "pencil": '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "split": '<path d="M16 3h5v5M8 3H3v5"/><path d="M12 22v-8.3a4 4 0 0 0-1.17-2.83L3 3M15 9l6-6"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "merge": '<path d="m8 6 4-4 4 4"/><path d="M12 2v10.3a4 4 0 0 1-1.17 2.83L4 22M20 22l-5-5"/>',
    "sort": '<path d="m3 16 4 4 4-4M7 20V4M11 4h10M11 8h7M11 12h4"/>',
    "package": '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5M12 22V12"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M20 21a8 8 0 0 0-16 0"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 17v4M17 19h4"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><path d="M4 22v-7"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "chart": '<path d="M18 20V10M12 20V4M6 20v-6"/>',
    "arrow-right": '<path d="M5 12h14M12 5l7 7-7 7"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "scissors": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.12 15.88M14.47 14.48 20 20M8.12 8.12 12 12"/>',
    "refresh": '<path d="M23 4v6h-6"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>',
    "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "home": '<path d="m3 10 9-7 9 7v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M9 22V12h6v10"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    "square": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "rotate": '<path d="M1 4v6h6"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "send": '<path d="m22 2-7 20-4-9-9-4z"/><path d="M22 2 11 13"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
}


def _svg(name: str, size: int = 16, width: float = 2) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="{width}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true" focusable="false">{ICONS.get(name, ICONS["info"])}</svg>'
    )


def icon(name: str, size: int = 16) -> str:
    """An inline SVG icon (decorative: hidden from screen readers)."""
    return f'<span class="ss-ic">{_svg(name, size)}</span>'


def icon_mask(name: str) -> str:
    """A CSS url() of an icon, for mask-image on Gradio's own buttons and tabs."""
    svg = _svg(name, 24).replace("currentColor", "black")
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


# --- Shell: theme boot, navigation helpers -------------------------------------------------------

# Rules for Gradio's own container. Custom CSS passed to Gradio is scoped *inside* the
# container, so rules about the container itself are added to <head> by the boot script.
SHELL_CSS = (
    ".gradio-container { max-width:1560px !important; margin:0 auto !important;"
    " padding-left:20px !important; padding-right:20px !important; }"
    " @media (max-width: 720px) { .gradio-container { width:100% !important;"
    " max-width:100vw !important; min-width:0 !important; padding-left:12px !important;"
    " padding-right:12px !important; } }"
)

# Runs once in the browser when the console opens: dark unless the viewer chose light
# (the toggle remembers the choice per browser) or asked for ?__theme=light. It also
# installs one delegated click handler for in-page links: any element with
# data-goto="tab[/subtab]" selects that navigation tab (and sub-tab). Navigation only:
# it never calls the server by itself.
THEME_BOOT_JS = (
    """
() => {
  if (!document.getElementById('ss-shell-css')) {
    const style = document.createElement('style');
    style.id = 'ss-shell-css';
    style.textContent = """
    + json.dumps(SHELL_CSS)
    + """;
    document.head.append(style);
  }
  const url = new URL(window.location.href);
  let saved = null;
  try { saved = window.localStorage.getItem('ss-admin-theme'); } catch (e) {}
  const wanted = url.searchParams.get('__theme') || saved || 'dark';
  document.body.classList.toggle('dark', wanted === 'dark');
  if (!window.__ssGoto) {
    window.__ssGoto = true;
    const pick = (id) => {
      const tab = document.querySelector('button[role="tab"][data-tab-id="' + id + '"]');
      if (tab) { tab.click(); return true; }
      return false;
    };
    const go = (target) => {
      const [top, sub] = String(target).split('/');
      pick(top);
      if (sub) { let tries = 0; const t = setInterval(() => { if (pick(sub) || ++tries > 20) clearInterval(t); }, 60); }
      const nav = document.getElementById('ss-nav');
      if (nav) nav.scrollIntoView({ behavior: 'smooth', block: 'start' });
    };
    document.addEventListener('click', (event) => {
      const link = event.target.closest('[data-goto]');
      if (link) { event.preventDefault(); go(link.getAttribute('data-goto')); }
    });
    document.addEventListener('keydown', (event) => {
      const link = event.target.closest && event.target.closest('[data-goto]');
      if (link && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); go(link.getAttribute('data-goto')); }
    });
  }
}
"""
)

THEME_TOGGLE_JS = """
() => {
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  try { window.localStorage.setItem('ss-admin-theme', dark ? 'dark' : 'light'); } catch (e) {}
}
"""

_TOKENS_LIGHT = "".join(f"--ss-{k.replace('_', '-')}:{v[0]};" for k, v in PALETTE.items())
_TOKENS_DARK = "".join(f"--ss-{k.replace('_', '-')}:{v[1]};" for k, v in PALETTE.items())

# Navigation icons: one per top-level tab (data-tab-id) and per shell button.
_NAV_ICONS = {
    "overview": "home",
    "playground": "message",
    "quality": "gauge",
    "observability": "activity",
    "knowledge": "book",
}
_NAV_CSS = "".join(
    f'#ss-nav > .tab-wrapper button[data-tab-id="{tab}"]::before {{ -webkit-mask-image:{icon_mask(name)};'
    f" mask-image:{icon_mask(name)}; }}"
    for tab, name in _NAV_ICONS.items()
)
_BUTTON_ICONS = {
    "ss-settings-btn": "sliders",
    "ss-theme-toggle": "moon",
    "ss-send": "send",
    "ss-stop": "square",
    "ss-retry": "rotate",
    "ss-new-chat": "plus",
    "ss-open-trace": "activity",
    "ss-reset-settings": "refresh",
    "ss-refresh-runs": "refresh",
    "ss-refresh-traces": "refresh",
    "ss-refresh-answers": "refresh",
    "ss-open-retrieval": "activity",
    "ss-reload-knowledge": "refresh",
}
_BUTTON_CSS = "".join(
    f"#{elem}::before {{ -webkit-mask-image:{icon_mask(name)}; mask-image:{icon_mask(name)}; }}"
    for elem, name in _BUTTON_ICONS.items()
)

DASHBOARD_CSS = (
    """
:root, .gradio-container { """
    + _TOKENS_LIGHT
    + """
  --ss-ok:#12763a; --ss-ok-bg:#e4f6ea; --ss-warn:#8a5300; --ss-warn-bg:#fcf1db;
  --ss-bad:#b42318; --ss-bad-bg:#fdecea; --ss-info:#2f4bc0; --ss-info-bg:#ebf0fe;
  --ss-muted-bg:rgba(100,116,139,.12); --ss-radius:12px; --ss-radius-sm:8px;
  --ss-shadow-sm:0 1px 2px rgba(16,24,40,.05); --ss-shadow-md:0 4px 14px rgba(16,24,40,.08);
  --ss-shadow-lg:0 12px 32px rgba(16,24,40,.16); --ss-tooltip-bg:#101828; --ss-tooltip-text:#f8fafc; }
.dark, .dark .gradio-container { """
    + _TOKENS_DARK
    + """
  --ss-ok:#4ade80; --ss-ok-bg:#102719; --ss-warn:#f5c26b; --ss-warn-bg:#2b2212;
  --ss-bad:#f8877f; --ss-bad-bg:#311617; --ss-info:#a3b4fb; --ss-info-bg:#161f3b;
  --ss-muted-bg:rgba(148,163,184,.12); --ss-shadow-sm:none; --ss-shadow-md:0 6px 18px rgba(0,0,0,.35);
  --ss-shadow-lg:0 14px 36px rgba(0,0,0,.55); --ss-tooltip-bg:#e8edf4; --ss-tooltip-text:#0b1220; }

/* ==== App shell ============================================================================= */
#ss-appbar { align-items:center !important; gap:10px !important; padding:12px 0 4px; flex-wrap:nowrap !important; }
#ss-appbar > .block { min-width:0 !important; flex:1 1 auto !important; }
#ss-appbar > button { flex:none !important; width:auto !important; min-width:max-content !important; align-self:center; }
.ss-brand { display:flex; align-items:center; gap:12px; min-width:0; }
.ss-brand .ss-mark { width:36px; height:36px; border-radius:10px; flex:none; display:grid; place-items:center;
  background:linear-gradient(135deg, var(--ss-accent), var(--ss-violet)); color:#fff; font-weight:750; font-size:16px;
  box-shadow:var(--ss-shadow-sm); }
.ss-brand .name { margin:0; font-size:16.5px; font-weight:700; letter-spacing:-.01em; line-height:1.2;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--ss-text); }
.ss-brand .sub { font-size:12.5px; color:var(--ss-muted); display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:2px; }
.ss-brand .env { display:inline-flex; align-items:center; gap:5px; font-size:11.5px; font-weight:600; padding:2px 8px;
  border-radius:999px; border:1px solid var(--ss-border); color:var(--ss-muted); background:var(--ss-surface); }
.ss-brand .env::before { content:""; width:6px; height:6px; border-radius:50%; background:var(--ss-ok); }
.ss-shell-btn, #ss-settings-btn, #ss-theme-toggle { min-width:0 !important; white-space:nowrap; }
#ss-settings-btn, #ss-theme-toggle, #ss-send, #ss-stop, #ss-retry, #ss-new-chat, #ss-open-trace,
#ss-reset-settings, #ss-refresh-runs, #ss-refresh-traces, #ss-refresh-answers, #ss-open-retrieval,
#ss-reload-knowledge { display:inline-flex !important; align-items:center; justify-content:center; gap:7px; }
#ss-settings-btn::before, #ss-theme-toggle::before, #ss-send::before, #ss-stop::before, #ss-retry::before,
#ss-new-chat::before, #ss-open-trace::before, #ss-reset-settings::before, #ss-refresh-runs::before,
#ss-refresh-traces::before, #ss-refresh-answers::before, #ss-open-retrieval::before, #ss-reload-knowledge::before {
  content:""; width:15px; height:15px; flex:none; background:currentColor;
  -webkit-mask-size:contain; mask-size:contain; -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat; }
#ss-appbar > #ss-theme-toggle { width:38px !important; min-width:38px !important; height:36px; padding:0 !important; font-size:0 !important; }
#ss-settings-btn { height:36px; padding:0 14px !important; }
#ss-theme-toggle::before { width:16px; height:16px; }
"""
    + _BUTTON_CSS
    + """

/* ---- Primary navigation (top-level tabs) ---------------------------------------------------- */
#ss-nav > .tab-wrapper { position:sticky; top:0; z-index:30; background:var(--ss-canvas);
  border-bottom:1px solid var(--ss-border); margin-bottom:6px; padding-top:2px; }
#ss-nav > .tab-wrapper button[role="tab"], #ss-nav > .tab-wrapper .tab-container button {
  font-size:14px; font-weight:560; color:var(--ss-muted); padding:11px 14px 12px; display:inline-flex;
  align-items:center; gap:8px; border-radius:8px 8px 0 0; }
#ss-nav > .tab-wrapper button[role="tab"]:hover { color:var(--ss-text); background:var(--ss-surface-3); }
#ss-nav > .tab-wrapper button[role="tab"].selected { color:var(--ss-text); font-weight:650; }
#ss-nav > .tab-wrapper button[data-tab-id]::before { content:""; width:16px; height:16px; flex:none; background:currentColor;
  -webkit-mask-size:contain; mask-size:contain; -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat; opacity:.85; }
#ss-nav > .tab-wrapper button[role="tab"].selected::before { color:var(--ss-accent); opacity:1; }
"""
    + _NAV_CSS
    + """
#ss-nav > .tab-wrapper button[role="tab"]:focus-visible, .ss-subnav button[role="tab"]:focus-visible {
  outline:2px solid var(--ss-accent); outline-offset:-2px; }

/* ---- Secondary navigation: pill tabs -------------------------------------------------------- */
.ss-subnav > .tab-wrapper { border-bottom:0 !important; margin:2px 0 6px; }
.ss-subnav > .tab-wrapper .tab-container { gap:6px; flex-wrap:nowrap; }
.ss-subnav > .tab-wrapper .tab-container button { font-size:13px; font-weight:580; color:var(--ss-muted);
  padding:6px 13px; border-radius:999px; border:1px solid var(--ss-border) !important; background:var(--ss-surface); }
.ss-subnav > .tab-wrapper button[role="tab"]:hover { color:var(--ss-text); border-color:var(--ss-border-strong) !important; }
.ss-subnav > .tab-wrapper button[role="tab"].selected { background:var(--ss-accent-soft); color:var(--ss-accent);
  border-color:color-mix(in srgb, var(--ss-accent) 45%, transparent) !important; }
.ss-subnav > .tab-wrapper button[role="tab"].selected::after { display:none !important; }

/* ---- Settings drawer -------------------------------------------------------------------------- */
#ss-settings .sidebar-content { padding:18px 18px 28px !important; }
#ss-settings .ss-group-label { display:flex; align-items:center; gap:8px; margin:14px 0 2px; font-size:12px;
  font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--ss-muted); }
#ss-settings .ss-group-label .ss-ic { color:var(--ss-accent); }

/* ---- Page head and breadcrumbs ------------------------------------------------------------- */
.ss-crumbs { display:flex; align-items:center; gap:6px; font-size:12.5px; color:var(--ss-subtle); margin:6px 0 2px; flex-wrap:wrap; }
.ss-crumbs a, .ss-crumbs [data-goto] { color:var(--ss-muted); cursor:pointer; text-decoration:none; }
.ss-crumbs a:hover, .ss-crumbs [data-goto]:hover { color:var(--ss-accent); }
.ss-crumbs .sep { opacity:.6; }
.ss-crumbs .here { color:var(--ss-text); font-weight:600; }
.ss-page-head { display:flex; gap:6px 12px; align-items:center; flex-wrap:wrap; margin:2px 0 4px; }
.ss-page-head h2 { margin:0 !important; font-size:22px; font-weight:700; letter-spacing:-.015em; line-height:1.25; }
.ss-root .ss-lede, .ss-root > p.ss-lede { margin:0 0 2px; color:var(--ss-muted); font-size:14px; max-width:920px; line-height:1.5; }

/* ==== Content blocks rendered by this package ================================================= */
.ss-root { font-variant-numeric:tabular-nums; color:var(--ss-text); font-size:14px; line-height:1.5; }
.ss-root h2, .ss-root h3, .ss-root h4 { color:var(--ss-text); }
.ss-root p { margin:6px 0; }
.ss-root ul, .ss-root ol { margin:6px 0; padding-left:20px; }
.ss-root code { font-size:12.5px; padding:1px 5px; border-radius:5px; background:var(--ss-muted-bg); }
.ss-root a { color:var(--ss-accent); text-decoration:none; }
.ss-root a:hover { text-decoration:underline; }
.ss-ic { display:inline-flex; align-items:center; justify-content:center; flex:none; line-height:0; }
.ss-header { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; padding:4px 2px 6px; }
.ss-header h2 { margin:0 !important; font-size:18px; font-weight:680; letter-spacing:-.01em; }
.ss-header .ss-sub { color:var(--ss-muted); font-size:13px; }
.ss-muted { color:var(--ss-muted); }
.ss-subtle { color:var(--ss-subtle); }
.ss-small-note { font-size:12.5px; color:var(--ss-muted); margin:6px 2px; }

/* ---- Cards, panels, sections ----------------------------------------------------------------- */
.ss-card, .ss-panel { border:1px solid var(--ss-border); border-radius:var(--ss-radius); background:var(--ss-surface);
  box-shadow:var(--ss-shadow-sm); min-width:0; }
.ss-panel { padding:6px 16px 14px; }
.ss-card { padding:16px; }
.ss-card-head { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; margin-bottom:10px; flex-wrap:wrap; }
.ss-card-head h3 { margin:0 !important; font-size:15px; font-weight:680; display:flex; align-items:center; gap:8px; }
.ss-card-head h3 .ss-ic { color:var(--ss-accent); }
.ss-card-head .ss-sub { font-size:12.5px; color:var(--ss-muted); margin-top:2px; }
.ss-section-title { display:flex; gap:8px 10px; align-items:baseline; flex-wrap:wrap; margin:18px 0 8px; }
.ss-section-title h3 { margin:0 !important; font-size:15px; font-weight:680; }
.ss-section-title .ss-sub { font-size:12.5px; color:var(--ss-muted); }
.ss-panel .ss-section-title { margin-top:12px; }
.ss-grid { display:grid; gap:14px; align-items:start; }
.ss-grid-2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:14px; align-items:start; }
.ss-grid-3 { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; align-items:stretch; }
.ss-split { display:grid; grid-template-columns:minmax(0,3fr) minmax(0,2fr); gap:14px; align-items:start; }
.ss-pair { display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr)); gap:14px; align-items:stretch; }
.ss-pair > .ss-card { display:flex; flex-direction:column; }
.ss-pair .ss-kpis { grid-template-columns:repeat(2,minmax(0,1fr)); }
.ss-runs-note { font-size:12px; color:var(--ss-muted); margin:6px 2px 0; }

/* ---- Facts / KPIs ------------------------------------------------------------------------------ */
.ss-facts { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin:10px 0 6px; }
.ss-fact { border:1px solid var(--ss-border); border-radius:10px; padding:10px 12px; background:var(--ss-surface-2); min-width:0; }
.ss-fact .k { font-size:12px; color:var(--ss-muted); font-weight:560; }
.ss-fact .v { font-size:16.5px; font-weight:680; margin-top:3px; overflow-wrap:break-word; word-break:break-word; }
.ss-fact .s { font-size:12px; color:var(--ss-muted); overflow-wrap:anywhere; margin-top:2px; }
.ss-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:8px 0; }
.ss-kpi { position:relative; border:1px solid var(--ss-border); border-radius:var(--ss-radius); background:var(--ss-surface);
  padding:14px 16px 13px; min-width:0; box-shadow:var(--ss-shadow-sm); }
.ss-kpi.ok { box-shadow:inset 3px 0 0 var(--ss-ok), var(--ss-shadow-sm); }
.ss-kpi.warn { box-shadow:inset 3px 0 0 var(--ss-warn), var(--ss-shadow-sm); }
.ss-kpi.bad { box-shadow:inset 3px 0 0 var(--ss-bad), var(--ss-shadow-sm); }
.ss-kpi .k { display:flex; align-items:center; gap:7px; font-size:12.5px; color:var(--ss-muted); font-weight:580; }
.ss-kpi .k .ss-ic { color:var(--ss-accent); }
.ss-kpi .v { font-size:26px; font-weight:700; letter-spacing:-.02em; margin-top:6px; line-height:1.15; }
.ss-kpi .v small { font-size:14px; font-weight:600; color:var(--ss-muted); letter-spacing:0; }
.ss-kpi .s { font-size:12px; color:var(--ss-muted); margin-top:5px; overflow-wrap:anywhere; line-height:1.45; }

/* ---- Tables ------------------------------------------------------------------------------------ */
.ss-table-wrap { overflow-x:auto; border:1px solid var(--ss-border); border-radius:10px; background:var(--ss-surface); }
table.ss-table { border-collapse:collapse; width:100%; font-size:13px; margin:0 !important; }
table.ss-table th, table.ss-table td { padding:9px 12px; text-align:left; border-bottom:1px solid var(--ss-border); vertical-align:top; }
table.ss-table tr:last-child td { border-bottom:0; }
table.ss-table tbody tr:hover td { background:var(--ss-surface-2); }
table.ss-table th { font-weight:650; font-size:12px; color:var(--ss-muted); background:var(--ss-surface-2); white-space:nowrap;
  position:sticky; top:0; z-index:1; box-shadow:inset 0 -1px 0 var(--ss-border); }
table.ss-table td .ss-small, .ss-small { display:block; font-size:12px; color:var(--ss-muted); overflow-wrap:anywhere; font-weight:400; }
table.ss-table td.num, table.ss-table th.num { text-align:right; white-space:nowrap; }
table.ss-table td.metric { font-weight:600; }

/* ---- Chips, badges, status ------------------------------------------------------------------------ */
.ss-chip { display:inline-flex; align-items:center; gap:5px; font-size:11.5px; font-weight:620; line-height:1;
  padding:4px 9px; border-radius:999px; white-space:nowrap; vertical-align:middle; }
.ss-ok { background:var(--ss-ok-bg); color:var(--ss-ok); }
.ss-warn { background:var(--ss-warn-bg); color:var(--ss-warn); }
.ss-bad { background:var(--ss-bad-bg); color:var(--ss-bad); }
.ss-info { background:var(--ss-info-bg); color:var(--ss-info); }
.ss-neutral { background:var(--ss-muted-bg); color:var(--ss-muted); }
.ss-violet { background:var(--ss-violet-soft); color:var(--ss-violet); }
.ss-badge { display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:620; border-radius:999px;
  padding:3px 10px; border:1px solid var(--ss-border); color:var(--ss-muted); background:var(--ss-surface); white-space:nowrap; }
.ss-badge.cost { color:var(--ss-warn); border-color:color-mix(in srgb, var(--ss-warn) 40%, transparent); background:var(--ss-warn-bg); }
.ss-badge.safe { color:var(--ss-ok); border-color:color-mix(in srgb, var(--ss-ok) 35%, transparent); background:var(--ss-ok-bg); }
.ss-badge.mock { color:var(--ss-violet); border-color:color-mix(in srgb, var(--ss-violet) 35%, transparent); background:var(--ss-violet-soft); }
.ss-status { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 4px; }
.ss-pill { display:inline-flex; align-items:center; gap:8px; border:1px solid var(--ss-border); background:var(--ss-surface);
  border-radius:999px; padding:6px 12px; font-size:13px; }
.ss-pill .dot, .ss-dot { width:8px; height:8px; border-radius:50%; background:var(--ss-subtle); flex:none; display:inline-block; }
.ss-pill.ok .dot, .ss-dot.ok { background:var(--ss-ok); } .ss-pill.warn .dot, .ss-dot.warn { background:var(--ss-warn); }
.ss-pill.bad .dot, .ss-dot.bad { background:var(--ss-bad); } .ss-dot.info { background:var(--ss-info); }
.ss-pill .d { color:var(--ss-muted); }

/* ---- Health ------------------------------------------------------------------------------------- */
.ss-hero { display:flex; align-items:center; gap:16px; padding:18px 20px; border-radius:14px; border:1px solid var(--ss-border);
  background:var(--ss-surface); box-shadow:var(--ss-shadow-sm); flex-wrap:wrap; }
.ss-hero .badge-ic { width:46px; height:46px; border-radius:12px; display:grid; place-items:center; flex:none; }
.ss-hero.ok .badge-ic { background:var(--ss-ok-bg); color:var(--ss-ok); }
.ss-hero.warn .badge-ic { background:var(--ss-warn-bg); color:var(--ss-warn); }
.ss-hero.bad .badge-ic { background:var(--ss-bad-bg); color:var(--ss-bad); }
.ss-hero .txt { flex:1 1 320px; min-width:0; }
.ss-hero h3 { margin:0 !important; font-size:18px; font-weight:700; letter-spacing:-.01em; }
.ss-hero p { margin:3px 0 0 !important; color:var(--ss-muted); font-size:13.5px; }
.ss-hero .when { font-size:12px; color:var(--ss-subtle); white-space:nowrap; }
.ss-health { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; margin-top:12px; }
.ss-health-card { border:1px solid var(--ss-border); border-radius:var(--ss-radius); background:var(--ss-surface);
  padding:13px 14px; display:flex; flex-direction:column; gap:6px; min-width:0; box-shadow:var(--ss-shadow-sm); }
.ss-health-card .top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.ss-health-card .name { display:flex; align-items:center; gap:8px; font-weight:650; font-size:13.5px; }
.ss-health-card .name .ss-ic { width:28px; height:28px; border-radius:8px; background:var(--ss-surface-3); color:var(--ss-muted); }
.ss-health-card .detail { font-size:12.5px; color:var(--ss-text); }
.ss-health-card .explain { font-size:12px; color:var(--ss-muted); line-height:1.45; }

/* ---- Tooltips (hover and keyboard focus) -------------------------------------------------------------- */
.ss-tip { position:relative; display:inline-flex; align-items:center; vertical-align:middle; color:var(--ss-subtle);
  cursor:help; margin-left:3px; border-radius:50%; line-height:0; }
.ss-tip:hover, .ss-tip:focus-visible { color:var(--ss-accent); outline:none; }
.ss-tip:focus-visible { box-shadow:0 0 0 2px var(--ss-accent); }
.ss-tip::after { content:attr(data-tip); position:absolute; left:-10px; bottom:calc(100% + 8px); width:max-content; max-width:270px;
  padding:8px 10px; border-radius:8px; background:var(--ss-tooltip-bg); color:var(--ss-tooltip-text); font-size:12px;
  font-weight:450; line-height:1.45; letter-spacing:0; text-transform:none; white-space:normal; text-align:left;
  box-shadow:var(--ss-shadow-lg); opacity:0; visibility:hidden; transform:translateY(4px); transition:opacity .12s, transform .12s;
  z-index:60; pointer-events:none; }
.ss-tip.end::after { left:auto; right:-10px; }
.ss-tip:hover::after, .ss-tip:focus-visible::after { opacity:1; visibility:visible; transform:translateY(0); }

/* ---- Notes / callouts ------------------------------------------------------------------------------ */
.ss-note { border:1px solid color-mix(in srgb, var(--ss-info) 25%, transparent); background:var(--ss-info-bg); padding:10px 12px;
  border-radius:10px; font-size:13px; margin:8px 0; color:var(--ss-text); }
.ss-note.warn { border-color:color-mix(in srgb, var(--ss-warn) 30%, transparent); background:var(--ss-warn-bg); }
.ss-note.bad { border-color:color-mix(in srgb, var(--ss-bad) 30%, transparent); background:var(--ss-bad-bg); }
.ss-note.ok { border-color:color-mix(in srgb, var(--ss-ok) 30%, transparent); background:var(--ss-ok-bg); }
.ss-note.violet { border-color:color-mix(in srgb, var(--ss-violet) 30%, transparent); background:var(--ss-violet-soft); }
.ss-callout { display:flex; gap:10px; align-items:flex-start; border-radius:10px; padding:11px 13px; font-size:13px; margin:8px 0;
  border:1px solid var(--ss-border); background:var(--ss-surface-2); }
.ss-callout .ss-ic { margin-top:1px; color:var(--ss-info); }
.ss-callout.warn { background:var(--ss-warn-bg); border-color:color-mix(in srgb, var(--ss-warn) 30%, transparent); }
.ss-callout.warn .ss-ic { color:var(--ss-warn); }
.ss-callout.bad { background:var(--ss-bad-bg); border-color:color-mix(in srgb, var(--ss-bad) 30%, transparent); }
.ss-callout.bad .ss-ic { color:var(--ss-bad); }
.ss-callout.ok .ss-ic { color:var(--ss-ok); }
.ss-callout .t { font-weight:650; }
.ss-callout .b { color:var(--ss-muted); margin-top:2px; }

/* ---- Bars and meters ------------------------------------------------------------------------------ */
.ss-bars { display:grid; gap:8px; }
.ss-bar { display:grid; grid-template-columns:minmax(90px,180px) 1fr 84px; gap:10px; align-items:center; font-size:13px; }
.ss-bar .track { background:var(--ss-muted-bg); border-radius:999px; height:8px; overflow:hidden; }
.ss-bar .fill { background:var(--ss-accent); height:100%; border-radius:999px; }
.ss-bar .n { text-align:right; color:var(--ss-muted); }
.ss-bar .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ss-meter { height:6px; border-radius:999px; background:var(--ss-muted-bg); overflow:hidden; margin:2px 0 2px; }
.ss-meter > span { display:block; height:100%; border-radius:999px; background:var(--ss-accent); }
.ss-meter.ok > span { background:var(--ss-ok); } .ss-meter.warn > span { background:var(--ss-warn); }
.ss-meter.bad > span { background:var(--ss-bad); }

/* ---- Disclosure (expandable technical details) --------------------------------------------------- */
.ss-root details { border:1px solid var(--ss-border); border-radius:10px; background:var(--ss-surface); margin:8px 0; padding:0 14px; }
.ss-root details > summary { cursor:pointer; padding:11px 0; font-weight:620; font-size:14px; list-style:none; display:flex; align-items:center; gap:8px; }
.ss-root details > summary::-webkit-details-marker { display:none; }
.ss-root details > summary::before { content:""; width:7px; height:7px; flex:none; border-right:2px solid var(--ss-subtle);
  border-bottom:2px solid var(--ss-subtle); transform:rotate(-45deg); transition:transform .15s; margin:0 4px 0 2px; }
.ss-root details[open] > summary::before { transform:rotate(45deg); }
.ss-root details[open] > summary { border-bottom:1px solid var(--ss-border); margin-bottom:10px; }
.ss-root summary:focus-visible, .ss-root a:focus-visible, .ss-root [data-goto]:focus-visible { outline:2px solid var(--ss-accent); outline-offset:2px; border-radius:6px; }
.ss-technical { margin-top:18px; border-top:1px dashed var(--ss-border); padding-top:6px; }

/* ---- Lists: attention, activity timeline -------------------------------------------------------- */
.ss-list { list-style:none; margin:0 !important; padding:0 !important; }
.ss-list li { display:grid; grid-template-columns:30px 1fr; gap:10px; align-items:start; padding:11px 0; border-top:1px solid var(--ss-border); font-size:13px; }
.ss-list li:first-child { border-top:0; }
.ss-list .lead { width:28px; height:28px; border-radius:8px; display:grid; place-items:center; }
.ss-list .lead.bad { background:var(--ss-bad-bg); color:var(--ss-bad); }
.ss-list .lead.warn { background:var(--ss-warn-bg); color:var(--ss-warn); }
.ss-list .lead.info { background:var(--ss-info-bg); color:var(--ss-info); }
.ss-list .t { font-weight:640; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
.ss-list li > .ss-chip { justify-content:center; margin-top:1px; }
.ss-list .d { color:var(--ss-muted); font-size:12.5px; margin-top:2px; overflow-wrap:anywhere; }
.ss-list .where, .ss-goto { display:inline-flex; align-items:center; gap:4px; color:var(--ss-accent); font-size:12.5px; font-weight:600;
  margin-top:5px; cursor:pointer; background:none; border:0; padding:0; }
.ss-goto:hover, .ss-list .where:hover { text-decoration:underline; }
.ss-timeline { list-style:none; margin:0 !important; padding:0 !important; position:relative; }
.ss-timeline li { position:relative; padding:0 0 14px 24px; font-size:13px; }
.ss-timeline li::before { content:""; position:absolute; left:5px; top:16px; bottom:0; width:2px; background:var(--ss-border); }
.ss-timeline li:last-child::before { display:none; }
.ss-timeline li > .ss-dot { position:absolute; left:1px; top:5px; width:10px; height:10px; box-shadow:0 0 0 3px var(--ss-surface); }
.ss-timeline .row { display:flex; justify-content:space-between; gap:8px; align-items:baseline; flex-wrap:wrap; }
.ss-timeline .t { font-weight:640; }
.ss-timeline .when { font-size:12px; color:var(--ss-subtle); white-space:nowrap; }
.ss-timeline .d { color:var(--ss-muted); font-size:12.5px; margin-top:2px; }

/* ---- Empty / error states -------------------------------------------------------------------------- */
.ss-empty { border:1px dashed var(--ss-border-strong); border-radius:var(--ss-radius); padding:30px 20px; text-align:center;
  background:var(--ss-surface); }
.ss-empty .em-ic { width:44px; height:44px; border-radius:12px; display:grid; place-items:center; margin:0 auto 10px;
  background:var(--ss-accent-soft); color:var(--ss-accent); }
.ss-empty.bad .em-ic { background:var(--ss-bad-bg); color:var(--ss-bad); }
.ss-empty.warn .em-ic { background:var(--ss-warn-bg); color:var(--ss-warn); }
.ss-empty .t { font-weight:650; font-size:15px; }
.ss-empty .d { color:var(--ss-muted); font-size:13px; margin:6px auto 0; max-width:620px; }

/* ---- Guided selection stepper ---------------------------------------------------------------------- */
.ss-stepper { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin:2px 0 4px; }
.ss-stepper .s { display:flex; align-items:center; gap:9px; font-size:12.5px; color:var(--ss-muted); padding:8px 10px;
  border-radius:10px; border:1px solid var(--ss-border); background:var(--ss-surface); min-width:0; }
.ss-stepper .s .n { width:22px; height:22px; border-radius:50%; display:grid; place-items:center; font-size:11.5px; font-weight:700;
  background:var(--ss-muted-bg); color:var(--ss-muted); flex:none; }
.ss-stepper .s .l { font-weight:620; color:var(--ss-text); }
.ss-stepper .s .v { font-size:12px; color:var(--ss-muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ss-stepper .s > div { min-width:0; }
.ss-stepper .s.done .n { background:var(--ss-ok-bg); color:var(--ss-ok); }
.ss-stepper .s.active { border-color:var(--ss-accent); box-shadow:0 0 0 3px var(--ss-accent-soft); }
.ss-stepper .s.active .n { background:var(--ss-accent); color:#fff; }

/* ---- Flow strip (journey at a glance) ------------------------------------------------------------- */
.ss-flow { display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; margin:6px 0 4px; }
.ss-flow .step { flex:1 1 118px; min-width:108px; border:1px solid var(--ss-border); border-radius:10px; padding:9px 11px;
  background:var(--ss-surface-2); }
.ss-flow .step .n { font-size:19px; font-weight:700; letter-spacing:-.01em; line-height:1.2; }
.ss-flow .step .l { font-size:12px; color:var(--ss-muted); line-height:1.35; margin-top:2px; }
.ss-flow .step.hl { border-color:color-mix(in srgb, var(--ss-accent) 50%, transparent); background:var(--ss-accent-soft); }
.ss-flow .arrow { align-self:center; color:var(--ss-subtle); line-height:0; }

/* ---- Pipeline stages (visual journey) --------------------------------------------------------------- */
.ss-journey { position:relative; display:grid; gap:10px; margin:8px 0 4px; }
.ss-root details.ss-stage { position:relative; margin:0 0 0 46px; padding:0; border-radius:12px; overflow:visible; box-shadow:var(--ss-shadow-sm); }
.ss-root details.ss-stage::before { content:""; position:absolute; left:-30px; top:44px; bottom:-12px; width:2px; background:var(--ss-border); }
.ss-root details.ss-stage:last-child::before { display:none; }
.ss-root details.ss-stage > summary { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:4px 14px; align-items:center;
  padding:11px 14px; margin:0; border:0; }
.ss-root details.ss-stage > summary::before { display:none; }
.ss-root details.ss-stage[open] > summary { border-bottom:1px solid var(--ss-border); margin:0; }
.ss-stage .node { position:absolute; left:-46px; top:9px; width:32px; height:32px; border-radius:10px; display:grid; place-items:center;
  background:var(--ss-accent-soft); color:var(--ss-accent); border:1px solid color-mix(in srgb, var(--ss-accent) 30%, transparent); }
.ss-stage.ok .node { background:var(--ss-ok-bg); color:var(--ss-ok); border-color:color-mix(in srgb, var(--ss-ok) 30%, transparent); }
.ss-stage.skipped .node { background:var(--ss-muted-bg); color:var(--ss-subtle); border-color:var(--ss-border); }
.ss-stage.failed .node { background:var(--ss-bad-bg); color:var(--ss-bad); border-color:color-mix(in srgb, var(--ss-bad) 30%, transparent); }
.ss-stage.warn .node { background:var(--ss-warn-bg); color:var(--ss-warn); border-color:color-mix(in srgb, var(--ss-warn) 30%, transparent); }
.ss-stage.skipped { opacity:.82; }
.ss-stage .head { min-width:0; }
.ss-stage .title { font-weight:680; font-size:14px; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.ss-stage .what { color:var(--ss-muted); font-size:12.5px; font-weight:400; margin-top:1px; }
.ss-stage .meta { display:flex; gap:6px; align-items:center; justify-content:flex-end; flex-wrap:wrap; }
.ss-stage .io { font-size:12.5px; font-weight:650; color:var(--ss-text); white-space:nowrap; }
.ss-stage .time { font-size:12px; color:var(--ss-muted); white-space:nowrap; display:inline-flex; gap:4px; align-items:center; }
.ss-stage .chev { width:8px; height:8px; border-right:2px solid var(--ss-subtle); border-bottom:2px solid var(--ss-subtle);
  transform:rotate(-45deg); transition:transform .15s; margin-left:4px; }
.ss-stage[open] .chev { transform:rotate(45deg); }
.ss-stage .body { padding:12px 14px 14px; font-size:13px; }
.ss-stage .body .ss-table-wrap { max-height:340px; overflow:auto; }
.ss-kv { display:grid; grid-template-columns:minmax(120px,200px) 1fr; gap:6px 14px; font-size:13px; margin:4px 0 8px; }
.ss-kv .k { color:var(--ss-muted); }
.ss-kv .v { overflow-wrap:anywhere; }
.ss-queries { display:flex; flex-direction:column; gap:6px; margin:4px 0; }
.ss-query { border:1px solid var(--ss-border); border-radius:8px; padding:7px 10px; background:var(--ss-surface-2); font-size:13px; }
.ss-legend { display:flex; gap:12px; flex-wrap:wrap; font-size:12px; color:var(--ss-muted); margin:6px 0 2px; }
.ss-legend span { display:inline-flex; align-items:center; gap:6px; }

/* ---- Quality: summary and metric cards ---------------------------------------------------------- */
.ss-summary { display:grid; gap:10px; }
.ss-summary .line { display:grid; grid-template-columns:34px 1fr; gap:10px; align-items:start; padding:10px 0; border-top:1px solid var(--ss-border); }
.ss-summary .line:first-child { border-top:0; padding-top:2px; }
.ss-summary .line .lead { width:32px; height:32px; border-radius:9px; display:grid; place-items:center; background:var(--ss-accent-soft); color:var(--ss-accent); }
.ss-summary .line .lead.ok { background:var(--ss-ok-bg); color:var(--ss-ok); }
.ss-summary .line .lead.warn { background:var(--ss-warn-bg); color:var(--ss-warn); }
.ss-summary .line .lead.bad { background:var(--ss-bad-bg); color:var(--ss-bad); }
.ss-summary .line .h { font-weight:650; font-size:13.5px; }
.ss-summary .line .p { color:var(--ss-muted); font-size:13px; }
.ss-jump { display:flex; gap:6px; flex-wrap:wrap; margin:6px 0 2px; }
.ss-jump a { font-size:12.5px; font-weight:600; padding:5px 10px; border-radius:999px; border:1px solid var(--ss-border);
  background:var(--ss-surface); color:var(--ss-muted) !important; text-decoration:none !important; cursor:pointer; }
.ss-jump a:hover { color:var(--ss-text) !important; border-color:var(--ss-border-strong); }
.ss-metrics { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:12px; margin:8px 0 6px; }
.ss-metric { position:relative; border:1px solid var(--ss-border); border-radius:var(--ss-radius); background:var(--ss-surface);
  padding:14px 15px 12px; min-width:0; display:flex; flex-direction:column; gap:5px; box-shadow:var(--ss-shadow-sm); }
.ss-metric.ok { box-shadow:inset 3px 0 0 var(--ss-ok), var(--ss-shadow-sm); }
.ss-metric.warn { box-shadow:inset 3px 0 0 var(--ss-warn), var(--ss-shadow-sm); }
.ss-metric.bad { box-shadow:inset 3px 0 0 var(--ss-bad), var(--ss-shadow-sm); }
.ss-metric .top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.ss-metric .k { font-size:13px; font-weight:680; display:flex; align-items:center; }
.ss-metric .dir { font-size:11px; font-weight:620; color:var(--ss-muted); white-space:nowrap; display:inline-flex; align-items:center; gap:3px; }
.ss-metric .v { font-size:24px; font-weight:700; letter-spacing:-.02em; line-height:1.15; }
.ss-metric .v.na { font-size:15px; color:var(--ss-muted); font-weight:620; }
.ss-metric .d { font-size:12.5px; }
.ss-metric .why { font-size:12.5px; color:var(--ss-muted); }
.ss-metric .why b { color:var(--ss-text); font-weight:620; }
.ss-metric .r, .ss-metric .s { font-size:12px; color:var(--ss-muted); }
.ss-metric details { border:0; background:transparent; padding:0; margin:4px 0 0; }
.ss-metric details > summary { font-size:12px; font-weight:620; padding:4px 0; color:var(--ss-accent); }
.ss-metric details > summary::before { border-color:var(--ss-accent); width:6px; height:6px; }
.ss-metric details[open] > summary { border-bottom:0; margin-bottom:4px; }
.ss-metric details p { font-size:12px; margin:4px 0; }
.ss-example { border-left:3px solid var(--ss-border); padding:4px 8px; color:var(--ss-muted); font-size:12px; margin-top:4px; }
.ss-group { margin:6px 0 22px; scroll-margin-top:70px; }
.ss-group-head { display:flex; flex-wrap:wrap; align-items:center; gap:6px 12px; margin:22px 0 4px; }
.ss-group-head .gic { width:30px; height:30px; border-radius:9px; display:grid; place-items:center; background:var(--ss-accent-soft); color:var(--ss-accent); }
.ss-group-head h3 { margin:0 !important; font-size:17px; font-weight:700; }
.ss-group-head .q { color:var(--ss-muted); font-size:13.5px; }
.ss-runline { font-size:12.5px; color:var(--ss-muted); margin:2px 0 8px; }
.ss-runline strong { color:var(--ss-text); }
.ss-verdict { display:flex; align-items:center; gap:12px; flex-wrap:wrap; border:1px solid var(--ss-border); border-radius:var(--ss-radius);
  background:var(--ss-surface); padding:12px 14px; margin:6px 0 10px; box-shadow:var(--ss-shadow-sm); }
.ss-verdict .big { font-size:26px; font-weight:700; letter-spacing:-.02em; }
.ss-verdict .txt { font-size:13px; color:var(--ss-muted); flex:1 1 300px; }

/* ---- Chat playground ----------------------------------------------------------------------------- */
.ss-context-bar { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; padding:10px 14px; border:1px solid var(--ss-border);
  border-radius:var(--ss-radius); background:var(--ss-surface); font-size:13px; box-shadow:var(--ss-shadow-sm); }
.ss-context-bar .item { display:inline-flex; align-items:center; gap:7px; color:var(--ss-muted); }
.ss-context-bar .item .ss-ic { color:var(--ss-accent); }
.ss-context-bar .item b { color:var(--ss-text); font-weight:640; }
#ss-chat { border-radius:var(--ss-radius) !important; }
.ss-evidence h3, .ss-evidence h4 { font-size:14px; margin:14px 0 6px; }
.ss-source { border:1px solid var(--ss-border); border-radius:10px; padding:10px 12px; background:var(--ss-surface); margin:8px 0; }
.ss-source .h { display:flex; gap:8px; align-items:flex-start; }
.ss-source .num { flex:none; width:22px; height:22px; border-radius:6px; display:grid; place-items:center; font-size:11.5px; font-weight:700;
  background:var(--ss-accent-soft); color:var(--ss-accent); }
.ss-source .ttl { font-weight:640; font-size:13.5px; line-height:1.35; }
.ss-source .url { font-size:12px; color:var(--ss-muted); overflow-wrap:anywhere; }
.ss-source .tags { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }
.ss-source details { border:0; padding:0; margin:6px 0 0; background:transparent; }
.ss-source details > summary { font-size:12px; padding:2px 0; color:var(--ss-accent); }
.ss-source details[open] > summary { border:0; margin-bottom:4px; }
.ss-source .excerpt { font-size:12.5px; color:var(--ss-muted); white-space:pre-wrap; max-height:220px; overflow:auto; }

/* ---- Pagination -------------------------------------------------------------------------------------- */
.ss-pager-info { font-size:12.5px; color:var(--ss-muted); }

/* ---- Gradio controls: small refinements ------------------------------------------------------------- */
.ss-toolbar { align-items:center !important; }
.ss-toolbar > button, .ss-head-row > button { flex:none !important; align-self:center; height:auto !important; min-height:34px; }
.ss-head-row { align-items:flex-start !important; }
.ss-tight { gap:8px !important; }
.ss-card-block { border:1px solid var(--ss-border) !important; border-radius:var(--ss-radius) !important; background:var(--ss-surface) !important;
  padding:12px 14px !important; box-shadow:var(--ss-shadow-sm); }

@media (max-width: 900px) {
  .ss-split { grid-template-columns:minmax(0,1fr); }
  .ss-stepper { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
@media (max-width: 720px) {
  .ss-grid-2, .ss-grid-3, .ss-pair { grid-template-columns:minmax(0,1fr); }
  .ss-facts, .ss-kpis { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .ss-health { grid-template-columns:minmax(0,1fr); }
  .ss-panel, .ss-fact, .ss-kpi { min-width:0; }
  .ss-bar { grid-template-columns:minmax(70px,110px) 1fr 70px; }
  .ss-kpi .v { font-size:21px; }
  .ss-page-head h2 { font-size:19px; }
  .ss-flow .arrow { display:none; }
  .ss-flow .step { flex:1 1 calc(50% - 6px); }
  .ss-root details.ss-stage { margin-left:36px; }
  .ss-stage .node { left:-38px; width:28px; height:28px; }
  .ss-root details.ss-stage::before { left:-25px; }
  .ss-root details.ss-stage > summary { grid-template-columns:minmax(0,1fr); }
  .ss-stage .meta { justify-content:flex-start; }
  .ss-kv { grid-template-columns:minmax(0,1fr); gap:2px; }
  .ss-kv .v { margin-bottom:6px; }
  .ss-brand .sub .site { display:none; }
  #ss-settings-btn { padding:0 10px !important; }
  #ss-nav > .tab-wrapper button[role="tab"] { padding:10px 10px 11px; font-size:13px; }
  .ss-hero .when { white-space:normal; }
}
@media (max-width: 600px) {
  /* Phones: icon-only shell controls; the selected tab keeps its label (all labels stay in
     the DOM for screen readers, and every button keeps its accessible name). */
  #ss-appbar > #ss-settings-btn { width:38px !important; min-width:38px !important; padding:0 !important; font-size:0 !important; }
  #ss-nav > .tab-wrapper .tab-container button { font-size:0 !important; gap:0; padding:10px 12px 11px; }
  #ss-nav > .tab-wrapper .tab-container button.selected { font-size:13px !important; gap:6px; }
  #ss-nav > .tab-wrapper button[data-tab-id]::before { width:18px; height:18px; }
  .ss-brand .name { font-size:15px; }
  .ss-brand .sub .env { display:none; }
}
@media (max-width: 480px) {
  .ss-facts, .ss-kpis { grid-template-columns:minmax(0,1fr); }
  .ss-stepper { grid-template-columns:minmax(0,1fr); }
  #ss-settings-btn .lbl-long { display:none; }
}
@media (prefers-reduced-motion: reduce) { .ss-root * { transition:none !important; animation:none !important; } }
"""
)


# --- Numbers -------------------------------------------------------------------------------


def round_value(value, digits: int = 3):
    return round(value, digits) if isinstance(value, float) else value


def format_value(value: float | None, unit: str) -> str:
    """Write a metric for people; a missing value is 'n/a', never 0."""
    if value is None:
        return NOT_AVAILABLE
    if unit == "percent":
        return f"{value:.1f}%"
    if unit == "score":
        return f"{value:.2f} / 5"
    if unit == "ms":
        return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:.3f}"


def format_difference(value: float | None, unit: str) -> str:
    if value is None:
        return NOT_AVAILABLE
    if value == 0:
        return "0"
    sign = "+" if value > 0 else "−"
    magnitude = abs(value)
    if unit == "percent":
        return f"{sign}{magnitude:.1f} pts"
    if unit == "score":
        # Three decimals: noise bands are ±0.15-0.25, and "+0.15 vs ±0.15" would hide
        # whether the change is inside or outside the band.
        return f"{sign}{magnitude:.3f}"
    if unit == "ms":
        return (
            f"{sign}{magnitude / 1000:.1f} s" if magnitude >= 1000 else f"{sign}{magnitude:.0f} ms"
        )
    if unit == "count":
        return f"{sign}{magnitude:,.0f}"
    return f"{sign}{magnitude:.3f}"


def format_noise(row: MetricRow) -> str:
    if row.noise is None:
        return ""
    return "±" + format_value(row.noise, row.unit).replace(" / 5", "")


def format_ms(value) -> str:
    """Milliseconds for people: '840 ms', '2.3 s'; anything not a number is 'n/a'."""
    if not isinstance(value, int | float):
        return NOT_AVAILABLE
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:,.0f} ms"


# --- Chips ---------------------------------------------------------------------------------------

VERDICT_CHIPS = {
    "better": ("▲ better", "ss-ok"),
    "worse": ("▼ worse", "ss-bad"),
    "~ same": ("~ within noise", "ss-neutral"),
    "n/a": ("n/a", "ss-neutral"),
}

STATUS_CHIPS = {
    COMPLETE: ("complete", "ss-ok"),
    INCOMPLETE: ("incomplete", "ss-warn"),
    ARCHIVED: ("archived", "ss-neutral"),
    UNREADABLE: ("unreadable", "ss-bad"),
}

# Component health, in plain words. "Not checked" is never shown as healthy.
HEALTH_WORDS = {"ok": "healthy", "warn": "degraded", "bad": "unavailable", "": "not checked"}
HEALTH_CHIPS = {"ok": "ss-ok", "warn": "ss-warn", "bad": "ss-bad", "": "ss-neutral"}


def chip(text: str, css: str) -> str:
    return f'<span class="ss-chip {css}">{escape(text)}</span>'


def verdict_chip(verdict: str) -> str:
    return chip(*VERDICT_CHIPS.get(verdict, (verdict, "ss-neutral")))


def status_chip(status: str) -> str:
    return chip(*STATUS_CHIPS.get(status, (status, "ss-neutral")))


def health_chip(state: str) -> str:
    """Healthy / Degraded / Unavailable / Not checked, with a status dot."""
    word = HEALTH_WORDS.get(state, "not checked")
    tone_ = state if state in ("ok", "warn", "bad") else ""
    return (
        f'<span class="ss-chip {HEALTH_CHIPS.get(state, "ss-neutral")}">'
        f'<span class="ss-dot {tone_}" aria-hidden="true"></span>{escape(word.capitalize())}</span>'
    )


# --- Blocks -----------------------------------------------------------------------------------


def wrap(html: str) -> str:
    """Every dashboard HTML block lives in .ss-root so the CSS variables apply."""
    return f'<div class="ss-root">{html}</div>'


def note(text: str, tone: str = "") -> str:
    return f'<div class="ss-note {tone}">{text}</div>'


def callout(title: str, body: str = "", tone_: str = "", icon_name: str | None = None) -> str:
    """A titled message box. `title` is escaped; `body` may hold HTML built by the caller."""
    name = icon_name or {"warn": "alert", "bad": "x-circle", "ok": "check-circle"}.get(
        tone_, "info"
    )
    text = f'<div class="b">{body}</div>' if body else ""
    return (
        f'<div class="ss-callout {tone_}" role="note">{icon(name, 16)}'
        f'<div><div class="t">{escape(title)}</div>{text}</div></div>'
    )


def tip(text: str, end: bool = False) -> str:
    """An info icon with a tooltip (hover or keyboard focus). `text` is escaped."""
    safe = escape(text, quote=True)
    css = "ss-tip end" if end else "ss-tip"
    return (
        f'<span class="{css}" tabindex="0" role="img" aria-label="{safe}" data-tip="{safe}">'
        f"{_svg('help-circle', 14)}</span>"
    )


def section_title(title: str, subtitle: str = "") -> str:
    sub = f'<span class="ss-sub">{subtitle}</span>' if subtitle else ""
    return f'<div class="ss-section-title"><h3>{escape(title)}</h3>{sub}</div>'


def card_head(title: str, subtitle: str = "", icon_name: str | None = None, aside: str = "") -> str:
    """A card's heading row. `subtitle` and `aside` are HTML built by the caller."""
    ic = icon(icon_name, 16) if icon_name else ""
    sub = f'<div class="ss-sub">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="ss-card-head"><div><h3>{ic}{escape(title)}</h3>{sub}</div>'
        f"{f'<div>{aside}</div>' if aside else ''}</div>"
    )


def card(
    title: str, body: str, subtitle: str = "", icon_name: str | None = None, aside: str = ""
) -> str:
    """A content card with a heading. `body`, `subtitle` and `aside` are caller-built HTML."""
    return (
        f'<section class="ss-card">{card_head(title, subtitle, icon_name, aside)}{body}</section>'
    )


def fact(label: str, value: str, sub: str = "") -> str:
    small = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="ss-fact"><div class="k">{escape(label)}</div><div class="v">{value}</div>{small}</div>'


def facts(items: list[str]) -> str:
    return f'<div class="ss-facts">{"".join(items)}</div>'


def kv(rows: list[tuple[str, str]]) -> str:
    """A two-column definition list. Labels are escaped; values are caller-built HTML."""
    body = "".join(f'<div class="k">{escape(k)}</div><div class="v">{v}</div>' for k, v in rows)
    return f'<div class="ss-kv">{body}</div>'


def goto(label: str, target: str) -> str:
    """An in-page link that switches to a navigation tab ('quality' or 'quality/runs')."""
    return (
        f'<a class="ss-goto" role="link" tabindex="0" data-goto="{escape(target, quote=True)}">'
        f"{escape(label)} {_svg('arrow-right', 13)}</a>"
    )


def _n(value: int | None) -> str:
    return NOT_AVAILABLE if value is None else f"{value:,}"


def metric_table(rows: list[MetricRow], current_label: str, reference_label: str) -> str:
    """Current vs reference, difference, noise band, verdict and sample sizes."""
    head = (
        "<tr><th>Metric</th>"
        f'<th class="num">{escape(current_label)}</th><th class="num">n</th>'
        f'<th class="num">{escape(reference_label)}</th><th class="num">n</th>'
        '<th class="num">Difference</th><th class="num">Noise band</th><th>Verdict</th></tr>'
    )
    body = []
    for row in rows:
        body.append(
            "<tr>"
            f'<td class="metric">{escape(row.name)}</td>'
            f'<td class="num">{format_value(row.current, row.unit)}</td>'
            f'<td class="num ss-muted">{_n(row.n_current)}</td>'
            f'<td class="num">{format_value(row.reference, row.unit)}</td>'
            f'<td class="num ss-muted">{_n(row.n_reference)}</td>'
            f'<td class="num">{format_difference(row.difference, row.unit)}</td>'
            f'<td class="num ss-muted">{format_noise(row)}</td>'
            f"<td>{verdict_chip(row.verdict)}</td>"
            "</tr>"
        )
    return f'<div class="ss-table-wrap"><table class="ss-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def html_table(
    frame: pd.DataFrame,
    numeric: tuple[str, ...] = (),
    html_columns: tuple[str, ...] = (),
    max_height: int | None = None,
    missing: str = NOT_AVAILABLE,
    nowrap: tuple[str, ...] = (),
) -> str:
    """
    A read-only HTML table. Values are escaped (line breaks kept), except in
    `html_columns`, which must hold HTML built by this module (chips, links).
    """
    if frame.empty:
        return '<p class="ss-muted">Nothing to show.</p>'
    head = "".join(
        f'<th class="num">{escape(str(c))}</th>' if c in numeric else f"<th>{escape(str(c))}</th>"
        for c in frame.columns
    )
    rows = []
    for _, record in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = record[column]
            if column in html_columns:
                cells.append(f"<td>{value}</td>")
                continue
            text = (
                missing
                if value is None or (isinstance(value, float) and pd.isna(value))
                else str(value)
            )
            css = ' class="num"' if column in numeric else ""
            css += ' style="white-space:nowrap"' if column in nowrap else ""
            cells.append(f"<td{css}>{escape(text).replace(chr(10), '<br>')}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    style = f' style="max-height:{max_height}px;overflow:auto"' if max_height else ""
    return (
        f'<div class="ss-table-wrap"{style}><table class="ss-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def bars(items: list[tuple[str, int]], total: int | None = None) -> str:
    """Horizontal bars for a distribution (label, count), largest first."""
    if not items:
        return '<p class="ss-muted">Nothing to show.</p>'
    top = max(count for _, count in items) or 1
    rows = []
    for label, count in items:
        share = f" · {100 * count / total:.0f}%" if total else ""
        rows.append(
            f'<div class="ss-bar"><span class="name" title="{escape(label)}">{escape(label)}</span>'
            f'<span class="track"><span class="fill" style="display:block;width:{100 * count / top:.1f}%"></span></span>'
            f'<span class="n">{count:,}{share}</span></div>'
        )
    return f'<div class="ss-bars">{"".join(rows)}</div>'


def meter(value: float | None, unit: str, tone_: str = "", label: str = "") -> str:
    """
    A thin bar showing where a value sits on its own scale (ratio 0-1, percent 0-100,
    score 1-5). Nothing is drawn for a missing value or a unit without a fixed scale.
    """
    if value is None:
        return ""
    if unit == "ratio":
        share = value
    elif unit == "percent":
        share = value / 100
    elif unit == "score":
        share = (value - 1) / 4
    else:
        return ""
    share = max(0.0, min(1.0, share))
    aria = (
        f' role="img" aria-label="{escape(label, quote=True)}"' if label else ' aria-hidden="true"'
    )
    return (
        f'<div class="ss-meter {tone_}"{aria}><span style="width:{100 * share:.1f}%"></span></div>'
    )


# --- Cards used by the evaluation tabs (unchanged behaviour) --------------------------------------


def tone(value: float | None, kind: str) -> str:
    """ok / warn / bad against the evaluation thresholds; '' when the value is missing."""
    if value is None or kind not in THRESHOLDS:
        return ""
    green, amber = THRESHOLDS[kind]
    return "ok" if value >= green else "warn" if value >= amber else "bad"


def card_value(value: float | None, kind: str) -> str:
    if value is None:
        return NOT_AVAILABLE
    if kind == "percent":
        return f"{value:.1f}%"
    if kind == "score":
        return f"{value:.2f} / 5"
    return f"{value:.4f}"


def cards(items: list[tuple[str, float | None, str]], footer: str) -> str:
    body = "".join(
        kpi(label, card_value(value, kind), "", tone(value, kind)) for label, value, kind in items
    )
    return wrap(f'<div class="ss-kpis">{body}</div><div class="ss-small-note">{footer}</div>')


# --- Console building blocks ---------------------------------------------------------------------


def kpi(
    label: str,
    value: str,
    source: str = "",
    tone_: str = "",
    *,
    icon_name: str | None = None,
    help_text: str = "",
) -> str:
    """A headline number. `value` and `source` are HTML built by the caller (escape first)."""
    small = f'<div class="s">{source}</div>' if source else ""
    ic = icon(icon_name, 15) if icon_name else ""
    helper = tip(help_text) if help_text else ""
    return (
        f'<div class="ss-kpi {tone_}"><div class="k">{ic}<span>{escape(label)}</span>{helper}</div>'
        f'<div class="v">{value}</div>{small}</div>'
    )


def kpis(items: list[str]) -> str:
    return f'<div class="ss-kpis">{"".join(items)}</div>'


def status_pill(name: str, state: str, detail: str = "") -> str:
    """state: ok / warn / bad / '' (not checked). Text is escaped here."""
    words = HEALTH_WORDS.get(state, "not checked")
    extra = f'<span class="d">· {escape(detail)}</span>' if detail else ""
    return (
        f'<span class="ss-pill {state}" role="status"><span class="dot" aria-hidden="true"></span>'
        f"<span><strong>{escape(name)}</strong> {words}</span>{extra}</span>"
    )


def health_card(name: str, state: str, detail: str, explanation: str, icon_name: str) -> str:
    """One component's health: name, Healthy/Degraded/Unavailable/Not checked, detail, meaning."""
    return (
        f'<div class="ss-health-card" role="status" aria-label="{escape(name, quote=True)}: '
        f'{HEALTH_WORDS.get(state, "not checked")}">'
        f'<div class="top"><span class="name">{icon(icon_name, 15)}<strong>{escape(name)}</strong>'
        f"{tip(explanation) if explanation else ''}</span>{health_chip(state)}</div>"
        f'<div class="detail">{escape(detail)}</div></div>'
    )


def empty_state(title: str, body: str = "", icon_name: str = "search", tone_: str = "") -> str:
    """A calm placeholder for 'nothing here yet'. `body` may hold simple HTML built by the caller."""
    detail = f'<div class="d">{body}</div>' if body else ""
    return wrap(
        f'<div class="ss-empty {tone_}"><div class="em-ic">{_svg(icon_name, 20)}</div>'
        f'<div class="t">{escape(title)}</div>{detail}</div>'
    )


def error_state(title: str, body: str = "") -> str:
    """A failure placeholder: what went wrong, in plain words. `body` is caller-built HTML."""
    return empty_state(title, body, "x-circle", "bad")


def badge(text: str, kind: str = "") -> str:
    return f'<span class="ss-badge {kind}">{escape(text)}</span>'


def breadcrumbs(parts: list[tuple[str, str | None]]) -> str:
    """'Quality › Scorecard'. Each part is (label, data-goto target or None for the current page)."""
    items = []
    for index, (label, target) in enumerate(parts):
        if index:
            items.append('<span class="sep" aria-hidden="true">›</span>')
        if target and index < len(parts) - 1:
            items.append(
                f'<a role="link" tabindex="0" data-goto="{escape(target, quote=True)}">{escape(label)}</a>'
            )
        else:
            items.append(f'<span class="here" aria-current="page">{escape(label)}</span>')
    return f'<nav class="ss-crumbs" aria-label="Breadcrumb">{"".join(items)}</nav>'


def page_head(
    title: str,
    description: str = "",
    badges: list[str] | None = None,
    crumbs: list[tuple[str, str | None]] | None = None,
) -> str:
    """The heading of a console page: breadcrumbs, title, one-line purpose and badges."""
    marks = " ".join(badges or [])
    text = f'<p class="ss-lede">{description}</p>' if description else ""
    trail = breadcrumbs(crumbs) if crumbs else ""
    return wrap(f'{trail}<div class="ss-page-head"><h2>{escape(title)}</h2>{marks}</div>{text}')


def stepper(steps: list[tuple[str, str, str]]) -> str:
    """
    A guided-selection progress row: (label, value, state) per step, state one of
    done / active / todo. Labels and values are escaped.
    """
    items = []
    for number, (label, value, state) in enumerate(steps, 1):
        mark = _svg("check", 12) if state == "done" else str(number)
        current = ' aria-current="step"' if state == "active" else ""
        items.append(
            f'<div class="s {state}"{current}>'
            f'<span class="n">{mark}</span><div><div class="l">{escape(label)}</div>'
            f'<div class="v" title="{escape(value, quote=True)}">{escape(value)}</div></div></div>'
        )
    return (
        f'<div class="ss-stepper" role="list" aria-label="Selection steps">{"".join(items)}</div>'
    )


def timeline(items: list[dict]) -> str:
    """
    A vertical activity list. Each item: title, detail, when, tone (ok/warn/bad/info/''),
    and optional chip (HTML built by the caller). Text is escaped.
    """
    if not items:
        return '<p class="ss-muted">No recorded activity yet.</p>'
    rows = []
    for item in items:
        chip_html = item.get("chip", "")
        rows.append(
            f'<li><span class="ss-dot {item.get("tone", "")}" aria-hidden="true"></span>'
            f'<div class="row"><span class="t">{escape(item["title"])}</span>'
            f'<span class="when">{escape(item.get("when", ""))}</span></div>'
            f'<div class="d">{chip_html} {escape(item.get("detail", ""))}</div></li>'
        )
    return f'<ul class="ss-timeline">{"".join(rows)}</ul>'


def flow(steps: list[tuple[str, str, bool]]) -> str:
    """A left-to-right journey strip: (number or short value, label, highlighted). Escaped."""
    parts = []
    for index, (value, label, highlight) in enumerate(steps):
        if index:
            parts.append(f'<span class="arrow">{_svg("arrow-right", 14)}</span>')
        parts.append(
            f'<div class="step{" hl" if highlight else ""}"><div class="n">{escape(value)}</div>'
            f'<div class="l">{escape(label)}</div></div>'
        )
    return f'<div class="ss-flow">{"".join(parts)}</div>'


def stage(
    title: str,
    what: str,
    body: str,
    *,
    icon_name: str,
    state: str = "",
    chips: str = "",
    io: str = "",
    time: str = "",
    open_: bool = False,
) -> str:
    """
    One expandable pipeline stage card. `title`, `what`, `io` and `time` are escaped;
    `body` and `chips` are HTML built by the caller. state: ok / skipped / failed / warn / ''.
    """
    timing = f'<span class="time">{_svg("clock", 12)}{escape(time)}</span>' if time else ""
    flow_text = f'<span class="io">{escape(io)}</span>' if io else ""
    return (
        f'<details class="ss-stage {state}"{" open" if open_ else ""}>'
        f'<summary><span class="node">{_svg(icon_name, 16)}</span>'
        f'<div class="head"><div class="title">{escape(title)} {chips}</div>'
        f'<div class="what">{escape(what)}</div></div>'
        f'<div class="meta">{flow_text}{timing}<span class="chev" aria-hidden="true"></span></div></summary>'
        f'<div class="body">{body}</div></details>'
    )


def journey(stages: list[str]) -> str:
    return f'<div class="ss-journey">{"".join(stages)}</div>'


GATEWAY_BADGE = "Calls the AI gateway"
READ_ONLY_BADGE = "Read-only · saved data"
