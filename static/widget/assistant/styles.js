/**
 * The widget's stylesheet, inside its shadow root: nothing here reaches the host page, and the host
 * page's CSS reaches in only through the documented `--ia-*` custom properties.
 *
 * Colours come from the site's branding (theme.js), applied as soon as `GET /v1/config` answers.
 * The defaults below are deliberately neutral (slate and blue), so a site that configures no colours
 * - or whose config cannot be loaded - never shows another company's brand.
 */
export const STYLES = `
:host {
  --ia-primary: #334155;
  --ia-on-primary: #ffffff;
  --ia-accent: #2563eb;
  --ia-accent-ink: #1d4ed8;
  --ia-surface: #ffffff;
  --ia-canvas: #f6f7f9;
  --ia-text: #1d2127;
  --ia-muted: #5c6370;
  --ia-border: #e2e5ea;
  --ia-border-strong: #cdd2d9;
  --ia-danger: #b42318;
  --ia-danger-soft: #fef3f2;
  --ia-accent-soft: color-mix(in srgb, var(--ia-accent) 9%, var(--ia-surface));
  --ia-radius: 16px;
  --ia-font: system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  --ia-z-index: 2147483000;
  --ia-panel-width: 412px;
  --ia-panel-height: 700px;
  --ia-gap: 20px;
  --ia-shadow: 0 28px 70px -20px rgb(16 24 40 / 30%), 0 8px 24px -8px rgb(16 24 40 / 14%), 0 0 0 1px rgb(16 24 40 / 4%);

  /* The host itself takes no space: the launcher and panel are fixed-position children, so a closed
     widget never sits over the host page's content. */
  display: block;
  position: static;
  width: 0;
  height: 0;
  font-family: var(--ia-font);
  font-size: 15px;
  line-height: 1.55;
  color: var(--ia-text);
  -webkit-text-size-adjust: 100%;
}

*, *::before, *::after { box-sizing: border-box; }
[hidden] { display: none !important; }

button, textarea { font: inherit; color: inherit; }
button { cursor: pointer; border: 0; background: none; padding: 0; }
a { color: inherit; }

:where(button, a, textarea, [tabindex]):focus-visible {
  outline: 2px solid var(--ia-accent);
  outline-offset: 2px;
  border-radius: 6px;
}

.sr-only {
  position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0;
}

/* --- Launcher ---------------------------------------------------------------------------------- */

.launcher {
  position: fixed;
  right: var(--ia-gap);
  bottom: var(--ia-gap);
  z-index: var(--ia-z-index);
  display: inline-flex;
  align-items: center;
  gap: 9px;
  min-height: 48px;
  padding: 0 20px 0 16px;
  border-radius: 999px;
  background: var(--ia-primary);
  color: var(--ia-on-primary);
  font-weight: 600;
  font-size: 15px;
  letter-spacing: 0.005em;
  box-shadow: 0 10px 28px -8px rgb(16 24 40 / 40%);
  transition: transform 140ms ease, box-shadow 140ms ease;
}
.launcher:hover { transform: translateY(-1px); box-shadow: 0 14px 32px -8px rgb(16 24 40 / 45%); }
:host([data-position='bottom-left']) .launcher { right: auto; left: var(--ia-gap); }

/* --- Panel ------------------------------------------------------------------------------------- */

.panel {
  position: fixed;
  right: var(--ia-gap);
  bottom: var(--ia-gap);
  z-index: var(--ia-z-index);
  width: min(var(--ia-panel-width), calc(100vw - (var(--ia-gap) * 2)));
  height: min(var(--ia-panel-height), calc(100vh - (var(--ia-gap) * 2)));
  height: min(var(--ia-panel-height), calc(100dvh - (var(--ia-gap) * 2)));
  display: flex;
  flex-direction: column;
  /* Always opaque: the surface colour is painted over a solid base, so a translucent
     --ia-surface set by a host page can never let the page show through the panel. */
  background-color: #ffffff;
  background-image: linear-gradient(var(--ia-surface), var(--ia-surface));
  isolation: isolate;
  border: 1px solid var(--ia-border);
  border-radius: var(--ia-radius);
  box-shadow: var(--ia-shadow);
  overflow: hidden;
  container-type: inline-size;
  animation: ia-rise 180ms ease-out;
}
:host([data-position='bottom-left']) .panel { right: auto; left: var(--ia-gap); }

/* Motion only - no opacity fade, so the panel is never see-through, even while it opens. */
@keyframes ia-rise { from { transform: translateY(10px) scale(0.985); } to { transform: none; } }

.header {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 10px 14px 18px;
  border-bottom: 1px solid var(--ia-border);
  background: var(--ia-surface);
  flex: 0 0 auto;
}
.mark {
  width: 38px; height: 38px; flex: 0 0 auto;
  display: grid; place-items: center;
  border-radius: 10px;
  background: var(--ia-primary);
  color: var(--ia-on-primary);
  font-weight: 700; font-size: 16px;
  box-shadow: inset 0 -2px 0 var(--ia-accent);
}
.identity { min-width: 0; flex: 1 1 auto; }
.title {
  margin: 0; font-size: 16px; font-weight: 650; letter-spacing: -0.01em; line-height: 1.3;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.title:focus { outline: none; }
.subtitle {
  margin: 1px 0 0; font-size: 12.5px; color: var(--ia-muted); line-height: 1.35;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.actions { display: flex; align-items: center; gap: 2px; flex: 0 0 auto; }
.icon-button {
  width: 38px; height: 38px;
  display: inline-grid; place-items: center;
  border-radius: 10px;
  color: var(--ia-muted);
  text-decoration: none;
  transition: background-color 120ms ease, color 120ms ease;
}
.icon-button:hover { background: var(--ia-canvas); color: var(--ia-text); }

/* --- Confirmation ------------------------------------------------------------------------------ */

.confirm {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  padding: 12px 16px;
  background: var(--ia-canvas);
  border-bottom: 1px solid var(--ia-border);
  font-size: 13.5px;
}
.confirm p { margin: 0; flex: 1 1 220px; }
.confirm-actions { display: flex; gap: 8px; margin-left: auto; }

.button {
  min-height: 36px; padding: 0 14px; border-radius: 9px;
  font-size: 13.5px; font-weight: 600;
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  transition: background-color 120ms ease, border-color 120ms ease, filter 120ms ease;
}
.button-primary { background: var(--ia-primary); color: var(--ia-on-primary); }
.button-primary:hover { filter: brightness(1.12); }
.button-secondary { background: var(--ia-surface); border: 1px solid var(--ia-border-strong); color: var(--ia-text); }
.button-secondary:hover { border-color: var(--ia-text); }

/* --- Body: welcome + transcript ---------------------------------------------------------------- */

.body {
  position: relative;
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
  scroll-padding-bottom: 16px;
  background: var(--ia-surface);
}

.welcome { padding: 22px 20px 18px; }
.welcome-title { margin: 0 0 6px; font-size: 20px; line-height: 1.25; font-weight: 650; letter-spacing: -0.015em; }
.welcome-text { margin: 0 0 18px; color: var(--ia-muted); font-size: 14px; line-height: 1.5; }
.welcome-text a { color: var(--ia-accent-ink); font-weight: 550; padding-block: 6px; text-underline-offset: 2px; }
.discovery-label, .followups-label {
  margin: 0 0 8px; font-size: 11.5px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ia-muted);
}
.discovery {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column;
  border: 1px solid var(--ia-border); border-radius: 12px; overflow: hidden;
  background: var(--ia-surface);
}
.discovery li { display: flex; }
.discovery li + li { border-top: 1px solid var(--ia-border); }
.discovery-card {
  width: 100%;
  display: flex; align-items: center; gap: 12px;
  min-height: 52px; padding: 9px 12px;
  text-align: left;
  transition: background-color 120ms ease;
}
.discovery-card:hover:not(:disabled) { background: var(--ia-accent-soft); }
.discovery-card:focus-visible { outline-offset: -2px; border-radius: 0; }
.discovery-card:disabled { cursor: default; opacity: 0.6; }
.discovery-icon {
  width: 32px; height: 32px; flex: 0 0 auto;
  display: grid; place-items: center;
  border-radius: 9px;
  background: var(--ia-accent-soft);
  color: var(--ia-accent-ink);
}
.discovery-words { display: flex; flex-direction: column; min-width: 0; flex: 1 1 auto; }
.discovery-title { font-size: 13.5px; font-weight: 600; line-height: 1.3; color: var(--ia-text); }
.discovery-text { font-size: 12.5px; line-height: 1.35; color: var(--ia-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.discovery-chevron { flex: 0 0 auto; display: grid; color: var(--ia-muted); transition: transform 120ms ease, color 120ms ease; }
.discovery-card:hover:not(:disabled) .discovery-chevron { color: var(--ia-accent-ink); transform: translateX(2px); }
.welcome-contact { margin: 16px 0 0; font-size: 13px; color: var(--ia-muted); }
.welcome-contact a, .inline-link {
  color: var(--ia-accent-ink); font-weight: 600; text-decoration: underline;
  text-underline-offset: 2px; text-decoration-thickness: 1px;
}

@container (max-width: 330px) {
  .discovery-text { display: none; }
}

.transcript { padding: 18px 18px 8px; display: flex; flex-direction: column; gap: 18px; }

.message { display: flex; flex-direction: column; min-width: 0; }
.message-user { align-self: flex-end; align-items: flex-end; max-width: 86%; }
.message-user .bubble {
  padding: 10px 14px;
  border-radius: 14px 14px 4px 14px;
  background: var(--ia-primary);
  color: var(--ia-on-primary);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.time { font-size: 11.5px; color: var(--ia-muted); margin-top: 4px; }
.meta .time { margin-top: 0; }
.meta .time::before { content: '·'; margin-right: 8px; }
.transcript:focus { outline: none; }

.message-assistant { align-self: stretch; }
.meta { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12.5px; color: var(--ia-muted); }
.meta-mark {
  width: 22px; height: 22px; border-radius: 6px; display: grid; place-items: center;
  background: var(--ia-primary); color: var(--ia-on-primary); font-size: 11px; font-weight: 700;
}
.meta-name { font-weight: 600; color: var(--ia-text); }

.answer { overflow-wrap: anywhere; color: var(--ia-text); line-height: 1.6; }
.answer > :first-child { margin-top: 0; }
.answer > :last-child { margin-bottom: 0; }
.answer p { margin: 0 0 10px; }
.answer h3, .answer h4, .answer h5 { margin: 16px 0 6px; line-height: 1.3; letter-spacing: -0.01em; }
.answer h3 { font-size: 16px; font-weight: 650; }
.answer h4 { font-size: 15px; font-weight: 650; }
.answer h5 { font-size: 14px; font-weight: 650; }
.answer ul, .answer ol { margin: 0 0 10px; padding-left: 22px; }
.answer li { margin: 0 0 6px; padding-left: 2px; }
.answer li > ul, .answer li > ol { margin: 6px 0 0; }
.answer li::marker { color: var(--ia-muted); }
.answer a {
  color: var(--ia-accent-ink); font-weight: 550; text-decoration: underline;
  text-decoration-thickness: 1px; text-underline-offset: 2px;
}
.answer a:hover { text-decoration-thickness: 2px; }
.answer code {
  font-family: ui-monospace, 'SF Mono', 'Cascadia Mono', Menlo, Consolas, monospace;
  font-size: 0.88em; padding: 1px 5px; border-radius: 5px; background: var(--ia-canvas);
  border: 1px solid var(--ia-border);
}
.answer pre {
  margin: 10px 0; padding: 12px 14px; border-radius: 10px;
  background: var(--ia-canvas); border: 1px solid var(--ia-border);
  overflow-x: auto; font-size: 13px; line-height: 1.5;
}
.answer pre code { padding: 0; border: 0; background: none; font-size: inherit; white-space: pre; }
.answer blockquote { margin: 0 0 10px; padding: 2px 0 2px 12px; border-left: 3px solid var(--ia-border-strong); color: var(--ia-muted); }
.answer hr { border: 0; border-top: 1px solid var(--ia-border); margin: 14px 0; }
.table-scroll { margin: 10px 0 12px; overflow-x: auto; border: 1px solid var(--ia-border); border-radius: 10px; }
.answer table { border-collapse: collapse; width: 100%; font-size: 13.5px; line-height: 1.45; }
.answer th, .answer td { padding: 8px 12px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--ia-border); min-width: 96px; }
.answer th { background: var(--ia-canvas); font-weight: 600; white-space: nowrap; }
.answer tbody tr:last-child td { border-bottom: 0; }

.progress { list-style: none; margin: 2px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px; font-size: 13.5px; color: var(--ia-muted); }
.step { display: flex; align-items: center; gap: 10px; min-height: 22px; }
.step-done svg { flex: 0 0 auto; width: 20px; color: var(--ia-accent-ink); }
.step-now { color: var(--ia-text); }
.step-now .dots { width: 20px; justify-content: center; }
.dots { display: inline-flex; gap: 4px; }
.dots i { width: 6px; height: 6px; border-radius: 50%; background: var(--ia-accent); animation: ia-pulse 1.2s infinite ease-in-out; }
.dots i:nth-child(2) { animation-delay: 0.15s; }
.dots i:nth-child(3) { animation-delay: 0.3s; }
@keyframes ia-pulse { 0%, 70%, 100% { opacity: 0.25; transform: scale(0.85); } 35% { opacity: 1; transform: none; } }
.caret { display: inline-block; width: 7px; height: 1.05em; margin-left: 2px; vertical-align: -0.15em; background: var(--ia-accent); border-radius: 1px; animation: ia-blink 1s steps(2) infinite; }
@keyframes ia-blink { 50% { opacity: 0; } }

.note { margin: 10px 0 0; font-size: 12.5px; color: var(--ia-muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.note > svg { flex: 0 0 auto; }
.note-text { flex: 1 1 160px; }
.note .ghost { margin-left: auto; color: var(--ia-accent-ink); }

.failure {
  margin-top: 10px; padding: 11px 12px 11px 14px;
  border: 1px solid color-mix(in srgb, var(--ia-danger) 25%, var(--ia-surface));
  border-left: 3px solid var(--ia-danger);
  border-radius: 10px; background: var(--ia-danger-soft);
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px;
}
.failure-text { margin: 0; flex: 1 1 200px; font-size: 13.5px; color: var(--ia-text); }
.failure-title { display: block; font-weight: 650; color: var(--ia-danger); }

/* --- Sources ------------------------------------------------------------------------------------ */

.sources { margin-top: 14px; border-top: 1px solid var(--ia-border); padding-top: 10px; }
.sources-toggle {
  display: inline-flex; align-items: center; gap: 6px;
  min-height: 32px; padding: 0 8px 0 0;
  font-size: 12.5px; font-weight: 650; letter-spacing: 0.04em; text-transform: uppercase; color: var(--ia-muted);
}
.sources-toggle:hover { color: var(--ia-text); }
.sources-toggle svg { transition: transform 140ms ease; }
.sources-toggle[aria-expanded='false'] svg { transform: rotate(-90deg); }
.source-count {
  min-width: 20px; height: 20px; padding: 0 6px; border-radius: 999px;
  display: inline-grid; place-items: center;
  background: var(--ia-canvas); border: 1px solid var(--ia-border);
  font-size: 11.5px; letter-spacing: 0; color: var(--ia-text);
}
.source-list { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 7px; }
.source-card {
  display: grid; grid-template-columns: auto 1fr auto; align-items: start; gap: 2px 10px;
  padding: 10px 12px;
  border: 1px solid var(--ia-border); border-radius: 10px;
  background: var(--ia-canvas);
  text-decoration: none; color: var(--ia-text);
  transition: border-color 120ms ease, background-color 120ms ease;
}
a.source-card:hover { border-color: color-mix(in srgb, var(--ia-accent) 55%, var(--ia-border)); background: var(--ia-accent-soft); }
.source-index {
  grid-row: span 2; width: 22px; height: 22px; border-radius: 6px; display: grid; place-items: center;
  background: var(--ia-surface); border: 1px solid var(--ia-border); font-size: 11.5px; font-weight: 650; color: var(--ia-muted);
}
.source-title {
  font-size: 13.5px; font-weight: 600; line-height: 1.35;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
.source-external { grid-row: span 2; color: var(--ia-muted); margin-top: 2px; }
.source-meta { display: flex; align-items: center; gap: 6px; min-width: 0; font-size: 12px; color: var(--ia-muted); }
.source-label {
  flex: 0 0 auto; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  background: var(--ia-accent-soft); color: var(--ia-accent-ink);
}
.source-address { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sources-more { margin-top: 6px; min-height: 32px; font-size: 13px; font-weight: 600; color: var(--ia-accent-ink); }
.sources-more:hover { text-decoration: underline; }

/* --- Message actions + follow-ups --------------------------------------------------------------- */

.message-actions { display: flex; gap: 4px; margin-top: 8px; }
.ghost {
  min-height: 32px; padding: 0 10px; border-radius: 8px;
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 12.5px; font-weight: 600; color: var(--ia-muted);
  transition: background-color 120ms ease, color 120ms ease;
}
.ghost:hover { background: var(--ia-canvas); color: var(--ia-text); }

.followups { padding: 4px 18px 16px; }
.followups-list { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 7px; }
.followup {
  display: inline-flex; align-items: center; gap: 8px;
  min-height: 36px; padding: 7px 14px; border-radius: 999px;
  border: 1px solid var(--ia-border); background: var(--ia-surface);
  font-size: 13.5px; text-align: left; color: var(--ia-text);
  transition: border-color 120ms ease, background-color 120ms ease;
}
.followup svg { color: var(--ia-accent-ink); flex: 0 0 auto; }
.followup:hover { border-color: color-mix(in srgb, var(--ia-accent) 55%, var(--ia-border)); background: var(--ia-accent-soft); }

.jump {
  position: absolute; right: 16px; bottom: 12px; z-index: 1;
  width: 36px; height: 36px; border-radius: 50%;
  display: grid; place-items: center;
  background: var(--ia-surface); color: var(--ia-text);
  border: 1px solid var(--ia-border-strong);
  box-shadow: 0 6px 16px -6px rgb(16 24 40 / 30%);
}
.jump:hover { color: var(--ia-accent-ink); }
.body-wrap { position: relative; flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }

/* --- Notice + composer -------------------------------------------------------------------------- */

.notice {
  margin: 0 14px 8px; padding: 10px 12px;
  border: 1px solid color-mix(in srgb, var(--ia-danger) 25%, var(--ia-surface));
  border-left: 3px solid var(--ia-danger);
  border-radius: 10px; background: var(--ia-danger-soft);
  display: flex; align-items: flex-start; gap: 10px; font-size: 13.5px;
}
.notice-text { margin: 0; flex: 1 1 auto; }
.notice .icon-button { width: 28px; height: 28px; margin: -3px -4px 0 0; }

.composer { padding: 12px 14px 4px; flex: 0 0 auto; border-top: 1px solid var(--ia-border); background: var(--ia-surface); }
.field {
  display: flex; align-items: flex-end; gap: 8px;
  padding: 6px 6px 6px 14px;
  border: 1px solid var(--ia-border-strong); border-radius: 12px;
  background: var(--ia-surface);
  transition: border-color 120ms ease, box-shadow 120ms ease;
}
.field:focus-within { border-color: var(--ia-accent-ink); box-shadow: 0 0 0 3px color-mix(in srgb, var(--ia-accent) 16%, transparent); }
.field textarea {
  flex: 1 1 auto; min-width: 0;
  min-height: 36px; max-height: 148px;
  padding: 7px 0; border: 0; outline: none; resize: none;
  background: transparent; line-height: 1.45; font-size: 15px;
}
.field textarea::placeholder { color: var(--ia-muted); opacity: 1; }
.send {
  width: 38px; height: 38px; flex: 0 0 auto; border-radius: 10px;
  display: grid; place-items: center;
  background: var(--ia-primary); color: var(--ia-on-primary);
  transition: filter 120ms ease, opacity 120ms ease;
}
.send:hover:not(:disabled) { filter: brightness(1.15); }
.send:disabled { opacity: 0.4; cursor: default; }
.send[data-mode='stop'] {
  width: auto; padding: 0 12px 0 10px; gap: 6px;
  display: inline-flex; align-items: center;
  background: var(--ia-surface); color: var(--ia-text); border: 1px solid var(--ia-border-strong);
  font-size: 13px; font-weight: 600;
}
.send[data-mode='stop']:hover { border-color: var(--ia-text); }
.composer-foot {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
  padding: 6px 2px 10px; font-size: 11.5px; line-height: 1.4; color: var(--ia-muted);
}
.disclaimer { margin: 0; }
.counter { flex: 0 0 auto; font-variant-numeric: tabular-nums; }
.counter[data-over='true'] { color: var(--ia-danger); font-weight: 650; }

/* --- Phones: a full-screen sheet, designed for the thumb rather than shrunk from desktop -------- */

@media (max-width: 520px) {
  .launcher { right: 16px; bottom: max(16px, env(safe-area-inset-bottom)); }
  :host([data-position='bottom-left']) .launcher { left: 16px; }
  .panel, :host([data-position='bottom-left']) .panel {
    inset: 0;
    width: 100%;
    height: 100vh;
    height: var(--ia-viewport-height, 100dvh);
    border: 0;
    border-radius: 0; box-shadow: none;
    animation: none;
    padding-inline: env(safe-area-inset-left) env(safe-area-inset-right);
  }
  .header { padding: max(10px, env(safe-area-inset-top)) 8px 10px 16px; }
  .icon-button { width: 44px; height: 44px; }
  .welcome { padding: 22px 16px 16px; }
  .welcome-title { font-size: 20px; }
  .transcript { padding: 16px 16px 8px; }
  .followups { padding: 2px 16px 14px; }
  .composer { padding: 10px 12px 2px; }
  .composer-foot { padding-bottom: max(8px, env(safe-area-inset-bottom)); }
  .send { width: 42px; height: 42px; }
  /* 16px stops iOS Safari zooming the page when the composer is focused. */
  .field textarea { font-size: 16px; }
}

@media (pointer: coarse) {
  .ghost, .sources-toggle, .sources-more { min-height: 40px; }
  .followup { min-height: 44px; }
  .discovery-card { min-height: 56px; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .dots i { opacity: 0.7; }
  .caret { display: none; }
}

@media (forced-colors: active) {
  .launcher, .send, .message-user .bubble, .button-primary { border: 1px solid CanvasText; }
  .dots i, .caret { background: CanvasText; }
}
`;
