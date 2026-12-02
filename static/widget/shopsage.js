"use strict";
(() => {
  // src/client/read-sse.js
  async function* readSse(body) {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buffered = "";
    try {
      for (; ; ) {
        const { done, value } = await reader.read();
        if (done) break;
        buffered += decoder.decode(value, { stream: true });
        const blocks = buffered.split("\n\n");
        buffered = blocks.pop() ?? "";
        yield* parseEvents(blocks);
      }
    } finally {
      reader.releaseLock();
    }
  }
  function* parseEvents(blocks) {
    for (const block of blocks) {
      const event = parseEvent(block);
      if (event !== void 0) yield event;
    }
  }
  function parseEvent(block) {
    let name;
    const data = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) name = line.slice("event:".length).trim();
      else if (line.startsWith("data:")) data.push(line.slice("data:".length).trimStart());
    }
    if (name === void 0 || data.length === 0) return void 0;
    try {
      return { name, data: JSON.parse(data.join("\n")) };
    } catch {
      return void 0;
    }
  }

  // src/client/create-api-client.js
  function createApiClient(options) {
    const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    const base = options.backendUrl.replace(/\/+$/u, "");
    const tokens = createTokenHolder({ url: options.tokenUrl, fetchImpl });
    const sessionToken = tokens.current;
    const send = async (path, init) => {
      const bearer = await sessionToken();
      const response = await fetchImpl(`${base}${path}`, {
        method: init.body === void 0 ? "GET" : "POST",
        headers: {
          accept: init.accept ?? "application/json",
          ...init.body === void 0 ? {} : { "content-type": "application/json" },
          ...bearer === void 0 ? {} : { authorization: `Bearer ${bearer}` }
        },
        ...init.body === void 0 ? {} : { body: JSON.stringify(init.body) },
        ...init.signal === void 0 ? {} : { signal: init.signal }
      });
      if (response.status === 401 && init.retried !== true && options.tokenUrl !== void 0) {
        await sessionToken({ force: true });
        return send(path, { ...init, retried: true });
      }
      return response;
    };
    return {
      /** @returns {Promise<any>} */
      async config() {
        const response = await fetchImpl(`${base}/v1/config`, {
          headers: { accept: "application/json" }
        });
        if (!response.ok) throw new Error(`config request failed with ${response.status}`);
        return response.json();
      },
      /**
       * @param {{ message: string, conversationId?: string, signal?: AbortSignal }} input
       * @returns {Promise<any>}
       */
      async ask(input) {
        const response = await send("/v1/chat", {
          body: toRequestBody(input),
          ...input.signal === void 0 ? {} : { signal: input.signal }
        });
        if (!response.ok) throw await toError(response);
        return response.json();
      },
      /**
       * Confirm a prepared cart change.
       *
       * The **only** mutating call this client can make, and it takes no cart contents — just the id of
       * something the backend already prepared and stored. There is deliberately no `addToCart` here: a
       * page cannot ask for a basket change, only agree to one (docs/adr/0029).
       *
       * A failure is thrown rather than swallowed, because the caller has to say something careful: a
       * request that failed *may* have arrived and been applied, so the customer is sent to their basket
       * rather than told either way.
       *
       * @param {{ proposalId: string, signal?: AbortSignal }} input
       * @returns {Promise<any>}
       */
      async confirm(input) {
        const response = await send("/v1/cart/confirm", {
          body: JSON.stringify({ proposalId: input.proposalId }),
          ...input.signal === void 0 ? {} : { signal: input.signal }
        });
        if (!response.ok) throw await toError(response);
        return response.json();
      },
      /**
       * @param {{ message: string, conversationId?: string, signal?: AbortSignal }} input
       * @returns {AsyncGenerator<{ name: string, data: any }>}
       */
      async *askStreaming(input) {
        const response = await send("/v1/chat/stream", {
          body: toRequestBody(input),
          accept: "text/event-stream",
          ...input.signal === void 0 ? {} : { signal: input.signal }
        });
        if (!response.ok) throw await toError(response);
        if (response.body === null) throw new Error("the stream had no body");
        yield* readSse(response.body);
      }
    };
  }
  function createTokenHolder(options) {
    let pending;
    const mint = async () => {
      const response = await options.fetchImpl(
        /** @type {string} */
        options.url,
        {
          // The host's own session cookie is what authorises this, so credentials must be sent -
          // the one request in the widget that needs them. Every call to ShopSage itself is
          // deliberately cookie-free, which is what keeps the API immune to CSRF.
          credentials: "include",
          headers: { accept: "application/json" }
        }
      );
      if (!response.ok) throw new Error(`session token request failed with ${response.status}`);
      const body = (
        /** @type {{ token?: unknown }} */
        await response.json()
      );
      if (typeof body.token !== "string") throw new Error("session token response had no token");
      return body.token;
    };
    return {
      /**
       * @param {{ force?: boolean }} [refresh]
       * @returns {Promise<string | undefined>}
       */
      current(refresh = {}) {
        if (options.url === void 0) return Promise.resolve(void 0);
        if (refresh.force === true) pending = void 0;
        pending ??= mint().catch((error) => {
          pending = void 0;
          throw error;
        });
        return pending;
      }
    };
  }
  function toRequestBody(input) {
    return {
      message: input.message,
      ...input.conversationId === void 0 ? {} : { conversationId: input.conversationId }
    };
  }
  async function toError(response) {
    let code;
    try {
      code = /** @type {{ error?: { code?: string } }} */
      (await response.json())?.error?.code;
    } catch {
      code = void 0;
    }
    return Object.assign(new Error(`request failed with ${response.status}`), {
      status: response.status,
      ...code === void 0 ? {} : { code }
    });
  }

  // src/session/create-session-store.js
  function createSessionStore(options = {}) {
    const key = options.key ?? "shopsage:conversation";
    const storage = options.storage ?? safeStorage();
    return {
      /** @returns {string | undefined} */
      conversationId() {
        const stored = read(storage, key);
        return stored !== void 0 && /^[A-Za-z0-9_-]{1,64}$/u.test(stored) ? stored : void 0;
      },
      /** @param {string} conversationId */
      remember(conversationId) {
        write(storage, key, conversationId);
      },
      forget() {
        remove(storage, key);
      }
    };
  }
  function safeStorage() {
    try {
      const probe = globalThis.sessionStorage;
      probe.getItem("shopsage:probe");
      return probe;
    } catch {
      return void 0;
    }
  }
  function read(storage, key) {
    try {
      return storage?.getItem(key) ?? void 0;
    } catch {
      return void 0;
    }
  }
  function write(storage, key, value) {
    try {
      storage?.setItem(key, value);
    } catch {
    }
  }
  function remove(storage, key) {
    try {
      storage?.removeItem(key);
    } catch {
    }
  }

  // src/element/composer-styles.js
  var COMPOSER_STYLES = `
.prompts { display: flex; flex-wrap: wrap; gap: 7px; padding: 0 14px 12px; flex: 0 0 auto; }
.prompts[hidden] { display: none; }
.prompts button {
  font-size: 13px;
  line-height: 1.3;
  /* 32px tall at this padding, which is a comfortable tap target while still reading as a chip. */
  padding: 8px 12px;
  border: 1px solid var(--shopsage-border);
  border-radius: 999px;
  color: var(--shopsage-on-surface);
  background: var(--shopsage-surface);
  text-align: left;
  transition: border-color 120ms ease, color 120ms ease, background-color 120ms ease;
}
.prompts button:hover {
  border-color: var(--shopsage-accent);
  color: var(--shopsage-accent);
  background: color-mix(in srgb, var(--shopsage-accent) 6%, var(--shopsage-surface));
}

.composer {
  display: flex;
  align-items: flex-end;
  gap: 8px;
  padding: 12px;
  border-top: 1px solid var(--shopsage-border);
  background: var(--shopsage-surface);
  flex: 0 0 auto;
  /* Clears the home indicator on a notched phone, where the composer sits at the very bottom of
     the viewport and the last 20-odd pixels are not reliably tappable. */
  padding-bottom: max(12px, env(safe-area-inset-bottom));
}
.composer textarea {
  flex: 1;
  resize: none;
  border: 1px solid var(--shopsage-border);
  border-radius: 10px;
  padding: 10px 12px;
  font: inherit;
  /* 16px on iOS, which is the threshold below which Safari zooms the whole page on focus - and a
     zoomed page puts the send button off-screen. Kept at the inherited 15px elsewhere. */
  font-size: 15px;
  color: inherit;
  background: var(--shopsage-surface);
  min-height: 42px;
  max-height: 108px;
  transition: border-color 120ms ease;
}
.composer textarea:focus { border-color: var(--shopsage-accent); }
.composer textarea::placeholder { color: var(--shopsage-muted); }
.composer button[type='submit'] {
  min-height: 42px;
  padding: 0 16px;
  border-radius: 10px;
  background: var(--shopsage-accent);
  color: #fff;
  font-weight: 500;
  transition: filter 120ms ease;
}
.composer button[type='submit']:hover { filter: brightness(1.07); }
.composer button[disabled] { opacity: 0.45; cursor: default; filter: none; }

.counter { font-size: 11px; color: var(--shopsage-muted); padding: 0 12px 8px; text-align: right; }
.counter[hidden] { display: none; }
`;

  // src/element/proposal-styles.js
  var PROPOSAL_STYLES = `
/* Deliberately unlike a message bubble - a border, a surface tint, its own heading - because it is not
 * one. It is a decision, and a customer skimming a conversation must be able to tell at a glance that
 * this block does something rather than says something. */
.proposal {
  align-self: stretch;
  border: 1px solid var(--shopsage-border);
  border-radius: var(--shopsage-radius);
  padding: 12px 14px;
  background: var(--shopsage-code-surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.proposal-heading { margin: 0; font-weight: 600; font-size: 0.9375rem; }
.proposal-summary { margin: 0; white-space: pre-line; font-size: 0.875rem; }
.proposal-lines { margin: 0; padding-left: 18px; font-size: 0.875rem; display: grid; gap: 2px; }
.proposal-price { color: var(--shopsage-muted); }
.proposal-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.proposal-confirm {
  font: inherit;
  font-weight: 600;
  padding: 8px 18px;
  border: 0;
  border-radius: 999px;
  background: var(--shopsage-accent);
  color: #ffffff;
  cursor: pointer;
  /* Comfortably past the 44px minimum on the cross axis once padding is counted. A mis-tap on this
   * particular button costs money. */
  min-height: 40px;
}
.proposal-confirm:disabled { opacity: 0.65; cursor: default; }
/* The focus ring is never removed. This is the last control anybody should have to hunt for with a
 * keyboard. */
.proposal-confirm:focus-visible { outline: 2px solid var(--shopsage-primary); outline-offset: 2px; }
.proposal-expiry { color: var(--shopsage-muted); font-size: 0.75rem; }
.proposal-status { margin: 0; font-size: 0.875rem; font-weight: 500; }
`;

  // src/element/transcript-styles.js
  var TRANSCRIPT_STYLES = `
/* Positioning context for the jump button. The transcript scrolls, so it cannot also be the
   thing the button is positioned against - the button would scroll away with the content. */
.scroller { position: relative; flex: 1 1 auto; min-height: 0; display: flex; }

.transcript {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 16px 14px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  /* Momentum scrolling inside the panel, without the page scrolling behind it. */
  overscroll-behavior: contain;
}

.message { display: flex; flex-direction: column; gap: 7px; }
.message[data-role='user'] { align-self: flex-end; align-items: flex-end; max-width: 85%; }
/* The assistant is given the full width. Its answers are the substantial ones - a nine-item
   service list with a description and a link each - and constraining them to 88% to mirror the
   customer's bubble buys symmetry at the cost of the readability that actually matters. */
.message[data-role='assistant'] { align-self: stretch; }

.bubble { overflow-wrap: anywhere; }

/* No bubble on the assistant's side, which is the single biggest change in how this reads. A
   grey rounded box around a structured answer makes it look like a support-ticket reply; on the
   page surface, with type doing the work, it reads as the site talking. The customer's own
   messages keep a bubble, because that is what makes the two sides tell apart at a glance. */
.message[data-role='assistant'] .bubble {
  padding: 0;
  background: none;
  color: var(--shopsage-on-surface);
}
.message[data-role='user'] .bubble {
  padding: 9px 13px;
  border-radius: 14px 14px 4px 14px;
  background: var(--shopsage-accent);
  color: #fff;
}

.bubble > :first-child { margin-top: 0; }
.bubble > :last-child { margin-bottom: 0; }
.bubble p { margin: 0 0 9px; }
.bubble h1, .bubble h2, .bubble h3 {
  margin: 14px 0 6px;
  font-size: 1em;
  font-weight: 600;
  letter-spacing: -0.01em;
}
.bubble ul, .bubble ol { margin: 0 0 9px; padding-left: 18px; }
/* Breathing room between items, because the assistant's lists are now name + description + link
   rather than single words, and those run together at the old 2px. */
.bubble li { margin: 0 0 7px; padding-left: 2px; }
.bubble li:last-child { margin-bottom: 0; }
.bubble li::marker { color: var(--shopsage-muted); }

/* Links inside an answer are the point of a service or industry list, so they get a real link
   treatment rather than inheriting the body colour: accent, underlined at a readable offset, with
   a thicker underline on hover so the target is obvious before the click. */
.message[data-role='assistant'] .bubble a {
  color: var(--shopsage-accent);
  text-decoration: underline;
  text-decoration-thickness: 1px;
  text-underline-offset: 2px;
  font-weight: 500;
  border-radius: 3px;
}
.message[data-role='assistant'] .bubble a:hover { text-decoration-thickness: 2px; }
/* The customer's own bubble is already the accent colour; an accent link inside it would vanish. */
.message[data-role='user'] .bubble a { color: inherit; text-decoration: underline; }
.bubble code {
  font-family: ui-monospace, 'SF Mono', Menlo, Consolas, monospace;
  font-size: 0.9em;
  background: rgb(0 0 0 / 7%);
  padding: 1px 4px;
  border-radius: 4px;
}
.bubble pre {
  margin: 8px 0;
  padding: 10px;
  border-radius: 8px;
  background: var(--shopsage-primary);
  color: #f9fafb;
  /* Scrolls on its own rather than widening the panel, which is what keeps a long line from
     breaking the layout on a phone. */
  overflow-x: auto;
}
.bubble pre code { background: none; padding: 0; color: inherit; }

/* Citations sit below the answer as quiet chips. Deliberately understated: they are evidence a
   customer may want to check, not part of the answer, and styling them as prominently as the
   in-answer links would compete with the thing the customer is meant to click. */
.sources { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }
.sources a, .sources span {
  font-size: 12px;
  line-height: 1.4;
  padding: 4px 10px;
  border: 1px solid var(--shopsage-border);
  border-radius: 999px;
  color: var(--shopsage-muted);
  text-decoration: none;
  background: var(--shopsage-surface);
  /* A long page title truncates instead of forcing the panel wider. */
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  transition: color 120ms ease, border-color 120ms ease;
}
.sources a:hover { color: var(--shopsage-accent); border-color: var(--shopsage-accent); }

/* Jump to the newest message. Only shown once the customer has scrolled away from the bottom -
   see transcript.js - so it never covers content the customer is already looking at. */
.jump {
  position: absolute;
  right: 14px;
  bottom: 12px;
  width: 32px;
  height: 32px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  background: var(--shopsage-surface);
  color: var(--shopsage-on-surface);
  border: 1px solid var(--shopsage-border);
  box-shadow: 0 3px 10px rgb(0 0 0 / 14%);
}
.jump:hover { color: var(--shopsage-accent); border-color: var(--shopsage-accent); }
.jump[hidden] { display: none; }

/* The pre-answer indicator. A line of three pulsing dots rather than the word "Loading", which
   sits in the conversation looking like something the assistant said. */
.status {
  font-size: 13px;
  color: var(--shopsage-muted);
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 0 14px 6px;
}
.status[hidden] { display: none; }
.dots { display: inline-flex; gap: 3px; }
.dots i {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
  animation: pulse 1.2s infinite;
}
.dots i:nth-child(2) { animation-delay: 0.15s; }
.dots i:nth-child(3) { animation-delay: 0.3s; }

@keyframes pulse { 0%, 60%, 100% { opacity: 0.25; } 30% { opacity: 1; } }

/* A customer who has asked not to see motion gets a static indicator, not a missing one. */
@media (prefers-reduced-motion: reduce) {
  .dots i { animation: none; opacity: 0.6; }
}

${PROPOSAL_STYLES}
`;

  // src/element/styles.js
  var STYLES = `
:host {
  /* Theming surface. A host overrides any of these; nothing else here is reachable. */
  --shopsage-primary: #111827;
  --shopsage-accent: #2563eb;
  --shopsage-surface: #ffffff;
  --shopsage-on-surface: #1f2937;
  --shopsage-muted: #6b7280;
  --shopsage-border: #e5e7eb;
  --shopsage-code-surface: #f3f4f6;
  --shopsage-radius: 12px;
  --shopsage-font: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  --shopsage-panel-width: 380px;
  --shopsage-panel-height: 560px;
  --shopsage-z-index: 2147483000;
  --shopsage-edge-gap: 20px;

  position: fixed;
  bottom: var(--shopsage-edge-gap);
  z-index: var(--shopsage-z-index);
  font-family: var(--shopsage-font);
  font-size: 15px;
  line-height: 1.5;
  color: var(--shopsage-on-surface);
  /* The host page's box-sizing must not reach in, and ours must not leak out. */
  box-sizing: border-box;
}

:host([hidden]) { display: none; }
:host(:not([data-position='bottom-left'])) { right: var(--shopsage-edge-gap); }
:host([data-position='bottom-left']) { left: var(--shopsage-edge-gap); }

*, *::before, *::after { box-sizing: inherit; }

button {
  font: inherit;
  color: inherit;
  cursor: pointer;
  border: 0;
  background: none;
}

/* A visible focus ring on every interactive element, in the accent colour so it survives
   rebranding. Removing outlines is the single most common accessibility regression. */
:where(button, a, textarea, [tabindex]):focus-visible {
  outline: 2px solid var(--shopsage-accent);
  outline-offset: 2px;
  border-radius: 4px;
}

.launcher {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 18px;
  border-radius: 999px;
  background: var(--shopsage-primary);
  color: #fff;
  box-shadow: 0 6px 20px rgb(0 0 0 / 18%);
  transition: transform 120ms ease;
}
.launcher:hover { transform: translateY(-1px); }
.launcher[hidden] { display: none; }

.panel {
  display: flex;
  flex-direction: column;
  width: var(--shopsage-panel-width);
  height: var(--shopsage-panel-height);
  max-height: calc(100vh - (var(--shopsage-edge-gap) * 2));
  background: var(--shopsage-surface);
  border: 1px solid var(--shopsage-border);
  border-radius: var(--shopsage-radius);
  box-shadow: 0 12px 40px rgb(0 0 0 / 18%);
  overflow: hidden;
}
.panel[hidden] { display: none; }

.header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 12px 10px 12px 14px;
  background: var(--shopsage-primary);
  color: #fff;
  flex: 0 0 auto;
}
.header .identity { min-width: 0; }
.header h2 {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  letter-spacing: -0.01em;
  /* A long assistant name truncates rather than pushing the actions off the edge. */
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.header .subtitle {
  margin: 1px 0 0;
  font-size: 11.5px;
  line-height: 1.3;
  /* Legible against the brand colour without being a second heading competing with the name.
     Opacity rather than a fixed grey, so it holds up on any --shopsage-primary. */
  opacity: 0.72;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.header .spacer { flex: 1; }

/* Header actions: 34px box around an 18px glyph. Below ~32px these stop being comfortable to hit
   on a phone, and the header is where a mis-tap closes the conversation. */
.action {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  flex: 0 0 auto;
  color: #fff;
  border-radius: 8px;
  text-decoration: none;
  background: transparent;
  transition: background-color 120ms ease;
}
.action:hover { background: rgb(255 255 255 / 14%); }
.action:active { background: rgb(255 255 255 / 22%); }
.action[hidden] { display: none; }

.avatar {
  width: 30px;
  height: 30px;
  flex: 0 0 auto;
  border-radius: 50%;
  object-fit: cover;
  background: rgb(255 255 255 / 15%);
}

${TRANSCRIPT_STYLES}

/* The typing indicator and the rest of the conversation styling live in transcript-styles.js. */

@media (prefers-reduced-motion: reduce) {
  .launcher { transition: none; }
}

${COMPOSER_STYLES}

/* Announcements for assistive technology, positioned off-screen rather than hidden:
   display:none and visibility:hidden both remove a live region from the accessibility tree,
   which is the classic way to ship one that never announces anything. */
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
  border: 0;
}

/* Full screen below the breakpoint. A 380px panel inside a 375px viewport leaves a customer
   pinching to reach the send button. */
@media (max-width: 480px) {
  :host {
    inset: 0;
    bottom: 0;
  }
  :host(:not([data-position='bottom-left'])),
  :host([data-position='bottom-left']) { right: 0; left: 0; }
  .panel {
    width: 100vw;
    /* dvh, not vh. On mobile Safari and Chrome, vh is the viewport with the keyboard *absent*, so
       a full-height panel keeps its size when the keyboard opens and pushes the composer - the one
       control the customer needs - below the fold. dvh tracks the visible viewport, so the panel
       shrinks and the composer stays on screen. The vh line above is the fallback for anything
       that does not know dvh, where the old behaviour is no worse.
       (No backticks in this file: the whole stylesheet is one template literal.) */
    height: 100vh;
    height: 100dvh;
    max-height: none;
    border: 0;
    border-radius: 0;
  }
  /* Slightly tighter chrome on a phone, where vertical space is the scarce thing. */
  .transcript { padding: 14px 12px; }
  .prompts { padding: 0 12px 10px; }
  .launcher {
    position: fixed;
    bottom: max(var(--shopsage-edge-gap), env(safe-area-inset-bottom));
    right: var(--shopsage-edge-gap);
  }
}

@media (prefers-color-scheme: dark) {
  :host {
    --shopsage-surface: #111827;
    --shopsage-on-surface: #f3f4f6;
    --shopsage-border: #374151;
    --shopsage-code-surface: #1f2937;
    --shopsage-muted: #9ca3af;
  }
}
`;

  // src/element/build-shell.js
  function buildShell(root) {
    const style = document.createElement("style");
    style.textContent = STYLES;
    const theme = document.createElement("style");
    const launcher = element("button", { class: "launcher", type: "button" });
    const launcherText = document.createElement("span");
    launcher.append(icon("chat"), launcherText);
    const panel = element("div", {
      class: "panel",
      role: "dialog",
      "aria-modal": "false",
      tabindex: "-1"
    });
    panel.hidden = true;
    const heading2 = element("h2", { id: "shopsage-title" });
    const avatar = element("img", { class: "avatar", alt: "" });
    avatar.hidden = true;
    const subtitle = element("p", { class: "subtitle" });
    const identity = element("div", { class: "identity" });
    identity.append(heading2, subtitle);
    const contact = element("a", {
      class: "action",
      target: "_blank",
      rel: "noopener noreferrer",
      "aria-label": "Contact us"
    });
    contact.append(icon("phone"));
    contact.hidden = true;
    const close = element("button", { class: "action", type: "button", "aria-label": "Close chat" });
    close.append(icon("close"));
    const header = element("div", { class: "header" });
    header.append(avatar, identity, element("div", { class: "spacer" }), contact, close);
    panel.setAttribute("aria-labelledby", "shopsage-title");
    const body = buildBody();
    const announcer = element("div", { class: "sr-only", role: "status", "aria-live": "polite" });
    panel.append(header, body.scroller, body.status, body.prompts, body.composer, body.counter);
    root.append(style, theme, launcher, panel, announcer);
    return {
      launcher,
      launcherText,
      panel,
      heading: heading2,
      subtitle,
      avatar,
      contact,
      close,
      announcer,
      theme,
      ...body
    };
  }
  function buildBody() {
    const transcript = element("div", {
      class: "transcript",
      role: "log",
      "aria-live": "polite",
      "aria-relevant": "additions text",
      "aria-label": "Conversation",
      tabindex: "0"
    });
    const status = element("div", { class: "status", role: "status", "aria-live": "polite" });
    status.hidden = true;
    const prompts = element("div", { class: "prompts", role: "group", "aria-label": "Suggestions" });
    prompts.hidden = true;
    const input = element("textarea", {
      rows: "1",
      "aria-label": "Type your question",
      autocomplete: "off"
    });
    const send = element("button", { type: "submit" });
    send.textContent = "Send";
    const composer = element("form", { class: "composer" });
    composer.append(input, send);
    const counter = element("div", { class: "counter", "aria-hidden": "true" });
    counter.hidden = true;
    const scroller = element("div", { class: "scroller" });
    const jump = element("button", {
      class: "jump",
      type: "button",
      "aria-label": "Scroll to latest message"
    });
    jump.append(icon("down"));
    jump.hidden = true;
    scroller.append(transcript, jump);
    return { scroller, transcript, jump, status, prompts, composer, input, send, counter };
  }
  function element(tag, attributes = {}) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }
  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", "18");
    svg.setAttribute("height", "18");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", PATHS[name]);
    svg.append(path);
    return svg;
  }
  var PATHS = {
    chat: "M21 12a8 8 0 0 1-8 8H8l-5 3 1.5-5A8 8 0 1 1 21 12z",
    close: "M6 6l12 12M18 6L6 18",
    phone: "M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1.9.4 1.8.7 2.6a2 2 0 0 1-.5 2.1L8.1 9.6a16 16 0 0 0 6 6l1.2-1.2a2 2 0 0 1 2.1-.5c.8.3 1.7.6 2.6.7a2 2 0 0 1 1.7 2z",
    down: "M12 5v14M19 12l-7 7-7-7"
  };

  // src/markdown/render-inline.js
  var PATTERNS = [
    { name: "code", expression: /`([^`\n]+)`/u },
    // The href alternation allows one level of balanced parentheses, because real URLs contain
    // them - `…/wiki/Ruby_(programming_language)` is the canonical case. A plain `[^)]+` stops at
    // the first bracket, which both breaks that link and leaves a stray `)` in the prose.
    { name: "link", expression: /\[([^\]\n]+)\]\(((?:[^()\s]|\([^()\s]*\))+)\)/u },
    { name: "strong", expression: /\*\*([^*\n]+)\*\*/u },
    { name: "emphasis", expression: /(?<!\*)\*([^*\n]+)\*(?!\*)/u }
  ];
  function renderInline(text2) {
    const fragment = document.createDocumentFragment();
    let rest = text2;
    while (rest.length > 0) {
      const match = firstMatch(rest);
      if (match === void 0) {
        fragment.append(document.createTextNode(rest));
        break;
      }
      if (match.index > 0) fragment.append(document.createTextNode(rest.slice(0, match.index)));
      fragment.append(toNode(match));
      rest = rest.slice(match.index + match.length);
    }
    return fragment;
  }
  function firstMatch(text2) {
    let earliest;
    for (const { name, expression } of PATTERNS) {
      const found = expression.exec(text2);
      if (found === null) continue;
      if (earliest !== void 0 && found.index >= earliest.index) continue;
      earliest = { name, index: found.index, length: found[0].length, groups: found.slice(1) };
    }
    return earliest;
  }
  function toNode(match) {
    const [first, second] = match.groups;
    if (match.name === "code") return withText("code", first);
    if (match.name === "strong") return withText("strong", first);
    if (match.name === "emphasis") return withText("em", first);
    return toLink(first, second);
  }
  function withText(tag, text2) {
    const element3 = document.createElement(tag);
    element3.textContent = text2;
    return element3;
  }
  function toLink(label, href) {
    if (!isSafeHref(href)) return document.createTextNode(label);
    const anchor = withText("a", label);
    anchor.setAttribute("href", href);
    anchor.setAttribute("target", "_blank");
    anchor.setAttribute("rel", "noopener noreferrer");
    return anchor;
  }
  function isSafeHref(href) {
    try {
      const { protocol } = new URL(href, window.location.href);
      return protocol === "http:" || protocol === "https:";
    } catch {
      return false;
    }
  }

  // src/markdown/render-markdown.js
  var FENCE = /^ {0,3}```\s*(?<language>[\w+-]*)\s*$/u;
  function renderMarkdown(markdown) {
    const fragment = document.createDocumentFragment();
    for (const block of splitBlocks(markdown)) {
      const node = toBlockNode(block);
      if (node !== void 0) fragment.append(node);
    }
    return fragment;
  }
  function splitBlocks(markdown) {
    const blocks = [];
    let current;
    const flush = () => {
      if (current === void 0) return;
      blocks.push(current);
      current = void 0;
    };
    for (const line of markdown.replaceAll("\r\n", "\n").split("\n")) {
      const fence = FENCE.exec(line);
      if (fence !== null) {
        current = afterFence(current, fence, flush);
        continue;
      }
      if (current?.kind === "code") {
        current.lines.push(line);
        continue;
      }
      if (line.trim().length === 0) {
        flush();
        continue;
      }
      current ??= { kind: "text", lines: [] };
      current.lines.push(line);
    }
    flush();
    return blocks;
  }
  function afterFence(current, fence, flush) {
    const wasCode = current?.kind === "code";
    flush();
    return wasCode ? void 0 : { kind: "code", language: fence.groups?.language ?? "", lines: [] };
  }
  function toBlockNode(block) {
    if (block.kind === "code") return toCodeBlock(block);
    if (isList(block.lines)) return toList(block.lines);
    const heading2 = /^(?<hashes>#{1,3})\s+(?<text>.+)$/u.exec(block.lines[0] ?? "");
    if (heading2 !== null && block.lines.length === 1) {
      const element3 = document.createElement(`h${heading2.groups?.hashes.length ?? 1}`);
      element3.append(renderInline(heading2.groups?.text ?? ""));
      return element3;
    }
    return toParagraph(block.lines);
  }
  function toCodeBlock(block) {
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = block.lines.join("\n");
    if (block.language.length > 0) code.setAttribute("data-language", block.language);
    pre.append(code);
    pre.setAttribute("tabindex", "0");
    pre.setAttribute("role", "group");
    pre.setAttribute(
      "aria-label",
      block.language.length > 0 ? `${block.language} code block` : "code block"
    );
    return pre;
  }
  function isList(lines2) {
    return lines2.every((line) => /^\s*(?:[-*+]|\d+[.)])\s+/u.test(line));
  }
  function toList(lines2) {
    const ordered = /^\s*\d+[.)]\s+/u.test(lines2[0] ?? "");
    const list = document.createElement(ordered ? "ol" : "ul");
    for (const line of lines2) {
      const item = document.createElement("li");
      item.append(renderInline(line.replace(/^\s*(?:[-*+]|\d+[.)])\s+/u, "")));
      list.append(item);
    }
    return list;
  }
  function toParagraph(lines2) {
    const paragraph = document.createElement("p");
    for (const [index, line] of lines2.entries()) {
      if (index > 0) paragraph.append(document.createElement("br"));
      paragraph.append(renderInline(line));
    }
    return paragraph;
  }

  // src/element/confirmation.js
  function createConfirmation(input) {
    const { proposal } = input;
    if (typeof proposal?.id !== "string" || typeof proposal.summary !== "string") return void 0;
    const card = element2("div", "proposal");
    card.setAttribute("role", "group");
    card.setAttribute("aria-label", "Confirm this change to your basket");
    card.append(
      heading(proposal.kind),
      // `textContent`, never markdown. See rule 1 above.
      summary(proposal.summary),
      ...lines(proposal.lines)
    );
    const actions = element2("div", "proposal-actions");
    const confirm = element2("button", "proposal-confirm");
    const status = element2("p", "proposal-status");
    confirm.type = "button";
    confirm.textContent = "Confirm";
    status.hidden = true;
    status.setAttribute("aria-live", "polite");
    const settle = (text2) => {
      confirm.remove();
      status.textContent = text2;
      status.hidden = false;
      input.announce(text2);
    };
    confirm.addEventListener("click", () => {
      if (confirm.disabled) return;
      if (!isLive(proposal.expiresAt)) {
        settle("This expired before it was confirmed. Just ask again.");
        return;
      }
      confirm.disabled = true;
      confirm.textContent = "Confirming\u2026";
      input.onConfirm(proposal.id).then((result) => settle(describe(result))).catch(
        () => (
          // Deliberately non-committal. A failed request may have arrived and been applied, so "it did
          // not work" would be a guess. Sending them to their basket is the only honest instruction.
          settle("We could not tell whether that worked. Please check your basket.")
        )
      );
    });
    actions.append(confirm, expiryNote(proposal.expiresAt));
    card.append(actions, status);
    scheduleExpiry(proposal.expiresAt, () => {
      if (confirm.isConnected) settle("This expired before it was confirmed. Just ask again.");
    });
    return card;
  }
  function describe(result) {
    const total = typeof result.cart?.total === "string" ? ` Basket total: ${result.cart.total}.` : "";
    return result.status === "applied" ? `${result.message}${total}` : result.message;
  }
  function heading(kind) {
    const node = element2("p", "proposal-heading");
    node.textContent = kind === "applyCoupon" ? "Apply this discount code?" : "Add this to your basket?";
    return node;
  }
  function summary(text2) {
    const node = element2("p", "proposal-summary");
    node.textContent = text2;
    return node;
  }
  function lines(value) {
    if (!Array.isArray(value) || value.length === 0) return [];
    const list = element2("ul", "proposal-lines");
    for (const line of value) {
      if (typeof line?.name === "string") list.append(lineItem(line));
    }
    return list.childElementCount === 0 ? [] : [list];
  }
  function lineItem(line) {
    const item = document.createElement("li");
    const label = `${line.quantity ?? 1} \xD7 ${line.name}`;
    item.append(labelNode(label, line.url));
    if (typeof line.price?.formatted === "string") {
      const price = element2("span", "proposal-price");
      price.textContent = ` ${line.price.formatted} each`;
      item.append(price);
    }
    return item;
  }
  function labelNode(label, url) {
    if (typeof url !== "string" || !isSafeHref(url)) return document.createTextNode(label);
    const link = document.createElement("a");
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = label;
    return link;
  }
  function expiryNote(expiresAt) {
    const node = element2("span", "proposal-expiry");
    const at = typeof expiresAt === "string" ? Date.parse(expiresAt) : Number.NaN;
    node.textContent = Number.isNaN(at) ? "Nothing changes until you confirm." : `Nothing changes until you confirm. Expires ${timeOf(at)}.`;
    return node;
  }
  function timeOf(at) {
    return new Date(at).toLocaleTimeString(void 0, { hour: "numeric", minute: "2-digit" });
  }
  function scheduleExpiry(expiresAt, onExpiry) {
    const at = typeof expiresAt === "string" ? Date.parse(expiresAt) : Number.NaN;
    if (Number.isNaN(at)) return;
    const delay = at - Date.now();
    if (delay <= 0) {
      onExpiry();
      return;
    }
    const timer = setTimeout(onExpiry, delay);
    timer?.unref?.();
  }
  function isLive(expiresAt) {
    const at = typeof expiresAt === "string" ? Date.parse(expiresAt) : Number.NaN;
    return Number.isNaN(at) || at > Date.now();
  }
  function element2(tag, className) {
    const node = document.createElement(tag);
    node.className = className;
    return node;
  }

  // src/element/transcript.js
  function createTranscript(parts) {
    const { transcript, jump } = parts;
    let streaming;
    let frame;
    const paint = () => {
      frame = void 0;
      if (streaming === void 0) return;
      streaming.bubble.replaceChildren(renderMarkdown(streaming.text));
      scrollIfAtBottom();
    };
    const scrollIfAtBottom = wireFollowing(transcript, jump);
    return {
      /**
       * @param {'user' | 'assistant'} role
       * @param {string} text
       */
      add(role, text2) {
        const { container, bubble } = message(role);
        bubble.append(renderMarkdown(text2));
        transcript.append(container);
        transcript.scrollTop = transcript.scrollHeight;
      },
      /** Open an empty assistant message for a streamed answer to fill. */
      beginStreaming() {
        const { container, bubble } = message("assistant");
        streaming = { container, bubble, text: "" };
        transcript.append(container);
        transcript.scrollTop = transcript.scrollHeight;
      },
      /** @param {string} delta */
      appendDelta(delta) {
        if (streaming === void 0) return;
        streaming.text += delta;
        frame ??= requestAnimationFrame(paint);
      },
      /**
       * Settle the message on the authoritative answer, then attach citations.
       *
       * `done.answer` wins over the deltas, per the streaming contract: a model that returned no
       * prose sends zero deltas and the store's no-answer copy arrives only here. A renderer
       * trusting deltas alone shows an empty bubble in exactly the case where saying something
       * matters most.
       *
       * @param {{ answer?: string, sources?: { title: string, url?: string }[] }} reply
       */
      completeStreaming(reply) {
        if (streaming === void 0) return;
        if (frame !== void 0) cancelAnimationFrame(frame);
        frame = void 0;
        const authoritative = typeof reply.answer === "string" ? reply.answer : streaming.text;
        streaming.bubble.replaceChildren(renderMarkdown(authoritative));
        appendSources(streaming.container, reply.sources);
        streaming = void 0;
        scrollIfAtBottom();
      },
      /** Abandon a partially streamed message, leaving whatever arrived. */
      abandonStreaming() {
        if (frame !== void 0) cancelAnimationFrame(frame);
        frame = void 0;
        streaming = void 0;
      },
      /**
       * @param {string} answer
       * @param {{ title: string, url?: string }[]} [sources]
       */
      addAnswer(answer, sources) {
        const { container, bubble } = message("assistant");
        bubble.append(renderMarkdown(answer));
        appendSources(container, sources);
        transcript.append(container);
        scrollIfAtBottom();
      },
      addProposal: (input) => appendProposal(transcript, input),
      clear() {
        transcript.replaceChildren();
        streaming = void 0;
      }
    };
  }
  function wireFollowing(transcript, jump) {
    const sync = () => {
      if (jump !== void 0) jump.hidden = distanceFromBottom(transcript) < FOLLOW_THRESHOLD_PX;
    };
    if (jump !== void 0) {
      transcript.addEventListener("scroll", sync, { passive: true });
      jump.addEventListener("click", () => {
        transcript.scrollTop = transcript.scrollHeight;
        sync();
        transcript.focus();
      });
    }
    return () => {
      followIfAtBottom(transcript);
      sync();
    };
  }
  var FOLLOW_THRESHOLD_PX = 80;
  function distanceFromBottom(transcript) {
    return transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
  }
  function followIfAtBottom(transcript) {
    if (distanceFromBottom(transcript) < FOLLOW_THRESHOLD_PX) {
      transcript.scrollTop = transcript.scrollHeight;
    }
  }
  function appendProposal(transcript, input) {
    const card = createConfirmation(input);
    if (card === void 0) return;
    transcript.append(card);
    transcript.scrollTop = transcript.scrollHeight;
  }
  function message(role) {
    const container = document.createElement("div");
    const bubble = document.createElement("div");
    container.className = "message";
    container.setAttribute("data-role", role);
    bubble.className = "bubble";
    container.append(bubble);
    return { container, bubble };
  }
  function appendSources(container, sources) {
    const usable = (sources ?? []).filter((source) => typeof source?.title === "string");
    if (usable.length === 0) return;
    const list = document.createElement("div");
    list.className = "sources";
    list.setAttribute("aria-label", "Sources");
    for (const source of usable) {
      const linkable = typeof source.url === "string" && isSafeHref(source.url);
      const node = document.createElement(linkable ? "a" : "span");
      node.textContent = source.title;
      if (linkable) {
        node.setAttribute(
          "href",
          /** @type {string} */
          source.url
        );
        node.setAttribute("target", "_blank");
        node.setAttribute("rel", "noopener noreferrer");
      }
      list.append(node);
    }
    container.append(list);
  }

  // src/element/apply-config.js
  function applyConfig(host, parts, config) {
    const assistantName2 = text(config?.assistantName) ?? "Assistant";
    parts.heading.textContent = assistantName2;
    parts.launcherText.textContent = text(config?.branding?.launcherLabel) ?? "Ask us";
    parts.launcher.setAttribute("aria-label", `Open chat with ${assistantName2}`);
    parts.close.setAttribute("aria-label", `Close chat with ${assistantName2}`);
    parts.input.setAttribute("aria-label", `Ask ${assistantName2} a question`);
    applyLocale(host, parts, config);
    applyBranding(host, parts, config?.branding);
    applyContact(parts, config);
    applyWelcome(parts, config);
    applyQuickReplies(parts, config?.quickReplies);
  }
  function applyContact(parts, config) {
    const company = text(config?.companyName);
    parts.subtitle.textContent = company === void 0 ? "AI assistant" : `${company} AI assistant`;
    const url = text(config?.supportUrl);
    if (url === void 0 || !/^https?:\/\//iu.test(url)) return;
    const label = company === void 0 ? "Contact us" : `Contact ${company}`;
    parts.contact.setAttribute("href", url);
    parts.contact.setAttribute("aria-label", label);
    parts.contact.setAttribute("title", label);
    parts.contact.hidden = false;
  }
  function applyLocale(host, parts, config) {
    const locale = text(config?.locale);
    if (locale !== void 0) {
      host.setAttribute("lang", locale);
      parts.panel.setAttribute("lang", locale);
    }
  }
  function applyBranding(host, parts, branding) {
    applyColors(parts, branding);
    if (branding?.position === "bottom-left") host.setAttribute("data-position", "bottom-left");
    const avatarUrl = text(branding?.avatarUrl);
    if (avatarUrl !== void 0 && /^https?:\/\//iu.test(avatarUrl)) {
      parts.avatar.setAttribute("src", avatarUrl);
      parts.avatar.hidden = false;
    }
  }
  function applyWelcome(parts, config) {
    const welcome = text(config?.welcomeMessage);
    if (welcome === void 0 || parts.transcript.childElementCount > 0) return;
    const container = document.createElement("div");
    const bubble = document.createElement("div");
    container.className = "message";
    container.setAttribute("data-role", "assistant");
    bubble.className = "bubble";
    bubble.textContent = welcome;
    container.append(bubble);
    parts.transcript.append(container);
  }
  function applyColors(parts, branding) {
    const colors = {
      "--shopsage-primary": text(branding?.primaryColor),
      "--shopsage-accent": text(branding?.accentColor),
      "--shopsage-surface": text(branding?.surfaceColor)
    };
    const declarations = Object.entries(colors).filter(([, value]) => value !== void 0 && /^#[0-9a-f]{3,8}$/iu.test(value)).map(([property, value]) => `  ${property}: ${value};`);
    if (declarations.length === 0) return;
    parts.theme.textContent = `:host {
${declarations.join("\n")}
}`;
  }
  function applyQuickReplies(parts, quickReplies) {
    const usable = Array.isArray(quickReplies) ? quickReplies.filter((entry) => typeof entry === "string" && entry.trim().length > 0) : [];
    if (usable.length === 0) return;
    for (const reply of usable.slice(0, 8)) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = reply;
      parts.prompts.append(button);
    }
    parts.prompts.hidden = false;
  }
  function text(value) {
    return typeof value === "string" && value.trim().length > 0 ? value : void 0;
  }

  // src/element/run-turn.js
  async function runTurn(input) {
    const { message: message2, transcript, parts, session, signal } = input;
    transcript.add("user", message2);
    showStatus(parts, `${assistantName(input.config)} is thinking`);
    try {
      if (input.config?.features?.streaming === false) await runBuffered(input);
      else await runStreaming(input);
    } catch (error) {
      if (signal.aborted) transcript.abandonStreaming();
      else handleFailure(input, error);
    } finally {
      hideStatus(parts);
    }
    parts.announcer.textContent = "Answer complete";
    void session;
  }
  async function runStreaming(input) {
    const state = { started: false, proposalShown: false };
    for await (const event of input.api.askStreaming({
      message: input.message,
      conversationId: input.session.conversationId(),
      signal: input.signal
    })) {
      if (handleEvent(input, state, event) === "finished") return;
    }
    if (state.started) input.transcript.abandonStreaming();
  }
  var HANDLERS = Object.freeze({
    // Remembered immediately, before a single token. If the connection dies now, the next
    // question still continues this conversation rather than starting a new one.
    start: (input, _state, event) => {
      if (typeof event.data?.conversationId === "string") {
        input.session.remember(event.data.conversationId);
      }
      return void 0;
    },
    // The gap before the first token is a whole retrieval round - several seconds. This is what
    // fills it, and it is why the backend emits these at all.
    tool: (input, _state, event) => {
      if (event.data?.phase === "started") showStatus(input.parts, "Searching the help centre");
      return void 0;
    },
    delta: (input, state, event) => {
      openMessage(input, state);
      if (typeof event.data?.text === "string") input.transcript.appendDelta(event.data.text);
      return void 0;
    },
    // A prepared cart change. Rendered as it arrives rather than waiting for `done`, which is why the
    // backend emits it separately - the confirmation appears while the model is still writing the
    // sentence that explains it.
    //
    // The streamed answer is left open around it: the card is appended to the transcript, not to the
    // bubble, so the deltas still land where they were going.
    proposal: (input, _state, event) => {
      showProposal(input, event.data);
      return void 0;
    },
    // A model that returned no prose sends zero deltas, so the message may not exist yet - and
    // `done.answer` then carries the store's no-answer copy. Opening it here is what stops an
    // empty bubble in exactly the case where saying something matters most.
    done: (input, state, event) => {
      openMessage(input, state);
      input.transcript.completeStreaming(event.data ?? {});
      if (!state.proposalShown) showProposal(input, event.data?.proposal);
      return "finished";
    },
    // `error` arrives inside a 200 because the stream's status line was sent long before the
    // failure. Whatever text already arrived stands; it was really said.
    error: (input) => {
      input.transcript.abandonStreaming();
      showFallback(input);
      return "finished";
    }
  });
  function handleEvent(input, state, event) {
    const outcome = HANDLERS[event.name]?.(input, state, event);
    if (event.name === "proposal") state.proposalShown = true;
    return outcome;
  }
  function showProposal(input, proposal) {
    if (proposal === void 0 || proposal === null) return;
    input.transcript.addProposal({
      proposal,
      onConfirm: (proposalId) => input.api.confirm({ proposalId }),
      announce: (text2) => {
        input.parts.announcer.textContent = text2;
      }
    });
  }
  function openMessage(input, state) {
    if (state.started) return;
    state.started = true;
    hideStatus(input.parts);
    input.transcript.beginStreaming();
  }
  async function runBuffered(input) {
    const reply = await input.api.ask({
      message: input.message,
      conversationId: input.session.conversationId(),
      signal: input.signal
    });
    if (typeof reply?.conversationId === "string") input.session.remember(reply.conversationId);
    input.transcript.addAnswer(reply?.answer ?? "", reply?.sources);
    showProposal(input, reply?.proposal);
  }
  function handleFailure(input, error) {
    input.transcript.abandonStreaming();
    if (error?.status === 404 || error?.code === "NOT_FOUND") input.session.forget();
    showFallback(input);
  }
  function showFallback(input) {
    const fallback = typeof input.config?.fallbackMessage === "string" ? input.config.fallbackMessage : "Something went wrong. Please try again.";
    input.transcript.add("assistant", fallback);
    input.parts.announcer.textContent = fallback;
  }
  function showStatus(parts, label) {
    parts.status.replaceChildren(document.createTextNode(`${label}`), dots());
    parts.status.hidden = false;
  }
  function hideStatus(parts) {
    parts.status.hidden = true;
    parts.status.replaceChildren();
  }
  function dots() {
    const wrapper = document.createElement("span");
    wrapper.className = "dots";
    wrapper.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 3; i += 1) wrapper.append(document.createElement("i"));
    return wrapper;
  }
  function assistantName(config) {
    return typeof config?.assistantName === "string" ? config.assistantName : "The assistant";
  }

  // src/element/shopsage-widget.js
  var ShopsageWidget = class extends HTMLElement {
    /** @type {any} */
    #parts;
    /** @type {ReturnType<typeof createTranscript> | undefined} */
    #transcript;
    /** @type {ReturnType<typeof createApiClient> | undefined} */
    #api;
    #session = createSessionStore();
    /** @type {any} */
    #config;
    /** @type {AbortController | undefined} */
    #inFlight;
    /** @type {Element | null} */
    #returnFocusTo = null;
    #busy = false;
    connectedCallback() {
      if (this.#parts !== void 0) return;
      const backendUrl = this.getAttribute("backend-url");
      if (backendUrl === null) {
        console.error("<shopsage-widget> needs a backend-url attribute");
        return;
      }
      const tokenUrl = this.getAttribute("token-url");
      this.#api = createApiClient({
        backendUrl,
        ...tokenUrl === null ? {} : { tokenUrl }
      });
      this.#parts = buildShell(this.attachShadow({ mode: "open" }));
      this.#transcript = createTranscript(this.#parts);
      this.#wire();
      void this.#loadConfig();
    }
    disconnectedCallback() {
      this.#inFlight?.abort();
    }
    /** Open the panel. Idempotent. */
    open() {
      if (!this.#parts.panel.hidden) return;
      this.#returnFocusTo = document.activeElement;
      this.#parts.panel.hidden = false;
      this.#parts.launcher.hidden = true;
      this.#parts.input.focus();
    }
    /** Close the panel, returning focus where it came from. */
    close() {
      if (this.#parts.panel.hidden) return;
      this.#parts.panel.hidden = true;
      this.#parts.launcher.hidden = false;
      const target = (
        /** @type {HTMLElement | null} */
        this.#returnFocusTo
      );
      const usable = target !== null && target !== document.body && target !== document.documentElement && typeof target.focus === "function" && target.isConnected;
      if (usable) target.focus();
      else this.#parts.launcher.focus();
    }
    #wire() {
      const { launcher, close, composer, input, panel, prompts } = this.#parts;
      launcher.addEventListener("click", () => this.open());
      close.addEventListener("click", () => this.close());
      composer.addEventListener("submit", (event) => {
        event.preventDefault();
        void this.#send(input.value);
      });
      input.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" || event.shiftKey) return;
        event.preventDefault();
        void this.#send(input.value);
      });
      input.addEventListener("input", () => this.#onInput());
      panel.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
          event.stopPropagation();
          this.close();
        }
      });
      prompts.addEventListener("click", (event) => {
        const button = (
          /** @type {HTMLElement} */
          event.target.closest("button")
        );
        if (button !== null) void this.#send(button.textContent ?? "");
      });
      if (this.hasAttribute("open")) this.open();
    }
    #onInput() {
      const { input, counter, send } = this.#parts;
      const limit = this.#config?.limits?.maxUserMessageLength;
      input.style.height = "auto";
      input.style.height = `${Math.min(input.scrollHeight, 96)}px`;
      if (typeof limit !== "number") return;
      const remaining = limit - input.value.length;
      counter.hidden = remaining > 200;
      counter.textContent = `${remaining} characters left`;
      send.disabled = this.#busy || remaining < 0;
    }
    async #loadConfig() {
      try {
        this.#config = await this.#api?.config();
        applyConfig(this, this.#parts, this.#config);
      } catch {
        applyConfig(this, this.#parts, void 0);
      }
    }
    /** @param {string} raw */
    async #send(raw) {
      const message2 = raw.trim();
      const limit = this.#config?.limits?.maxUserMessageLength;
      if (message2.length === 0 || this.#busy) return;
      if (typeof limit === "number" && message2.length > limit) return;
      this.#setBusy(true);
      this.#parts.input.value = "";
      this.#onInput();
      this.#parts.prompts.hidden = true;
      this.#inFlight = new AbortController();
      await runTurn({
        message: message2,
        api: (
          /** @type {any} */
          this.#api
        ),
        transcript: (
          /** @type {any} */
          this.#transcript
        ),
        parts: this.#parts,
        session: this.#session,
        config: this.#config,
        signal: this.#inFlight.signal
      });
      this.#setBusy(false);
      this.#parts.input.focus();
    }
    /** @param {boolean} busy */
    #setBusy(busy) {
      this.#busy = busy;
      this.#parts.send.disabled = busy;
      this.#parts.transcript.setAttribute("aria-busy", String(busy));
    }
  };

  // src/index.js
  var TAG = "shopsage-widget";
  if (globalThis.customElements !== void 0 && customElements.get(TAG) === void 0) {
    customElements.define(TAG, ShopsageWidget);
  }
  autoMount();
  function autoMount() {
    const script = document.currentScript;
    if (!(script instanceof HTMLScriptElement)) return;
    const backendUrl = script.dataset.backendUrl;
    if (backendUrl === void 0) return;
    if (document.querySelector(TAG) !== null) return;
    const element3 = document.createElement(TAG);
    element3.setAttribute("backend-url", backendUrl);
    if (script.dataset.tokenUrl !== void 0) {
      element3.setAttribute("token-url", script.dataset.tokenUrl);
    }
    if (script.dataset.open !== void 0) element3.setAttribute("open", "");
    const mount = () => document.body.append(element3);
    if (document.body === null) document.addEventListener("DOMContentLoaded", mount, { once: true });
    else mount();
  }
})();
