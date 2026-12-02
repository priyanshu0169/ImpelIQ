import { ApiError, createApiClient } from './api.js';
import { emptyConversation, isOpen, reduce } from './conversation.js';
import { describeFailure } from './failures.js';
import { icon } from './icons.js';
import { parseMarkdown, plainText } from './markdown.js';
import { copyText, renderMessage } from './message-view.js';
import { createSession } from './session.js';
import { discoveryFor, followUpsFor } from './suggestions.js';
import { themeFor } from './theme.js';
import { WELCOME_TEXT, buildShell, disclaimerFor, el } from './view.js';

const NARROW = '(max-width: 520px)';
const FOLLOW_THRESHOLD_PX = 96;
const ANNOUNCE_CHARACTERS = 600;

/**
 * <impelsys-assistant backend-url="https://assistant.example.com">
 *
 * Attributes:
 *   backend-url        where the ShopSage API lives (default: the origin this script was served from)
 *   open               start with the panel open
 *   response-timeout   ms to wait for a response to begin (default 30000)
 *   idle-timeout       ms of silence tolerated inside a stream (default 45000)
 *
 * Everything else - names, colours, welcome copy, the contact link, the message limit, streaming on or
 * off - comes from the backend's existing `GET /v1/config`.
 */
export class ImpelsysAssistant extends HTMLElement {
  /** @type {any} */ #ui;
  /** @type {ReturnType<typeof createApiClient> | undefined} */ #api;
  #session = createSession();
  /** @type {any} */ #config = {};
  #state = emptyConversation();
  /** @type {string | undefined} */ #conversationId;
  /** @type {AbortController | undefined} */ #inFlight;
  #stopRequested = false;
  /** @type {Map<string, { rev: number, node: HTMLElement }>} */ #rendered = new Map();
  /** @type {number | undefined} */ #frame;
  #sequence = 0;
  /** @type {string | undefined} */ #announcedPhaseFor;
  #renderedKey = '';

  static defaultBackend = '';

  connectedCallback() {
    if (this.#ui !== undefined) return;

    const backendUrl = this.getAttribute('backend-url') ?? ImpelsysAssistant.defaultBackend;

    this.#api = createApiClient({
      backendUrl,
      timeouts: {
        ...positive('responseMs', this.getAttribute('response-timeout')),
        ...positive('idleMs', this.getAttribute('idle-timeout')),
      },
    });
    this.#ui = buildShell(this.attachShadow({ mode: 'open' }));

    const saved = this.#session.load();

    this.#conversationId = saved.conversationId;
    this.#state = { messages: saved.messages };
    this.#applyConfig();
    this.#wire();
    this.#render();
    void this.#loadConfig();

    if (this.hasAttribute('open')) this.open();
  }

  disconnectedCallback() {
    this.#inFlight?.abort();
  }

  /** Open the panel. */
  open() {
    const ui = this.#ui;

    if (ui === undefined || !ui.panel.hidden) return;
    ui.panel.hidden = false;
    ui.launcher.hidden = true;
    ui.launcher.setAttribute('aria-expanded', 'true');
    this.setAttribute('data-open', '');
    this.#fitViewport();
    // The welcome screen opens at its heading; a conversation opens at its latest message.
    if (this.#state.messages.length > 0) this.#scrollToEnd();
    else ui.body.scrollTop = 0;
    // On a phone, focusing the composer would open the keyboard over the welcome screen before the
    // visitor has chosen anything; the dialog's title is focused instead.
    if (matchMedia(NARROW).matches) ui.title.focus();
    else ui.input.focus();
  }

  /** Close the panel. The conversation is kept; focus returns to the launcher. */
  close() {
    const ui = this.#ui;

    if (ui === undefined || ui.panel.hidden) return;
    this.#cancelConfirm();
    ui.panel.hidden = true;
    ui.launcher.hidden = false;
    ui.launcher.setAttribute('aria-expanded', 'false');
    this.removeAttribute('data-open');
    ui.launcher.focus();
  }

  /**
   * Ask a question, exactly as if the visitor had typed it.
   *
   * @param {string} text
   */
  ask(text) {
    void this.#ask(text, 'composer');
  }

  // --- Wiring --------------------------------------------------------------------------------------

  #wire() {
    const ui = this.#ui;

    ui.launcher.addEventListener('click', () => this.open());
    ui.close.addEventListener('click', () => this.close());
    ui.panel.addEventListener('keydown', (/** @type {KeyboardEvent} */ event) => {
      if (event.key !== 'Escape') return;
      event.stopPropagation();
      if (!ui.confirm.hidden) this.#cancelConfirm();
      else this.close();
    });

    ui.newConversation.addEventListener('click', () => this.#requestNewConversation());
    ui.confirmCancel.addEventListener('click', () => this.#cancelConfirm());
    ui.confirmAccept.addEventListener('click', () => this.#newConversation());

    for (const button of ui.discoveryButtons) {
      button.addEventListener('click', () => void this.#ask(button.dataset.question ?? '', 'suggestion'));
    }
    ui.followupsList.addEventListener('click', (/** @type {MouseEvent} */ event) => {
      const button = /** @type {HTMLElement} */ (event.target).closest('button');

      if (button !== null) void this.#ask(button.dataset.question ?? '', 'suggestion');
    });

    ui.composer.addEventListener('submit', (/** @type {SubmitEvent} */ event) => {
      event.preventDefault();
      if (this.#busy) this.#stop();
      else void this.#ask(ui.input.value, 'composer');
    });
    ui.input.addEventListener('keydown', (/** @type {KeyboardEvent} */ event) => {
      if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
      event.preventDefault();
      // While an answer is being written, Enter does nothing: the draft stays in the composer.
      if (!this.#busy) void this.#ask(ui.input.value, 'composer');
    });
    ui.input.addEventListener('input', () => this.#syncComposer());

    ui.noticeClose.addEventListener('click', () => this.#hideNotice(true));

    ui.body.addEventListener('scroll', () => this.#syncJump(), { passive: true });
    ui.jump.addEventListener('click', () => {
      this.#scrollToEnd();
      ui.input.focus();
    });

    globalThis.visualViewport?.addEventListener('resize', () => this.#fitViewport());
  }

  // --- Config ----------------------------------------------------------------------------------------

  async #loadConfig() {
    try {
      this.#config = (await this.#api?.config()) ?? {};
    } catch {
      // Defaults stay. The assistant still works; questions will fail honestly if the API is down.
      this.#config = {};
    }
    this.#applyConfig();
    this.#render();
  }

  #applyConfig() {
    const ui = this.#ui;
    const config = this.#config;
    const name = this.#assistantName;
    const company = text(config.companyName);

    ui.title.textContent = name;
    ui.subtitle.textContent = company === undefined ? 'AI assistant' : `${company} AI assistant`;
    ui.mark.textContent = this.#initial;
    ui.launcherText.textContent = text(config.branding?.launcherLabel) ?? 'Ask us';
    ui.launcher.setAttribute('aria-label', `Open ${name}${company ? `, the ${company} assistant` : ''}`);
    ui.input.placeholder = `Ask ${name} a question…`;
    // Copy that names the site comes from the config only: the welcome message as written, and the
    // company name in the discovery actions and the disclaimer. Nothing here names one company.
    ui.welcomeText.textContent = text(config.welcomeMessage) ?? WELCOME_TEXT;
    ui.disclaimer.textContent = disclaimerFor(company);
    discoveryFor(company).forEach((action, index) => {
      const button = ui.discoveryButtons[index];

      if (button === undefined) return;
      button.dataset.question = action.question;
      button.querySelector('.discovery-title').textContent = action.title;
      button.querySelector('.discovery-text').textContent = action.description;
    });

    const locale = text(config.locale);

    if (locale !== undefined) ui.panel.setAttribute('lang', locale);
    if (config.branding?.position === 'bottom-left') this.setAttribute('data-position', 'bottom-left');

    const declarations = themeFor(config.branding);

    ui.theme.textContent = declarations.length === 0 ? '' : `:host {\n${declarations.map(([property, value]) => `  ${property}: ${value};`).join('\n')}\n}`;

    const support = text(config.supportUrl);
    const contactUrl = support !== undefined && /^https:\/\//iu.test(support) ? support : undefined;
    const contactLabel = `Contact ${company ?? 'us'} (opens in a new tab)`;

    for (const link of [ui.contact, ui.welcomeContact]) {
      if (contactUrl === undefined) link.removeAttribute('href');
      else link.setAttribute('href', contactUrl);
    }
    ui.contact.hidden = contactUrl === undefined;
    ui.contact.setAttribute('aria-label', contactLabel);
    ui.contact.setAttribute('title', `Contact ${company ?? 'us'}`);
    ui.welcomeContact.setAttribute('aria-label', contactLabel);
    ui.welcomeContactLine.hidden = contactUrl === undefined;

    this.#syncComposer();
  }

  get #assistantName() {
    return text(this.#config.assistantName) ?? 'Assistant';
  }

  get #company() {
    return text(this.#config.companyName);
  }

  get #initial() {
    return Array.from(this.#assistantName.trim())[0]?.toUpperCase() ?? 'A';
  }

  get #busy() {
    return this.#state.messages.some(isOpen);
  }

  // --- Asking ----------------------------------------------------------------------------------------

  /**
   * @param {string} raw
   * @param {'composer' | 'suggestion'} origin
   */
  async #ask(raw, origin) {
    const question = raw.trim();
    const limit = this.#limit;

    if (question.length === 0 || this.#busy) return;
    if (limit !== undefined && question.length > limit) return;

    this.#hideNotice(false);
    if (origin === 'composer') {
      this.#ui.input.value = '';
      this.#syncComposer();
    }

    this.#sequence += 1;
    const id = `a${Date.now().toString(36)}${this.#sequence}`;

    this.#dispatch({ type: 'ask', id, question, at: new Date().toISOString() });
    this.#scrollToEnd();
    // A discovery card or suggestion that started this turn has just been removed from the screen.
    this.#recoverFocus();
    await this.#run(id, question);
  }

  /** @param {string} id */
  async #retry(id) {
    const answer = this.#state.messages.find((message) => message.id === id);

    if (answer === undefined || this.#busy) return;
    this.#dispatch({ type: 'retry', id, at: new Date().toISOString() });
    await this.#run(id, answer.question);
  }

  /**
   * One turn against the existing API. Every event updates the conversation through `reduce`, so the
   * rules about authoritative answers, partial text and retries live in one tested place.
   *
   * @param {string} id
   * @param {string} question
   */
  async #run(id, question) {
    const controller = new AbortController();
    let accepted = false;

    this.#inFlight = controller;
    this.#stopRequested = false;
    this.#announcedPhaseFor = undefined;
    this.#syncComposer();

    try {
      for await (const event of /** @type {any} */ (this.#api).turn({
        message: question,
        conversationId: this.#conversationId,
        signal: controller.signal,
        streaming: this.#config.features?.streaming !== false,
      })) {
        if (event.type === 'start') {
          accepted = true;
          this.#remember(event.conversationId);
          // Accepted - not yet searching: a small-talk reply never searches at all.
          this.#dispatch({ type: 'phase', id, phase: 'received' });
        } else if (event.type === 'tool') {
          this.#dispatch({ type: 'phase', id, phase: event.phase === 'finished' ? 'preparing' : 'searching' });
        } else if (event.type === 'delta') {
          this.#dispatch({ type: 'delta', id, text: event.text }, true);
        } else if (event.type === 'done') {
          this.#remember(event.reply?.conversationId);
          this.#dispatch({ type: 'done', id, reply: event.reply, at: new Date().toISOString() });
          this.#announceAnswer(id);
        }
      }
    } catch (error) {
      this.#fail(id, question, error, accepted);
    } finally {
      if (this.#inFlight === controller) this.#inFlight = undefined;
      this.#save();
      this.#syncComposer();
      this.#recoverFocus();
    }
  }

  /**
   * @param {string} id
   * @param {string} question
   * @param {unknown} error
   * @param {boolean} accepted
   */
  #fail(id, question, error, accepted) {
    if (error instanceof ApiError && error.kind === 'aborted') {
      if (!this.#stopRequested) return; // the element was removed or the conversation reset
      this.#dispatch({
        type: 'stopped',
        id,
        failure: { kind: 'stopped', title: 'Stopped', message: 'You stopped this answer before it started.', retry: true, restoreDraft: false },
      });
      this.#announce('Answer stopped.');
      return;
    }

    const failure = describeFailure(error, { accepted, fallbackMessage: this.#config.fallbackMessage });

    if (!accepted && failure.restoreDraft) {
      // The question never reached the assistant: take it back out of the conversation and give it
      // back to the visitor, unchanged, unless they have already started typing something else.
      this.#dispatch({ type: 'withdraw', id });
      if (this.#ui.input.value.trim().length === 0) {
        this.#ui.input.value = question;
        this.#syncComposer();
      }
      this.#showNotice(failure.message);
      return;
    }

    this.#dispatch({ type: 'failed', id, failure });
    this.#announce(`${failure.title}. ${failure.message}`);
  }

  /**
   * When the focused control disappears (a discovery card, a suggestion, a "Try again" button), focus
   * goes somewhere sensible instead of to the page body: the composer on a desktop, the conversation
   * on a phone - where focusing the composer would raise the keyboard over the answer.
   */
  #recoverFocus() {
    const ui = this.#ui;

    if (ui.panel.hidden || !ui.confirm.hidden) return;
    if (this.shadowRoot?.activeElement !== null && this.shadowRoot?.activeElement?.isConnected) return;
    if (matchMedia(NARROW).matches) ui.transcript.focus({ preventScroll: true });
    else ui.input.focus({ preventScroll: true });
  }

  #stop() {
    if (this.#inFlight === undefined) return;
    this.#stopRequested = true;
    this.#inFlight.abort();
  }

  /** @param {unknown} conversationId */
  #remember(conversationId) {
    if (typeof conversationId === 'string' && /^[A-Za-z0-9_-]{1,64}$/u.test(conversationId)) this.#conversationId = conversationId;
  }

  #save() {
    this.#session.save({ conversationId: this.#conversationId, messages: this.#state.messages });
  }

  get #limit() {
    const limit = this.#config.limits?.maxUserMessageLength;

    return typeof limit === 'number' && limit > 0 ? limit : undefined;
  }

  // --- New conversation ----------------------------------------------------------------------------

  #requestNewConversation() {
    if (this.#state.messages.length === 0) {
      this.#newConversation();
      return;
    }
    this.#ui.confirm.hidden = false;
    this.#ui.confirmCancel.focus();
  }

  #cancelConfirm() {
    if (this.#ui.confirm.hidden) return;
    this.#ui.confirm.hidden = true;
    this.#ui.newConversation.focus();
  }

  /**
   * A fresh conversation: the in-flight answer (if any) is cancelled, the screen and this tab's saved
   * copy are cleared, and the next question is sent without a conversation id - which is how the
   * existing API starts a new conversation. Nothing is deleted on the server, and nothing here says
   * it is.
   */
  #newConversation() {
    this.#stopRequested = false;
    this.#inFlight?.abort();
    this.#inFlight = undefined;
    this.#conversationId = undefined;
    this.#session.clear();
    this.#dispatch({ type: 'reset' });
    this.#ui.confirm.hidden = true;
    this.#hideNotice(false);
    this.#syncComposer();
    this.#announce('Started a new conversation.');
    this.#ui.input.focus();
  }

  // --- Rendering -----------------------------------------------------------------------------------

  /**
   * @param {any} action
   * @param {boolean} [deferred] coalesce into the next animation frame (streamed text)
   */
  #dispatch(action, deferred = false) {
    const before = this.#state;

    this.#state = reduce(this.#state, action);
    if (before === this.#state) return;

    if (action.type === 'phase') this.#announcePhase(action.id, action.phase);

    if (deferred) {
      this.#frame ??= requestAnimationFrame(() => {
        this.#frame = undefined;
        this.#render();
      });
      return;
    }

    if (this.#frame !== undefined) cancelAnimationFrame(this.#frame);
    this.#frame = undefined;
    this.#render();
  }

  #render() {
    const ui = this.#ui;
    const { messages } = this.#state;
    const following = distanceFromEnd(ui.body) < FOLLOW_THRESHOLD_PX;
    const context = {
      assistantName: this.#assistantName,
      company: this.#company,
      initial: this.#initial,
      locale: text(this.#config.locale),
      base: text(this.#config.supportUrl),
      onRetry: (/** @type {string} */ id) => void this.#retry(id),
      onCopy: (/** @type {any} */ message, /** @type {HTMLButtonElement} */ button) => void this.#copy(message, button),
    };
    const renderKey = `${context.assistantName}|${context.company}|${context.locale}|${context.base}`;
    const nameChanged = this.#renderedKey !== renderKey;

    ui.welcome.hidden = messages.length > 0;
    ui.transcript.hidden = messages.length === 0;

    const live = new Set(messages.map((message) => message.id));

    for (const [id, entry] of this.#rendered) {
      if (!live.has(id)) {
        entry.node.remove();
        this.#rendered.delete(id);
      }
    }

    let previous = null;

    for (const message of messages) {
      const entry = this.#rendered.get(message.id);
      let node = entry?.node;

      if (entry === undefined || entry.rev !== message.rev || nameChanged) {
        const fresh = renderMessage(message, context);
        const focused = node !== undefined && this.shadowRoot?.activeElement !== null && node.contains(this.shadowRoot?.activeElement ?? null);

        if (node === undefined) ui.transcript.append(fresh);
        else node.replaceWith(fresh);
        node = fresh;
        this.#rendered.set(message.id, { rev: message.rev ?? 0, node });
        // A re-render must not drop keyboard focus on the floor (the "Try again" button is replaced
        // by the retried answer, for instance).
        if (focused) this.#recoverFocus();
      }

      if (node.previousElementSibling !== previous) {
        if (previous === null) ui.transcript.prepend(node);
        else previous.after(node);
      }
      previous = node;
    }

    this.#renderedKey = renderKey;
    this.#renderFollowUps();
    this.#syncComposer();
    if (messages.length === 0) ui.body.scrollTop = 0;
    else if (following) this.#scrollToEnd();
    this.#syncJump();
  }

  #renderFollowUps() {
    const ui = this.#ui;
    const { messages } = this.#state;
    const last = messages[messages.length - 1];
    const asked = messages.filter((message) => message.role === 'user').map((message) => message.text);
    const questions = last?.role === 'assistant' && last.status === 'complete' && last.text.length > 0 ? followUpsFor(last, asked, this.#company) : [];
    const key = `${last?.id}|${questions.join('|')}`;

    if (ui.followups.dataset.key === key) return;
    ui.followups.dataset.key = key;
    ui.followupsList.replaceChildren(
      ...questions.map((question) => {
        const item = el('li');
        const button = el('button', { class: 'followup', type: 'button', 'data-question': question });

        button.append(icon('arrow', 15), question);
        item.append(button);
        return item;
      }),
    );
    ui.followups.hidden = questions.length === 0;
  }

  #syncComposer() {
    const ui = this.#ui;

    if (ui === undefined) return;

    const busy = this.#busy;
    const limit = this.#limit;
    const length = ui.input.value.trim().length;
    const remaining = limit === undefined ? undefined : limit - ui.input.value.length;

    ui.input.style.height = 'auto';
    ui.input.style.height = `${Math.min(ui.input.scrollHeight, 148)}px`;

    if (remaining !== undefined && remaining <= 200) {
      ui.counter.hidden = false;
      ui.counter.dataset.over = String(remaining < 0);
      ui.counter.textContent = remaining < 0 ? `${-remaining} characters over the limit` : `${remaining} characters left`;
    } else {
      ui.counter.hidden = true;
    }

    if (busy) {
      ui.send.dataset.mode = 'stop';
      ui.send.disabled = false;
      ui.send.setAttribute('aria-label', 'Stop the answer');
      ui.send.title = 'Stop the answer';
      // A visible word, not only an icon: stopping should be as obvious as sending.
      ui.send.replaceChildren(icon('stop', 16), el('span', { class: 'send-label', 'aria-hidden': 'true' }, 'Stop'));
    } else {
      ui.send.dataset.mode = 'send';
      ui.send.disabled = length === 0 || (remaining !== undefined && remaining < 0);
      ui.send.setAttribute('aria-label', 'Send question');
      ui.send.title = 'Send (Enter)';
      ui.send.replaceChildren(icon('send'));
    }

    ui.discoveryList.setAttribute('aria-disabled', String(busy));
    for (const button of ui.discoveryButtons) button.disabled = busy;
    for (const button of ui.followupsList.querySelectorAll('button')) button.disabled = busy;
  }

  #scrollToEnd() {
    const body = this.#ui.body;

    body.scrollTop = body.scrollHeight;
    this.#syncJump();
  }

  #syncJump() {
    this.#ui.jump.hidden = this.#state.messages.length === 0 || distanceFromEnd(this.#ui.body) < FOLLOW_THRESHOLD_PX;
  }

  /**
   * On a phone the panel is the whole screen, and with the on-screen keyboard open it should be the
   * part of the screen the keyboard leaves visible - which `100dvh` alone does not track in iOS Safari.
   */
  #fitViewport() {
    const viewport = globalThis.visualViewport;

    if (viewport === undefined || viewport === null || !matchMedia(NARROW).matches) {
      this.#ui.panel.style.removeProperty('--ia-viewport-height');
      return;
    }
    this.#ui.panel.style.setProperty('--ia-viewport-height', `${Math.round(viewport.height)}px`);
  }

  // --- Notices, announcements, copy ----------------------------------------------------------------

  /** @param {string} message */
  #showNotice(message) {
    this.#ui.noticeText.textContent = message;
    this.#ui.notice.hidden = false;
  }

  /** @param {boolean} refocus */
  #hideNotice(refocus) {
    if (this.#ui.notice.hidden) return;
    this.#ui.notice.hidden = true;
    if (refocus) this.#ui.input.focus();
  }

  /** @param {string} message */
  #announce(message) {
    const announcer = this.#ui.announcer;

    announcer.textContent = '';
    // A fresh text node after a tick, so a repeated message is announced again.
    setTimeout(() => {
      announcer.textContent = message;
    }, 60);
  }

  /**
   * @param {string} id
   * @param {string} phase
   */
  #announcePhase(id, phase) {
    if (phase !== 'searching' || this.#announcedPhaseFor === id) return;
    this.#announcedPhaseFor = id;
    this.#announce(`${this.#assistantName} is searching the knowledge base.`);
  }

  /** @param {string} id */
  #announceAnswer(id) {
    const answer = this.#state.messages.find((message) => message.id === id);

    if (answer === undefined) return;

    let words = plainText(parseMarkdown(answer.text)).replace(/\s+/gu, ' ').trim();

    if (words.length > ANNOUNCE_CHARACTERS) words = `${words.slice(0, ANNOUNCE_CHARACTERS).replace(/\s\S*$/u, '')}…`;
    const sources = answer.sources.length === 0 ? '' : ` ${answer.sources.length} source${answer.sources.length === 1 ? '' : 's'} listed.`;

    this.#announce(`${this.#assistantName} replied: ${words}${sources}`);
  }

  /**
   * @param {any} message
   * @param {HTMLButtonElement} button
   */
  async #copy(message, button) {
    const label = /** @type {HTMLElement} */ (button.querySelector('span'));
    let copied = false;

    try {
      await navigator.clipboard.writeText(copyText(message));
      copied = true;
    } catch {
      copied = false;
    }

    label.textContent = copied ? 'Copied' : 'Couldn’t copy';
    button.querySelector('svg')?.replaceWith(icon(copied ? 'check' : 'alert', 15));
    this.#announce(copied ? 'Answer copied to the clipboard.' : 'The answer couldn’t be copied. Your browser blocked clipboard access.');
    setTimeout(() => {
      if (!button.isConnected) return;
      label.textContent = 'Copy';
      button.querySelector('svg')?.replaceWith(icon('copy', 15));
    }, 2000);
  }
}

/** @param {HTMLElement} body */
function distanceFromEnd(body) {
  return body.scrollHeight - body.scrollTop - body.clientHeight;
}

/**
 * @param {unknown} value
 * @returns {string | undefined}
 */
function text(value) {
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : undefined;
}

/**
 * @param {string} name
 * @param {string | null} value
 */
function positive(name, value) {
  const number = Number(value);

  return value !== null && Number.isFinite(number) && number > 0 ? { [name]: number } : {};
}
