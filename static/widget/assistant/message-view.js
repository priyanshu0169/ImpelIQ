import { icon } from './icons.js';
import { parseMarkdown, plainText } from './markdown.js';
import { renderMarkdown } from './render-markdown.js';
import { describeSource } from './sources.js';
import { el } from './view.js';

const VISIBLE_SOURCES = 3;

/**
 * The stages of a turn, as the backend reports them (see conversation.js). Each has the label shown
 * while it is the current stage and, for stages that can be passed, the label shown once it has
 * been. Only stages that have really happened are ever listed: a stage is added when its event
 * arrives, never on a timer.
 */
const STAGES = Object.freeze({
  sending: { now: () => 'Sending your question', done: undefined },
  received: { now: () => 'Question received', done: () => 'Question received' },
  searching: {
    now: (/** @type {string | undefined} */ company) => (company === undefined ? 'Searching the knowledge base' : `Searching the ${company} knowledge base`),
    done: (/** @type {string | undefined} */ company) => (company === undefined ? 'Searched the knowledge base' : `Searched the ${company} knowledge base`),
  },
  preparing: { now: () => 'Preparing your answer', done: undefined },
});

/**
 * One message as DOM. Re-run whenever the message's `rev` changes; the element swaps the node.
 *
 * @param {any} message
 * @param {{
 *   assistantName: string,
 *   company: string | undefined,
 *   initial: string,
 *   locale: string | undefined,
 *   base: string | undefined,
 *   onRetry: (id: string) => void,
 *   onCopy: (message: any, button: HTMLButtonElement) => void,
 * }} context
 * @returns {HTMLElement}
 */
export function renderMessage(message, context) {
  return message.role === 'user' ? renderQuestion(message, context) : renderAnswer(message, context);
}

/**
 * The visitor's own words, as typed: plain text, never Markdown.
 *
 * @param {any} message
 * @param {{ locale: string | undefined }} context
 */
function renderQuestion(message, context) {
  const article = el('article', { class: 'message message-user', 'aria-label': 'You said' });

  article.append(el('div', { class: 'bubble' }, message.text));
  const time = timeElement(message.at, context.locale);

  if (time !== undefined) article.append(time);
  return article;
}

/**
 * @param {any} message
 * @param {Parameters<typeof renderMessage>[1]} context
 */
function renderAnswer(message, context) {
  const open = message.status === 'pending' || message.status === 'streaming';
  const article = el('article', { class: 'message message-assistant', 'aria-label': `${context.assistantName} replied` });

  if (open) article.setAttribute('aria-busy', 'true');

  const meta = el('div', { class: 'meta' });

  meta.append(el('span', { class: 'meta-mark', 'aria-hidden': 'true' }, context.initial), el('span', { class: 'meta-name' }, context.assistantName));
  const time = timeElement(message.at, context.locale);

  if (time !== undefined) meta.append(time);
  article.append(meta);

  if (message.status === 'pending') article.append(progress(message, context.company));

  if (message.text.length > 0) {
    const answer = el('div', { class: 'answer' });

    answer.append(renderMarkdown(message.text, { base: context.base }));
    if (message.status === 'streaming') {
      // The caret sits at the end of the last line of text, not on a line of its own.
      const blocks = answer.querySelectorAll('p, li, h3, h4, h5, td, pre code');

      (blocks[blocks.length - 1] ?? answer).append(el('span', { class: 'caret', 'aria-hidden': 'true' }));
    }
    article.append(answer);
  } else if (message.status === 'complete') {
    // A completed answer with no text: say so, rather than leave an empty space.
    article.append(el('div', { class: 'answer' }, 'I wasn’t able to put an answer together for that. Please try rephrasing your question.'));
  }

  const note = noteFor(message);

  if (note !== undefined) {
    // A stopped answer can be asked again in place, like a failed one.
    if (message.status === 'stopped') note.append(retryButton(message, context, 'ghost'));
    article.append(note);
  }
  if (message.failure !== undefined) article.append(failureBox(message, context));
  if (message.status === 'complete' && message.sources.length > 0) article.append(sourcesSection(message, context));
  if (!open && message.text.length > 0) article.append(actions(message, context));

  return article;
}

/**
 * The stages reached so far: the passed ones ticked, the current one with a working indicator.
 * "Sending" is not listed once the backend has answered - "Question received" says the same thing.
 *
 * @param {any} message
 * @param {string | undefined} company
 */
function progress(message, company) {
  const current = /** @type {keyof typeof STAGES} */ (message.phase in STAGES ? message.phase : 'sending');
  const reached = (Array.isArray(message.steps) ? message.steps : [current]).filter((/** @type {string} */ step) => step in STAGES);
  const passed = reached.filter((/** @type {string} */ step) => step !== current && STAGES[/** @type {keyof typeof STAGES} */ (step)].done !== undefined);
  const list = el('ol', { class: 'progress', 'aria-label': 'Progress' });

  for (const step of passed) {
    const item = el('li', { class: 'step step-done' });

    item.append(icon('check', 14), el('span', {}, /** @type {any} */ (STAGES[/** @type {keyof typeof STAGES} */ (step)].done)(company)));
    list.append(item);
  }

  const now = el('li', { class: 'step step-now' });
  const dots = el('span', { class: 'dots', 'aria-hidden': 'true' });

  dots.append(el('i'), el('i'), el('i'));
  now.append(dots, el('span', {}, STAGES[current].now(company)));
  list.append(now);
  return list;
}

/**
 * Honest labels for an answer that is not the whole answer.
 *
 * @param {any} message
 */
function noteFor(message) {
  let text;

  if (message.status === 'complete' && message.finishReason === 'length') {
    text = 'This answer reached its length limit and may be incomplete. Ask a follow-up question for more.';
  } else if (message.status === 'interrupted' && message.failure === undefined) {
    text = 'This answer was interrupted before it finished.';
  } else if (message.status === 'stopped') {
    text = 'You stopped this answer before it finished.';
  }

  if (text === undefined) return undefined;

  const note = el('div', { class: 'note' });

  note.append(icon('info', 15), el('span', { class: 'note-text' }, text));
  return note;
}

/**
 * @param {any} message
 * @param {Parameters<typeof renderMessage>[1]} context
 */
function failureBox(message, context) {
  const box = el('div', { class: 'failure' });
  const text = el('p', { class: 'failure-text' });

  // When some of the answer did arrive, say plainly that what is shown above is not all of it.
  const title = message.status === 'interrupted' ? 'This answer is incomplete' : message.failure.title;

  text.append(el('span', { class: 'failure-title' }, title), message.failure.message);
  box.append(text);

  if (message.failure.retry) box.append(retryButton(message, context, 'button button-secondary'));

  return box;
}

/**
 * @param {any} message
 * @param {Parameters<typeof renderMessage>[1]} context
 * @param {string} style
 */
function retryButton(message, context, style) {
  const retry = /** @type {HTMLButtonElement} */ (el('button', { class: style, type: 'button', 'data-action': 'retry' }));

  retry.append(icon('retry', 15), el('span', {}, 'Try again'));
  retry.addEventListener('click', () => context.onRetry(message.id));
  return retry;
}

/**
 * Citation cards: the title and address the backend returned, nothing more. The whole list
 * collapses; beyond three sources the rest sit behind "Show more".
 *
 * @param {any} message
 * @param {Parameters<typeof renderMessage>[1]} context
 */
function sourcesSection(message, context) {
  const section = el('section', { class: 'sources', 'aria-label': 'Sources' });
  const listId = `ia-sources-${message.id}`;
  const toggle = el('button', { class: 'sources-toggle', type: 'button', 'aria-expanded': 'true', 'aria-controls': listId });
  const list = el('ol', { class: 'source-list', id: listId });
  const cards = message.sources.map((/** @type {any} */ source, /** @type {number} */ index) => sourceCard(source, index, context.base));

  toggle.append(icon('chevron', 16), 'Sources', el('span', { class: 'source-count' }, String(message.sources.length)));
  list.append(...cards);
  section.append(toggle, list);

  let more;

  if (cards.length > VISIBLE_SOURCES) {
    const hidden = cards.slice(VISIBLE_SOURCES);

    for (const card of hidden) card.hidden = true;
    more = el('button', { class: 'sources-more', type: 'button', 'aria-controls': listId }, `Show ${hidden.length} more source${hidden.length === 1 ? '' : 's'}`);
    more.addEventListener('click', () => {
      for (const card of hidden) card.hidden = false;
      /** @type {HTMLElement} */ (more).remove();
      /** @type {HTMLElement | null} */ (hidden[0].querySelector('a, .source-card'))?.focus();
    });
    section.append(more);
  }

  toggle.addEventListener('click', () => {
    const expanded = toggle.getAttribute('aria-expanded') === 'true';

    toggle.setAttribute('aria-expanded', String(!expanded));
    list.hidden = expanded;
    if (more !== undefined) more.hidden = expanded;
  });

  return section;
}

/**
 * @param {{ title: string, url?: string }} source
 * @param {number} index
 * @param {string | undefined} base
 */
function sourceCard(source, index, base) {
  const item = el('li');
  const described = describeSource(source, base);
  const card = described.href === undefined ? el('div', { class: 'source-card' }) : el('a', { class: 'source-card', href: described.href, target: '_blank', rel: 'noopener noreferrer' });
  const meta = el('span', { class: 'source-meta' });

  if (described.label !== undefined) meta.append(el('span', { class: 'source-label' }, described.label));
  if (described.address !== undefined) meta.append(el('span', { class: 'source-address' }, described.address));

  card.append(el('span', { class: 'source-index', 'aria-hidden': 'true' }, String(index + 1)), el('span', { class: 'source-title' }, described.title));
  if (described.href !== undefined) {
    const external = el('span', { class: 'source-external' });

    external.append(icon('external', 15));
    card.append(external);
    card.setAttribute('aria-label', `${described.title}${described.address ? `, ${described.address}` : ''} (opens in a new tab)`);
  }
  card.append(meta);
  item.append(card);
  return item;
}

/**
 * Copy is the only per-answer action. There is deliberately no "helpful / not helpful": the backend
 * has no feedback endpoint, and a button that records nothing would tell visitors it had.
 *
 * @param {any} message
 * @param {Parameters<typeof renderMessage>[1]} context
 */
function actions(message, context) {
  const row = el('div', { class: 'message-actions' });
  const copy = /** @type {HTMLButtonElement} */ (el('button', { class: 'ghost', type: 'button', 'data-action': 'copy', 'aria-label': 'Copy this answer' }));

  copy.append(icon('copy', 15), el('span', {}, 'Copy'));
  copy.addEventListener('click', () => context.onCopy(message, copy));
  row.append(copy);
  return row;
}

/**
 * The answer as plain text for the clipboard, with its sources listed underneath.
 *
 * @param {any} message
 */
export function copyText(message) {
  const text = plainText(parseMarkdown(message.text));
  const sources = (message.sources ?? []).map((/** @type {any} */ source) => `- ${source.title}${source.url ? ` - ${source.url}` : ''}`);

  return sources.length > 0 ? `${text}\n\nSources:\n${sources.join('\n')}` : text;
}

/**
 * @param {string | undefined} at
 * @param {string | undefined} locale
 */
function timeElement(at, locale) {
  const date = at === undefined ? undefined : new Date(at);

  if (date === undefined || Number.isNaN(date.getTime())) return undefined;

  let label;

  try {
    label = new Intl.DateTimeFormat(locale, { hour: 'numeric', minute: '2-digit' }).format(date);
  } catch {
    label = date.toLocaleTimeString();
  }

  return el('time', { class: 'time', datetime: date.toISOString() }, label);
}
