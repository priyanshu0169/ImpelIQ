import { icon } from './icons.js';
import { STYLES } from './styles.js';
import { DISCOVERY } from './suggestions.js';

/**
 * The widget's fixed structure, built once. Everything the element changes later is returned by
 * name, so no code anywhere looks elements up by selector string.
 *
 * Semantics:
 * - The panel is a non-modal dialog (`aria-modal="false"`): focus is not trapped, the host page
 *   stays usable, Escape closes it and focus returns to the launcher.
 * - The conversation is a labelled region; new answers are announced through one polite status
 *   region once they are complete, not word by word as they stream.
 *
 * @param {ShadowRoot} root
 */
export function buildShell(root) {
  const style = document.createElement('style');
  const theme = document.createElement('style');

  style.textContent = STYLES;

  const launcher = el('button', { class: 'launcher', type: 'button', 'aria-expanded': 'false', 'aria-controls': 'ia-panel' });
  const launcherText = el('span');

  launcher.append(icon('chat', 20), launcherText);

  const panel = el('section', { class: 'panel', id: 'ia-panel', role: 'dialog', 'aria-modal': 'false', 'aria-labelledby': 'ia-title' });

  panel.hidden = true;

  const header = buildHeader();
  const confirm = buildConfirm();
  const body = el('div', { class: 'body' });
  const welcome = buildWelcome();
  const transcript = el('div', { class: 'transcript', role: 'region', 'aria-label': 'Conversation', tabindex: '-1' });
  const followups = el('div', { class: 'followups', role: 'group', 'aria-labelledby': 'ia-followups-label' });
  const followupsLabel = el('p', { class: 'followups-label', id: 'ia-followups-label' }, 'Suggested questions');
  const followupsList = el('ul', { class: 'followups-list', role: 'list' });

  followups.append(followupsLabel, followupsList);
  followups.hidden = true;
  transcript.hidden = true;
  body.append(welcome.root, transcript, followups);

  const jump = el('button', { class: 'jump', type: 'button', 'aria-label': 'Scroll to the latest message' });

  jump.append(icon('down'));
  jump.hidden = true;

  const bodyWrap = el('div', { class: 'body-wrap' });

  bodyWrap.append(body, jump);

  const notice = el('div', { class: 'notice', role: 'alert' });
  const noticeText = el('p', { class: 'notice-text' });
  const noticeClose = el('button', { class: 'icon-button', type: 'button', 'aria-label': 'Dismiss message' });

  noticeClose.append(icon('close', 16));
  notice.append(noticeText, noticeClose);
  notice.hidden = true;

  const composer = buildComposer();

  panel.append(header.root, confirm.root, bodyWrap, notice, composer.root);

  const announcer = el('div', { class: 'sr-only', role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });

  root.append(style, theme, launcher, panel, announcer);

  return {
    theme,
    launcher,
    launcherText,
    panel,
    ...header.parts,
    confirm: confirm.root,
    ...confirm.parts,
    body,
    welcome: welcome.root,
    ...welcome.parts,
    transcript,
    followups,
    followupsList,
    jump,
    notice,
    noticeText,
    noticeClose,
    ...composer.parts,
    announcer,
  };
}

function buildHeader() {
  const root = el('header', { class: 'header' });
  const mark = el('div', { class: 'mark', 'aria-hidden': 'true' });
  const identity = el('div', { class: 'identity' });
  const title = el('h2', { class: 'title', id: 'ia-title', tabindex: '-1' });
  const subtitle = el('p', { class: 'subtitle' });
  const actions = el('div', { class: 'actions' });
  const newConversation = el('button', { class: 'icon-button', type: 'button', 'aria-label': 'Start a new conversation', title: 'New conversation' });
  const contact = el('a', { class: 'icon-button', target: '_blank', rel: 'noopener noreferrer' });
  const close = el('button', { class: 'icon-button', type: 'button', 'aria-label': 'Close the assistant', title: 'Close' });

  newConversation.append(icon('compose'));
  contact.append(icon('mail'));
  contact.hidden = true;
  close.append(icon('close'));
  identity.append(title, subtitle);
  actions.append(newConversation, contact, close);
  root.append(mark, identity, actions);

  return { root, parts: { mark, title, subtitle, newConversation, contact, close } };
}

function buildConfirm() {
  const root = el('div', { class: 'confirm', role: 'group', 'aria-labelledby': 'ia-confirm-text' });
  const text = el('p', { id: 'ia-confirm-text' }, 'Start a new conversation? The current messages will be cleared from this window.');
  const actions = el('div', { class: 'confirm-actions' });
  const confirmCancel = el('button', { class: 'button button-secondary', type: 'button' }, 'Cancel');
  const confirmAccept = el('button', { class: 'button button-primary', type: 'button' }, 'Start new');

  actions.append(confirmCancel, confirmAccept);
  root.append(text, actions);
  root.hidden = true;

  return { root, parts: { confirmCancel, confirmAccept } };
}

function buildWelcome() {
  const root = el('div', { class: 'welcome' });
  const heading = el('h3', { class: 'welcome-title' }, 'How can we help you today?');
  // Neutral until the config arrives; then the site's own welcome message (see element.js).
  const text = el('p', { class: 'welcome-text' }, WELCOME_TEXT);
  const label = el('p', { class: 'discovery-label', id: 'ia-discovery-label' }, 'Get started');
  const list = el('ul', { class: 'discovery', role: 'list', 'aria-labelledby': 'ia-discovery-label' });
  /** @type {HTMLButtonElement[]} */
  const discoveryButtons = [];

  for (const action of DISCOVERY) {
    const item = el('li');
    const button = /** @type {HTMLButtonElement} */ (el('button', { class: 'discovery-card', type: 'button', 'data-question': action.question }));
    const badge = el('span', { class: 'discovery-icon' });
    const words = el('span', { class: 'discovery-words' });
    const chevron = el('span', { class: 'discovery-chevron', 'aria-hidden': 'true' });

    badge.append(icon(/** @type {any} */ (action.icon), 18));
    chevron.append(icon('arrow', 16));
    words.append(el('span', { class: 'discovery-title' }, action.title), el('span', { class: 'discovery-text' }, action.description));
    button.append(badge, words, chevron);
    item.append(button);
    list.append(item);
    discoveryButtons.push(button);
  }

  const contactLine = el('p', { class: 'welcome-contact' });
  const welcomeContact = el('a', { target: '_blank', rel: 'noopener noreferrer' }, 'Contact our team');

  contactLine.append('Prefer to speak with someone? ', welcomeContact);
  contactLine.hidden = true;
  root.append(heading, text, label, list, contactLine);

  return { root, parts: { welcomeText: text, discoveryList: list, discoveryButtons, welcomeContact, welcomeContactLine: contactLine } };
}

function buildComposer() {
  const root = el('form', { class: 'composer', novalidate: '' });
  const label = el('label', { class: 'sr-only', for: 'ia-input' }, 'Your question');
  const field = el('div', { class: 'field' });
  const input = /** @type {HTMLTextAreaElement} */ (el('textarea', { id: 'ia-input', rows: '1', autocomplete: 'off', enterkeyhint: 'send', 'aria-describedby': 'ia-disclaimer' }));
  const send = /** @type {HTMLButtonElement} */ (el('button', { class: 'send', type: 'submit', 'aria-label': 'Send question' }));
  const foot = el('div', { class: 'composer-foot' });
  const disclaimer = el('p', { class: 'disclaimer', id: 'ia-disclaimer' }, disclaimerFor(undefined));
  const counter = el('span', { class: 'counter', 'aria-live': 'polite' });

  send.append(icon('send'));
  counter.hidden = true;
  field.append(input, send);
  foot.append(disclaimer, counter);
  root.append(label, field, foot);

  return { root, parts: { composer: root, input, send, counter, disclaimer } };
}

/** The welcome screen's supporting text when the site configures no welcome message. */
export const WELCOME_TEXT = 'Ask a question and get answers drawn from published content, with links to the pages they come from.';

/**
 * The note under the composer. It names the company when one is configured, and never a domain.
 *
 * @param {string | undefined} company
 */
export function disclaimerFor(company) {
  const whose = company === undefined ? 'published' : `${company}’s published`;

  return `Answers are AI-generated from ${whose} content and can be inaccurate. Please don’t share personal or confidential information.`;
}

/**
 * @param {string} tag
 * @param {Record<string, string>} [attributes]
 * @param {string} [text]
 * @returns {HTMLElement}
 */
export function el(tag, attributes = {}, text) {
  const node = document.createElement(tag);

  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
