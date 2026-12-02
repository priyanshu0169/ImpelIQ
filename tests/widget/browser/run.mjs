/**
 * Browser tests for the Acme Learning assistant widget: real headless Chrome, driven over the DevTools
 * protocol with Node's built-in WebSocket (no npm dependencies), against mock-server.mjs. No model
 * or embedding service is called - every answer is a fixture.
 *
 * usage: node tests/widget/browser/run.mjs [out-dir]
 *   CHROME=<path to chrome>   (default: the standard Windows / macOS / Linux locations)
 *
 * Writes screenshots and results.json to out-dir (default: a temp directory). Exit code 1 on any failure.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { discoveryFor } from '../../../static/widget/assistant/suggestions.js';
import { CONFIG, SCENARIOS } from '../fixtures.mjs';

// The discovery actions as the widget words them for the configured company.
const DISCOVERY = discoveryFor(CONFIG.companyName);

const here = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(process.argv[2] ?? join(tmpdir(), `assistant-browser-${Date.now()}`));
const MOCK_PORT = 4310 + Math.floor(Math.random() * 400);
const DEBUG_PORT = 9400 + Math.floor(Math.random() * 400);
const HOST = `http://127.0.0.1:${MOCK_PORT}/`;
const VIEWPORTS = [[360, 640], [375, 667], [390, 844], [430, 932], [768, 1024], [1280, 800], [1440, 900]];
const CHROME =
  process.env.CHROME ??
  [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ].find((candidate) => existsSync(candidate));

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const results = [];

function check(group, name, ok, detail = '') {
  results.push({ group, name, ok: Boolean(ok), detail: String(detail) });
  process.stdout.write(`${ok ? 'PASS' : 'FAIL'}  ${group.padEnd(26)} ${name}${detail !== '' ? `  (${detail})` : ''}\n`);
}

if (CHROME === undefined) {
  process.stderr.write('Chrome not found; set CHROME=<path>\n');
  process.exit(2);
}

await mkdir(OUT, { recursive: true });

const mock = spawn(process.execPath, [join(here, 'mock-server.mjs'), String(MOCK_PORT)], { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((ready) => mock.stdout.once('data', ready));

const profile = join(OUT, 'chrome-profile');
const chrome = spawn(
  CHROME,
  [
    '--headless=new',
    `--remote-debugging-port=${DEBUG_PORT}`,
    `--user-data-dir=${process.platform === 'win32' ? profile.replaceAll('/', '\\') : profile}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--hide-scrollbars',
    '--force-color-profile=srgb',
    '--disable-gpu',
    'about:blank',
  ],
  { stdio: 'ignore' },
);

// --- DevTools protocol plumbing --------------------------------------------------------------------

let target;
for (let i = 0; i < 120 && target === undefined; i += 1) {
  await sleep(250);
  try {
    target = (await (await fetch(`http://127.0.0.1:${DEBUG_PORT}/json/list`)).json()).find((entry) => entry.type === 'page');
  } catch {
    // Chrome is still starting.
  }
}

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((open) => ws.addEventListener('open', open, { once: true }));
let nextId = 0;
const pending = new Map();
const consoleErrors = [];
ws.addEventListener('message', (event) => {
  const message = JSON.parse(event.data);
  if (message.id !== undefined && pending.has(message.id)) {
    pending.get(message.id)(message);
    pending.delete(message.id);
  }
  if (message.method === 'Runtime.exceptionThrown') consoleErrors.push(message.params.exceptionDetails?.exception?.description ?? message.params.exceptionDetails?.text);
  if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') consoleErrors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(' '));
});

const send = (method, params = {}) =>
  new Promise((ok, fail) => {
    const id = ++nextId;
    pending.set(id, (message) => (message.error ? fail(new Error(`${method}: ${message.error.message}`)) : ok(message.result)));
    ws.send(JSON.stringify({ id, method, params }));
  });

const js = async (expression) => {
  const result = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true });
  if (result.exceptionDetails) throw new Error(`${expression.slice(0, 120)} -> ${result.exceptionDetails.exception?.description ?? result.exceptionDetails.text}`);
  return result.result.value;
};

const until = async (expression, ms = 8000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await js(expression).catch(() => false)) return true;
    await sleep(50);
  }
  return false;
};

const ROOT = "document.querySelector('impelsys-assistant').shadowRoot";
const q = (selector) => `${ROOT}.querySelector(${JSON.stringify(selector)})`;
const qa = (selector) => `[...${ROOT}.querySelectorAll(${JSON.stringify(selector)})]`;

const shot = async (name) => {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  await writeFile(join(OUT, `${name}.png`), Buffer.from(data, 'base64'));
};

const KEYS = { Enter: 13, Escape: 27, Tab: 9 };
const press = async (key, modifiers = 0) => {
  const base = { key, code: key, windowsVirtualKeyCode: KEYS[key], nativeVirtualKeyCode: KEYS[key], modifiers };
  await send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...base });
  if (key === 'Enter') await send('Input.dispatchKeyEvent', { type: 'char', ...base, text: '\r' });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', ...base });
};

const clickAt = async (x, y) => {
  for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
};

const clickSelector = async (expression) => {
  const box = await js(`(() => { const node = ${expression}; node.scrollIntoView({ block: 'center' }); const r = node.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; })()`);
  await clickAt(box.x, box.y);
};

const activeDescription = () =>
  js(`(() => { const a = ${ROOT}.activeElement; if (a) return 'widget:' + (a.getAttribute('aria-label') || a.className || a.tagName); const d = document.activeElement; return 'page:' + (d?.id || d?.tagName); })()`);

const lastAnswer = `${qa('.message-assistant')}.at(-1)`;
const idle = () => until(`${q('.send')}.dataset.mode === 'send' && !${qa('[aria-busy="true"]')}.length`, 12000);
const requests = async () => (await (await fetch(`${HOST}__requests`)).json());

async function load(width, height, { config = 'normal', keepSession = false } = {}) {
  await fetch(`${HOST}__reset?config=${config}`);
  const touch = width <= 768;
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width <= 430 });
  await send('Emulation.setTouchEmulationEnabled', { enabled: touch, maxTouchPoints: touch ? 5 : 1 });
  if (!keepSession) {
    await send('Page.navigate', { url: HOST });
    await until(`document.readyState === 'complete'`);
    await js('sessionStorage.clear()');
  }
  await send('Page.navigate', { url: HOST });
  await until(`!!document.querySelector('impelsys-assistant')?.shadowRoot && ${q('.title')}.textContent === '${CONFIG.assistantName}'`, 10000);
}

async function openPanel() {
  await clickSelector(q('.launcher'));
  await until(`!${q('.panel')}.hidden`);
  await sleep(250);
}

async function ask(text) {
  await js(`${q('textarea')}.focus()`);
  await send('Input.insertText', { text });
  await press('Enter');
  await sleep(80);
  await idle();
  await sleep(120);
}

async function group(name, body) {
  try {
    await body();
  } catch (error) {
    check(name, 'completed without an exception', false, error.message.slice(0, 300));
  }
}

await send('Page.enable');
await send('Runtime.enable');
await send('Browser.grantPermissions', { origin: HOST.slice(0, -1), permissions: ['clipboardReadWrite', 'clipboardSanitizedWrite'] }).catch(() => undefined);

// --- 1. Welcome dashboard, contact, feedback absence, a11y basics (desktop) -----------------------

await group('1 welcome dashboard', async () => {
  await load(1280, 800);
  check('1 welcome dashboard', 'launcher shows the configured label', (await js(`${q('.launcher')}.textContent.trim()`)) === 'Ask Acme');
  check('1 welcome dashboard', 'closed widget covers nothing but its launcher', (await js(`document.elementFromPoint(640, 400)?.localName`)) !== 'impelsys-assistant');
  await shot('desktop-closed');
  await openPanel();
  check('1 welcome dashboard', 'heading', (await js(`${q('.welcome-title')}.textContent`)) === 'How can we help you today?');
  check('1 welcome dashboard', 'opens at the heading, not scrolled past it', await js(`(() => { const h = ${q('.welcome-title')}.getBoundingClientRect(); const b = ${q('.body')}.getBoundingClientRect(); return h.top >= b.top && h.bottom <= b.bottom; })()`));
  check('1 welcome dashboard', 'supporting text is the site’s configured welcome message', (await js(`${q('.welcome-text')}.textContent`)) === CONFIG.welcomeMessage);
  check('1 welcome dashboard', 'disclaimer names the configured company, not a hardcoded domain', (await js(`${q('.disclaimer')}.textContent`)).includes(`${CONFIG.companyName}’s published content`) && !(await js(`${q('.disclaimer')}.textContent`)).includes('.com'));
  check('1 welcome dashboard', 'all six actions visible without scrolling (desktop)', await js(`(() => { const body = ${q('.body')}.getBoundingClientRect(); return ${qa('.discovery-card')}.every((c) => c.getBoundingClientRect().bottom <= body.bottom + 1); })()`));
  check('1 welcome dashboard', 'no presence dot implying a live agent', await js(`getComputedStyle(${q('.mark')}, '::after').content === 'none' && getComputedStyle(${q('.launcher')}, '::before').content === 'none'`));
  const titles = await js(`${qa('.discovery-title')}.map((n) => n.textContent)`);
  check('1 welcome dashboard', 'six discovery actions in order', JSON.stringify(titles) === JSON.stringify(DISCOVERY.map((d) => d.title)), titles.join(' | '));
  check('1 welcome dashboard', 'free-text composer visible', await js(`(() => { const r = ${q('textarea')}.getBoundingClientRect(); return r.height > 0 && r.bottom <= innerHeight; })()`));
  check('1 welcome dashboard', 'composer focused on open (desktop)', (await activeDescription()).includes('ia-input') || (await js(`${ROOT}.activeElement === ${q('textarea')}`)));
  check('1 welcome dashboard', 'send disabled while composer empty', await js(`${q('.send')}.disabled`));
  check('1 welcome dashboard', 'host page still usable beside the open panel', (await js(`document.elementFromPoint(200, 200)?.localName`)) !== 'impelsys-assistant');
  await shot('desktop-welcome');
});

await group('19 contact link', async () => {
  const header = await js(`(() => { const a = ${q('.header a.icon-button')}; return { href: a.href, target: a.target, rel: a.rel, label: a.getAttribute('aria-label'), hidden: a.hidden }; })()`);
  check('19 contact link', 'header link goes to the verified contact page', header.href === CONFIG.supportUrl && !header.hidden, header.href);
  check('19 contact link', 'opens in a new tab, safely', header.target === '_blank' && header.rel.includes('noopener'));
  check('19 contact link', 'accessible name says where and how', header.label === 'Contact Acme Learning (opens in a new tab)', header.label);
  check('19 contact link', 'welcome screen offers the same link', (await js(`${q('.welcome-contact a')}.href`)) === CONFIG.supportUrl);
  check('19 contact link', 'no contact form or fake submission state', !(await js(`!!${ROOT}.querySelector('form:not(.composer), input[type=email]') || /request submitted|we will be in touch/i.test(${ROOT}.textContent)`)));
});

await group('22 accessibility attributes', async () => {
  const dialog = await js(`(() => { const p = ${q('.panel')}; return { role: p.getAttribute('role'), modal: p.getAttribute('aria-modal'), label: ${ROOT}.getElementById(p.getAttribute('aria-labelledby'))?.textContent }; })()`);
  check('22 accessibility attributes', 'non-modal dialog labelled by its title', dialog.role === 'dialog' && dialog.modal === 'false' && dialog.label === 'Acme Assistant', JSON.stringify(dialog));
  check('22 accessibility attributes', 'launcher reflects expanded state', (await js(`${q('.launcher')}.getAttribute('aria-expanded')`)) === 'true');
  const unnamed = await js(`[...${ROOT}.querySelectorAll('button, a[href], textarea')].filter((n) => !n.hidden && n.offsetParent !== null && !(n.getAttribute('aria-label') || n.textContent.trim() || (n.id && ${ROOT}.querySelector('label[for="' + n.id + '"]')))).map((n) => n.className)`);
  check('22 accessibility attributes', 'every visible control has an accessible name', unnamed.length === 0, unnamed.join(','));
  check('22 accessibility attributes', 'polite status region for announcements', (await js(`${q('[role=status][aria-live=polite]')} !== null`)));
  check('22 accessibility attributes', 'composer has a label and a description', await js(`!!${ROOT}.querySelector('label[for=ia-input]') && ${q('textarea')}.getAttribute('aria-describedby') === 'ia-disclaimer'`));
  check('22 accessibility attributes', 'svg icons hidden from assistive technology', await js(`${qa('svg')}.every((s) => s.getAttribute('aria-hidden') === 'true')`));
});

await group('18 feedback control', async () => {
  check('18 feedback control', 'no feedback control, because the API has no feedback endpoint', !(await js(`/helpful|thumbs|feedback|rate this/i.test(${ROOT}.innerHTML)`)));
});

// --- 2-4, 8, 9, 10, 17, 24: a normal conversation --------------------------------------------------

await group('2 quick action', async () => {
  await clickSelector(`${qa('.discovery-card')}[0]`);
  await sleep(100);
  await idle();
  await sleep(150);
  const sent = await requests();
  check('2 quick action', 'sends the action as an ordinary question through the chat API', sent.length === 1 && sent[0].path === '/v1/chat/stream' && sent[0].body.message === DISCOVERY[0].question, JSON.stringify(sent[0]?.body));
  check('24 existing behaviour', 'request body is exactly { message } on the first turn', JSON.stringify(Object.keys(sent[0].body)) === '["message"]');
  check('2 quick action', 'the question appears once as the visitor’s message', (await js(`${qa('.message-user .bubble')}.map((n) => n.textContent)`)).join('|') === DISCOVERY[0].question);
  check('2 quick action', 'welcome screen gives way to the conversation', await js(`${q('.welcome')}.hidden && !${q('.transcript')}.hidden`));
  check('2 quick action', 'focus is not lost when the card disappears', (await js(`${ROOT}.activeElement !== null`)));
});

await group('3 normal RAG response', async () => {
  const expected = SCENARIOS.services.at(-1).data;
  const text = await js(`${lastAnswer}.querySelector('.answer').textContent`);
  check('3 normal RAG response', 'answer rendered from the completed reply', text.includes('Acme Learning offers services across several areas') && text.includes('Would you like more detail'));
  check('10 stream completion', 'completed text appears exactly once', text.split('Would you like more detail').length === 2);
  check('3 normal RAG response', 'list with bold links rendered as elements', (await js(`${lastAnswer}.querySelectorAll('.answer li strong a[href^="https://acme-learning.example/services/"]').length`)) === 4);
  check('3 normal RAG response', 'answer links open in a new tab safely', await js(`[...${lastAnswer}.querySelectorAll('.answer a')].every((a) => a.target === '_blank' && a.rel.includes('noopener'))`));
  check('3 normal RAG response', 'shows the assistant name and a time', (await js(`${lastAnswer}.querySelector('.meta').textContent`)).startsWith('AAcme Assistant') && (await js(`!!${lastAnswer}.querySelector('time[datetime]')`)));
  check('22 accessibility attributes', 'completed answer announced politely', (await until(`${q('[role=status]')}.textContent.startsWith('Acme Assistant replied: Acme Learning offers services')`, 2000)), await js(`${q('[role=status]')}.textContent.slice(0, 60)`));

  // 4. citations
  const cards = await js(`[...${lastAnswer}.querySelectorAll('.source-card')].map((c) => ({ href: c.href, title: c.querySelector('.source-title').textContent, label: c.querySelector('.source-label')?.textContent, hidden: c.closest('li').hidden, aria: c.getAttribute('aria-label'), target: c.target, rel: c.rel }))`);
  check('4 citations', 'every returned source, with its real title and link', cards.length === expected.sources.length && cards.every((c, i) => c.title === expected.sources[i].title && c.href === expected.sources[i].url), cards.length);
  check('4 citations', 'type label read from the URL', cards.every((c) => c.label === 'Services'));
  check('4 citations', 'three shown, the rest behind "Show more"', cards.filter((c) => !c.hidden).length === 3 && (await js(`${lastAnswer}.querySelector('.sources-more').textContent`)) === 'Show 2 more sources');
  check('4 citations', 'citation links named for screen readers and open safely', cards.every((c) => c.aria.endsWith('(opens in a new tab)') && c.target === '_blank' && c.rel.includes('noopener')));
  await shot('desktop-answer');
  await clickSelector(`${lastAnswer}.querySelector('.sources-more')`);
  check('4 citations', '"Show more" reveals the rest', (await js(`[...${lastAnswer}.querySelectorAll('.source-list li')].filter((li) => !li.hidden).length`)) === 5);
  await clickSelector(`${lastAnswer}.querySelector('.sources-toggle')`);
  check('4 citations', 'sources collapse, with aria-expanded updated', await js(`${lastAnswer}.querySelector('.source-list').hidden && ${lastAnswer}.querySelector('.sources-toggle').getAttribute('aria-expanded') === 'false'`));
  await clickSelector(`${lastAnswer}.querySelector('.sources-toggle')`);
  check('4 citations', 'and expand again', await js(`!${lastAnswer}.querySelector('.source-list').hidden`));
});

await group('8 follow-ups', async () => {
  const followUps = await js(`${qa('.followup')}.map((b) => b.textContent)`);
  check('8 follow-ups', 'up to three suggested questions after the answer', followUps.length === 3, followUps.join(' | '));
  check('8 follow-ups', 'none repeats the topic just asked about (services)', !followUps.includes('What are the related solutions?'));
  check('8 follow-ups', 'labelled group', (await js(`${q('.followups')}.getAttribute('role')`)) === 'group');
  await clickSelector(`${qa('.followup')}[0]`);
  await sleep(100);
  await idle();
  const sent = await requests();
  check('8 follow-ups', 'clicking one sends it through the chat API', sent.at(-1).body.message === followUps[0]);
  check('24 existing behaviour', 'second turn continues the same conversation id', sent.at(-1).body.conversationId === 'c_fixture', JSON.stringify(sent.at(-1).body));
  check('24 existing behaviour', 'no field other than message and conversationId is ever sent', sent.every((r) => Object.keys(r.body).every((k) => k === 'message' || k === 'conversationId')));
  check('8 follow-ups', 'follow-ups shown only after the latest answer', (await js(`${qa('.followups-list')}.length`)) === 1);
});

await group('17 copy response', async () => {
  await clickSelector(`${lastAnswer}.querySelector('[data-action=copy]')`);
  await sleep(150);
  const label = await js(`${lastAnswer}.querySelector('[data-action=copy] span').textContent`);
  check('17 copy response', 'button confirms the copy only when it happened', label === 'Copied' || label === 'Couldn’t copy', label);
  const clip = await js(`navigator.clipboard.readText().catch((e) => 'unreadable:' + e.name)`);
  check('17 copy response', 'clipboard holds the answer text and its sources, without Markdown', label === 'Copied' ? clip.includes('Acme Learning offers services across several areas') && clip.includes('Sources:') && !clip.includes('**') : true, clip.slice(0, 60));
});

await group('24 existing behaviour', async () => {
  await send('Page.reload');
  await until(`!!document.querySelector('impelsys-assistant')?.shadowRoot && ${q('.title')}.textContent === 'Acme Assistant'`);
  await openPanel();
  check('24 existing behaviour', 'conversation restored after moving to another page', (await js(`${qa('.message')}.length`)) === 4);
  await ask('Hello there');
  check('24 existing behaviour', 'and it continues the same conversation', (await requests()).at(-1).body.conversationId === 'c_fixture');
  check('24 existing behaviour', 'conversation id is never shown to the visitor', !(await js(`${ROOT}.textContent.includes('c_fixture') || document.body.outerHTML.includes('c_fixture')`)));
});

// --- 5, 6, 7, 12: other answer shapes -----------------------------------------------------------

await group('5 no citations', async () => {
  check('5 no citations', 'an answer without sources shows no sources section', !(await js(`!!${lastAnswer}.querySelector('.sources')`)));
  const followUps = await js(`${qa('.followup')}.map((b) => b.textContent)`);
  check('5 no citations', 'and leads back into the site rather than "more detail"', !followUps.includes('Can you explain this in more detail?') && followUps.length > 0, followUps.join(' | '));
});

await group('7 markdown lists and tables', async () => {
  await ask('Show me a table');
  check('7 markdown lists and tables', 'heading rendered below the panel title (h3)', (await js(`${lastAnswer}.querySelector('.answer h3')?.textContent`)) === 'Services at a glance');
  check('7 markdown lists and tables', 'table with header cells and alignment', (await js(`${lastAnswer}.querySelectorAll('.table-scroll table th[scope=col]').length`)) === 3 && (await js(`${lastAnswer}.querySelector('th:nth-child(3)').style.textAlign`)) === 'right');
  check('7 markdown lists and tables', 'table scrolls inside a focusable, labelled region', await js(`(() => { const t = ${lastAnswer}.querySelector('.table-scroll'); return t.tabIndex === 0 && t.getAttribute('role') === 'region'; })()`));
  check('7 markdown lists and tables', 'ordered list with a nested bulleted list', (await js(`${lastAnswer}.querySelectorAll('.answer ol > li > ul > li').length`)) === 2);
  check('7 markdown lists and tables', 'inline code and a code block', await js(`!!${lastAnswer}.querySelector('.answer li code') && !!${lastAnswer}.querySelector('.answer pre code')`));
  check('7 markdown lists and tables', 'wide content does not widen the panel', await js(`${q('.body')}.scrollWidth <= ${q('.body')}.clientWidth`));
  await shot('desktop-table');
});

await group('6 long answer', async () => {
  await ask('Give me a long answer');
  check('6 long answer', 'all fourteen paragraphs rendered', (await js(`${lastAnswer}.querySelectorAll('.answer p').length`)) === 14);
  check('6 long answer', 'conversation scrolls, the composer stays put', await js(`(() => { const b = ${q('.body')}; const c = ${q('.composer')}.getBoundingClientRect(); return b.scrollHeight > b.clientHeight && c.bottom <= innerHeight; })()`));
  await js(`${q('.body')}.scrollTop = 0; ${q('.body')}.dispatchEvent(new Event('scroll'))`);
  await sleep(80);
  check('6 long answer', 'scrolled up: a "latest message" button appears', !(await js(`${q('.jump')}.hidden`)));
  await clickSelector(q('.jump'));
  await sleep(80);
  check('6 long answer', 'and returns to the end', await js(`${q('.body')}.scrollHeight - ${q('.body')}.scrollTop - ${q('.body')}.clientHeight < 2`));
});

await group('12 empty / no-answer', async () => {
  await ask('Something unknown');
  check('12 empty / no-answer', 'the backend’s no-answer copy is shown, with its contact link', (await js(`${lastAnswer}.querySelector('.answer a')?.href`)) === 'https://www.acme-learning.example/contact/');
  check('12 empty / no-answer', 'no sources invented for it', !(await js(`!!${lastAnswer}.querySelector('.sources')`)));
  await ask('Empty answer');
  check('12 empty / no-answer', 'an empty reply gets an honest message, not a blank space', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).startsWith('I wasn’t able to put an answer together'));
  await ask('Cut short');
  check('12 empty / no-answer', 'a length-limited answer is labelled as possibly incomplete', (await js(`${lastAnswer}.querySelector('.note').textContent`)).includes('length limit'));
});

// --- 9, 10: streaming --------------------------------------------------------------------------

await group('9 streaming', async () => {
  await load(1280, 800);
  await openPanel();
  await js(`${q('textarea')}.focus()`);
  await send('Input.insertText', { text: 'Slow answer' });
  await press('Enter');
  check('9 streaming', 'question shown immediately', await until(`${qa('.message-user')}.length === 1`, 1000));
  check('9 streaming', 'honest progress while searching', await until(`${lastAnswer}.querySelector('.progress .step-now')?.textContent.includes('Searching the Acme Learning knowledge base')`, 1500));
  check('9 streaming', 'stages already passed are ticked, and only those', (await js(`[...${lastAnswer}.querySelectorAll('.progress .step-done')].map((n) => n.textContent).join('|')`)) === 'Question received');
  check('9 streaming', 'after the search: preparing, with the search ticked', await until(`${lastAnswer}.querySelector('.progress .step-now')?.textContent === 'Preparing your answer' && [...${lastAnswer}.querySelectorAll('.progress .step-done')].map((n) => n.textContent).join('|') === 'Question received|Searched the Acme Learning knowledge base'`, 3000));
  check('9 streaming', 'answer marked busy while it is written', await js(`${lastAnswer}.getAttribute('aria-busy') === 'true'`));
  check('9 streaming', 'send becomes Stop', (await js(`${q('.send')}.getAttribute('aria-label')`)) === 'Stop the answer');
  check('9 streaming', 'Stop is a visible word, not only an icon', (await js(`${q('.send')}.textContent.trim()`)) === 'Stop');
  check('9 streaming', 'text appears as it streams', await until(`(${lastAnswer}.querySelector('.answer')?.textContent.length ?? 0) > 20 && !!${lastAnswer}.querySelector('.caret')`, 5000));
  await shot('desktop-streaming');
  await send('Input.insertText', { text: 'typed while waiting' });
  await press('Enter');
  check('21 keyboard', 'Enter while an answer is streaming does not send a second question', (await requests()).length === 1);
  await idle();
  await sleep(100);
  check('10 stream completion', 'busy state cleared and caret removed', await js(`${lastAnswer}.getAttribute('aria-busy') === null && !${lastAnswer}.querySelector('.caret')`));
  check('10 stream completion', 'final text equals the completed answer', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).split('Would you like more detail').length === 2);
  check('21 keyboard', 'draft typed during the answer is preserved', (await js(`${q('textarea')}.value`)) === 'typed while waiting');
  await js(`${q('textarea')}.value = ''; ${q('textarea')}.dispatchEvent(new Event('input'))`);
  await ask('Corrected answer');
  check('10 stream completion', 'when deltas and completed answer differ, the completed answer wins', (await js(`${lastAnswer}.querySelector('.answer').textContent`)) === 'The corrected, authoritative answer.');
  await ask('Silent model');
  check('10 stream completion', 'an answer with no streamed text still appears', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).startsWith('I couldn\'t find that'));
  await ask('Hello there');
  check('9 streaming', 'a small-talk reply never claims to have searched', !(await js(`${ROOT}.textContent`)).includes('Searched the'));
});

await group('10 stop', async () => {
  await load(1280, 800);
  await openPanel();
  await js(`document.querySelector('impelsys-assistant').ask('Slow answer')`);
  await until(`(${lastAnswer}.querySelector('.answer')?.textContent.length ?? 0) > 20`, 6000);
  await clickSelector(q('.send'));
  check('10 stop', 'stopping keeps the words already written, labelled', await until(`(${lastAnswer}.querySelector('.note')?.textContent ?? '').includes('You stopped this answer')`, 3000));
  check('10 stop', 'a stopped answer offers "Try again" in place', await js(`!!${lastAnswer}.querySelector('.note [data-action=retry]')`));
  await clickSelector(`${lastAnswer}.querySelector('[data-action=retry]')`);
  await idle();
  check('10 stop', 'the retried answer completes in the same place', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).includes('Would you like more detail') && !(await js(`!!${lastAnswer}.querySelector('.note')`)));
  check('10 stop', 'the question is not duplicated', (await js(`${qa('.message-user .bubble')}.filter((n) => n.textContent === 'Slow answer').length`)) === 1);
});

// --- 11, 13, 14: failures and retry -----------------------------------------------------------------

await group('11 stream failure', async () => {
  await ask('Stream fails');
  check('11 stream failure', 'text that arrived is kept', (await js(`${lastAnswer}.querySelector('.answer').textContent`)) === 'Acme Learning offers several services');
  check('11 stream failure', 'the partial text is labelled incomplete', (await js(`${lastAnswer}.querySelector('.failure-title').textContent`)) === 'This answer is incomplete');
  check('11 stream failure', 'failure explained in the site’s own words',(await js(`${lastAnswer}.querySelector('.failure').textContent`)).includes(CONFIG.fallbackMessage));
  check('11 stream failure', 'no internal detail shown', !(await js(`/10\\.0\\.0\\.12|req-123|UPSTREAM|exploded|Traceback/.test(${ROOT}.textContent)`)));
  check('11 stream failure', 'a retry is offered', await js(`!!${lastAnswer}.querySelector('[data-action=retry]')`));
  await shot('desktop-failure');
  await ask('Fails before text');
  check('11 stream failure', 'a failure before any text shows only the explanation', await js(`!${lastAnswer}.querySelector('.answer') && !!${lastAnswer}.querySelector('.failure')`));
  await ask('Connection drops');
  check('11 stream failure', 'a dropped connection keeps the partial text and says so', (await js(`${lastAnswer}.textContent`)).includes('Partial words before the drop') && (await js(`${lastAnswer}.querySelector('.failure').textContent`)).includes('interrupted'));
});

await group('13 API timeout', async () => {
  const started = Date.now();
  await ask('Never answers');
  const took = Date.now() - started;
  check('13 API timeout', 'a silent stream ends with a timeout message', (await js(`${lastAnswer}.querySelector('.failure')?.textContent ?? ''`)).includes('took too long'), `${took}ms`);
  check('13 API timeout', 'with a retry', await js(`!!${lastAnswer}.querySelector('[data-action=retry]')`));
});

await group('14 retry', async () => {
  await ask('Flaky question');
  check('14 retry', 'first attempt fails', await js(`!!${lastAnswer}.querySelector('[data-action=retry]')`));
  await clickSelector(`${lastAnswer}.querySelector('[data-action=retry]')`);
  await sleep(100);
  await idle();
  await sleep(100);
  check('14 retry', 'retry succeeds in the same place', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).includes('Acme Learning offers services') && !(await js(`!!${lastAnswer}.querySelector('.failure')`)));
  check('14 retry', 'the question is not duplicated', (await js(`${qa('.message-user .bubble')}.filter((n) => n.textContent === 'Flaky question').length`)) === 1);
  check('14 retry', 'it was sent twice', (await requests()).filter((r) => r.body.message === 'Flaky question').length === 2);
  check('14 retry', 'focus is kept in the widget after the retry button disappears', await js(`${ROOT}.activeElement !== null`));
  await ask('Rate limited');
  check('14 retry', 'a refused question is taken back out of the conversation', (await js(`${qa('.message-user .bubble')}.some((n) => n.textContent === 'Rate limited')`)) === false);
  check('14 retry', 'and returned to the composer, unsent text preserved', (await js(`${q('textarea')}.value`)) === 'Rate limited');
  check('14 retry', 'with an alert saying how long to wait', (await js(`!${q('.notice')}.hidden && ${q('.notice')}.getAttribute('role') === 'alert' && ${q('.notice-text')}.textContent.includes('7 seconds')`)));
  await shot('desktop-rate-limited');
  await js(`${q('textarea')}.value = ''; ${q('textarea')}.dispatchEvent(new Event('input'))`);
  await ask('Service busy');
  check('14 retry', 'service unavailable is explained without detail', (await js(`${q('.notice-text')}.textContent`)).includes('temporarily unavailable'));
  await js(`${q('textarea')}.value = ''; ${q('textarea')}.dispatchEvent(new Event('input'))`);
  await ask('Server error');
  check('14 retry', 'a server error keeps the question and offers a retry', await js(`!!${lastAnswer}.querySelector('[data-action=retry]') && !/500|INTERNAL/.test(${lastAnswer}.textContent)`));
});

// --- 15, 16: new / clear conversation ----------------------------------------------------------------

await group('15 new conversation', async () => {
  await clickSelector(q('[aria-label="Start a new conversation"]'));
  check('16 clear conversation', 'asks for confirmation first', await js(`!${q('.confirm')}.hidden`));
  check('16 clear conversation', 'focus moves to Cancel, the safe choice', (await activeDescription()) === 'widget:button button-secondary');
  await press('Escape');
  check('16 clear conversation', 'Escape cancels and keeps the conversation', await js(`${q('.confirm')}.hidden && ${qa('.message')}.length > 0`));
  check('16 clear conversation', 'focus returns to the control', (await activeDescription()) === 'widget:Start a new conversation');
  await clickSelector(q('[aria-label="Start a new conversation"]'));
  await clickSelector(q('.confirm .button-primary'));
  await sleep(100);
  check('15 new conversation', 'messages cleared and welcome back', await js(`${qa('.message')}.length === 0 && !${q('.welcome')}.hidden`));
  check('15 new conversation', 'this tab’s saved copy cleared', (await js(`sessionStorage.getItem('impelsys-assistant:v1')`)) === null);
  await ask('Hello there');
  check('15 new conversation', 'next question starts a new conversation (no id sent)', (await requests()).at(-1).body.conversationId === undefined);
});

// --- 23: untrusted HTML -------------------------------------------------------------------------------

await group('23 untrusted HTML', async () => {
  await ask('Unsafe output');
  check('23 untrusted HTML', 'no script ran', (await js(`window.__pwned === undefined`)));
  check('23 untrusted HTML', 'no script, img, iframe or raw anchor elements created', (await js(`${lastAnswer}.querySelectorAll('script, img, iframe, object, embed, [onerror], [onclick]').length`)) === 0);
  check('23 untrusted HTML', 'markup shown as literal text', (await js(`${lastAnswer}.querySelector('.answer').textContent`)).includes('<script>window.__pwned = true</script>'));
  const hrefs = await js(`[...${lastAnswer}.querySelectorAll('a')].map((a) => a.getAttribute('href'))`);
  check('23 untrusted HTML', 'javascript: and data: links are not clickable', hrefs.every((href) => /^https:\/\//.test(href)), hrefs.join(' '));
  check('23 untrusted HTML', 'a source with an unsafe URL is shown as text, not a link', (await js(`(() => { const cards = [...${lastAnswer}.querySelectorAll('.source-card')]; return cards[0].localName === 'div' && cards[0].textContent.includes('Bad <b>source</b>'); })()`)));
});

// --- 21: keyboard -----------------------------------------------------------------------------------------

await group('21 keyboard', async () => {
  await load(1280, 800);
  await js(`document.getElementById('host-button').focus()`);
  await press('Tab');
  check('21 keyboard', 'Tab from the page reaches the launcher', (await js(`${ROOT}.activeElement === ${q('.launcher')}`)));
  await press('Enter');
  await sleep(200);
  check('21 keyboard', 'Enter opens the panel with the composer focused', await js(`!${q('.panel')}.hidden && ${ROOT}.activeElement === ${q('textarea')}`));
  await send('Input.insertText', { text: 'line one' });
  await press('Enter', 8);
  await send('Input.insertText', { text: 'line two' });
  check('21 keyboard', 'Shift+Enter adds a line instead of sending', (await js(`${q('textarea')}.value`)) === 'line one\nline two' && (await requests()).length === 0);
  await js(`${q('textarea')}.value = ''; ${q('textarea')}.dispatchEvent(new Event('input'))`);
  await js(`${q('.title')}.focus()`);
  const order = [];
  for (let i = 0; i < 12; i += 1) {
    await press('Tab');
    order.push(await activeDescription());
  }
  check('21 keyboard', 'logical order: header actions, then discovery, then composer', order[0] === 'widget:Start a new conversation' && order[1].startsWith('widget:Contact Acme Learning') && order[2] === 'widget:Close the assistant' && order[3] === 'widget:discovery-card', order.slice(0, 5).join(' > '));
  check('21 keyboard', 'focus is not trapped: Tab eventually leaves the widget', order.some((entry) => entry.startsWith('page:')), order.slice(-3).join(' > '));
  await js(`${q('textarea')}.focus()`);
  await press('Escape');
  await sleep(100);
  check('21 keyboard', 'Escape closes and focus returns to the launcher', await js(`${q('.panel')}.hidden && ${ROOT}.activeElement === ${q('.launcher')}`));
  await press('Enter');
  await sleep(150);
  await js(`${q('textarea')}.focus()`);
  await send('Input.insertText', { text: 'Hello there' });
  await press('Enter');
  await press('Enter');
  await idle();
  check('21 keyboard', 'pressing Enter twice sends once', (await requests()).length === 1);
  check('22 accessibility attributes', 'visible focus ring on keyboard focus', (await (async () => {
    await js(`${q('[aria-label="Start a new conversation"]')}.focus()`);
    await press('Tab');
    return js(`getComputedStyle(${ROOT}.activeElement).outlineStyle !== 'none'`);
  })()));
});

// --- 22: contrast and reduced motion --------------------------------------------------------------------

await group('22 contrast', async () => {
  await ask('Show me a table');
  const pairs = await js(`(() => {
    // Chrome reports color-mix() results as color(srgb r g b) with 0-1 channels, rgb() as 0-255.
    const parse = (c) => { const n = c.match(/[\\d.]+/g).slice(0, 3).map(Number); return c.startsWith('color(') ? n.map((v) => v * 255) : n; };
    const lum = ([r, g, b]) => [r, g, b].map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }).reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
    const ratio = (a, b) => { const [x, y] = [lum(parse(a)), lum(parse(b))].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };
    const bg = (n) => { while (n) { const c = getComputedStyle(n).backgroundColor; if (c && !c.endsWith(', 0)') && !c.endsWith('/ 0)') && c !== 'transparent') return c; n = n.parentElement || n.getRootNode().host; } return 'rgb(255, 255, 255)'; };
    const root = ${ROOT};
    const pick = (sel) => root.querySelector(sel);
    return ['.title', '.subtitle', '.answer p', '.answer a', '.source-title', '.source-address', '.source-label', '.disclaimer', '.followup', '.meta .time', '.message-user .bubble', '.launcher', '.sources-toggle']
      .map((sel) => { const n = pick(sel); if (!n) return { sel, ratio: 0 }; return { sel, ratio: Math.round(ratio(getComputedStyle(n).color, bg(n)) * 100) / 100 }; });
  })()`);
  for (const pair of pairs) check('22 contrast', `${pair.sel} text at least 4.5:1`, pair.ratio >= 4.5, pair.ratio);
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  await js(`${q('textarea')}.focus()`);
  await send('Input.insertText', { text: 'Slow answer' });
  await press('Enter');
  await until(`!!${lastAnswer}.querySelector('.dots i')`, 2000);
  check('22 accessibility attributes', 'reduced motion: indicators stop animating', (await js(`getComputedStyle(${lastAnswer}.querySelector('.dots i')).animationName`)) === 'none');
  await idle();
  await send('Emulation.setEmulatedMedia', { features: [] });
});

// --- 24: buffered mode and config failure -----------------------------------------------------------

await group('24 existing behaviour', async () => {
  await load(1280, 800, { config: 'buffered' });
  await openPanel();
  await ask('What solutions and services does Acme Learning offer?');
  check('24 existing behaviour', 'site with streaming off uses POST /v1/chat', (await requests()).at(-1).path === '/v1/chat');
  check('24 existing behaviour', 'and the answer renders the same', (await js(`${lastAnswer}.querySelectorAll('.source-card').length`)) === 5);
  await load(1280, 800, { config: 'down' });
  await openPanel();
  check('24 existing behaviour', 'without config the widget still opens, with neutral defaults', (await js(`${q('.welcome-title')}.textContent`)) === 'How can we help you today?' && (await js(`${q('.header a.icon-button')}.hidden`)));
  check('24 existing behaviour', 'and names no company at all', !/acme/i.test(await js(`${q('.panel')}.textContent`)), (await js(`${q('.welcome-text')}.textContent`)));
  check('24 existing behaviour', 'and uses neutral, not brand, colours', (await js(`getComputedStyle(${q('.send')}).backgroundColor`)) === 'rgb(51, 65, 85)');
});

// --- 25: the panel is opaque - the host page never shows through it ---------------------------------

await group('25 opaque surfaces', async () => {
  await load(1280, 800);
  await clickSelector(q('.launcher'));
  // Read straight away, while the opening animation is still running.
  const opening = await js(`(() => {
    const root = ${ROOT};
    const panel = ${q('.panel')};
    const chain = []; for (let n = panel; n; n = n.parentElement || n.getRootNode().host) chain.push(Number(getComputedStyle(n).opacity));
    const sheets = [...root.querySelectorAll('style')].map((s) => s.sheet).concat(root.adoptedStyleSheets ?? []);
    const rise = sheets.flatMap((s) => [...s.cssRules]).find((r) => r.name === 'ia-rise');
    return { minOpacity: Math.min(...chain), riseFades: rise ? /opacity/.test(rise.cssText) : null, animation: getComputedStyle(panel).animationName };
  })()`);
  check('25 opaque surfaces', 'panel fully opaque while it opens (no fade)', opening.minOpacity === 1 && opening.riseFades === false, JSON.stringify(opening));
  await sleep(400);
  const solid = await js(`(() => ['.panel', '.header', '.body', '.composer', '.field'].map((s) => getComputedStyle(${ROOT}.querySelector(s)).backgroundColor))()`);
  check('25 opaque surfaces', 'panel, header, body, composer and field have solid backgrounds', solid.every((c) => c.startsWith('rgb(')), solid.join(' | '));
  // A host page that sets a translucent surface colour must still not show through.
  await js(`(() => {
    const s = document.createElement('style'); s.id = 'translucent'; s.textContent = 'impelsys-assistant { --ia-surface: rgba(255, 255, 255, 0.3); }'; document.head.append(s);
    // Dense dark text across the whole page, right behind the panel.
    const f = document.createElement('div'); f.id = 'filler';
    f.style.cssText = 'position:fixed;inset:0;z-index:1;color:#000;font:700 16px/1.2 sans-serif;overflow:hidden;pointer-events:none';
    f.textContent = 'HOST PAGE TEXT '.repeat(900); document.body.append(f); return true;
  })()`);
  await sleep(200);
  const rect = await js(`(() => { const r = ${q('.panel')}.getBoundingClientRect(); return { x: Math.round(r.x) + 20, y: Math.round(r.y) + 20, width: Math.round(r.width) - 40, height: Math.round(r.height) - 40, scale: 1 }; })()`);
  const withPage = (await send('Page.captureScreenshot', { format: 'png', clip: rect })).data;
  await js(`document.getElementById('filler').style.visibility = 'hidden'`);
  await sleep(200);
  const withoutPage = (await send('Page.captureScreenshot', { format: 'png', clip: rect })).data;
  check('25 opaque surfaces', 'host page content never visible through the panel (pixel check)', withPage === withoutPage);
  await js(`document.getElementById('translucent')?.remove(); document.getElementById('filler')?.remove()`);
});

// --- 20 + section 6: every viewport --------------------------------------------------------------------

for (const [width, height] of VIEWPORTS) {
  const vp = `${width}x${height}`;
  await group(`20 layout ${vp}`, async () => {
    await load(width, height);
    const closed = await js(`(() => { const r = ${q('.launcher')}.getBoundingClientRect(); return { r: r.right, b: r.bottom, w: r.width, h: r.height, hit: document.elementFromPoint(innerWidth / 2, innerHeight / 2)?.localName }; })()`);
    check(`20 layout ${vp}`, 'closed: launcher on screen, page uncovered', closed.r <= width && closed.b <= height && closed.h >= 44 && closed.hit !== 'impelsys-assistant', JSON.stringify(closed));
    await openPanel();
    await shot(`${vp}-welcome`);
    const welcome = await js(`(() => {
      const p = ${q('.panel')}.getBoundingClientRect();
      const cards = ${qa('.discovery-card')}.map((c) => c.getBoundingClientRect());
      const buttons = ${qa('.header .icon-button')}.filter((b) => !b.hidden).map((b) => b.getBoundingClientRect());
      return { panel: [p.left, p.top, p.right, p.bottom].map(Math.round), columns: new Set(cards.map((c) => Math.round(c.left))).size, minCard: Math.min(...cards.map((c) => c.height)), minButton: Math.min(...buttons.map((b) => Math.min(b.width, b.height))), focus: ${ROOT}.activeElement?.className ?? null, pageScroll: document.documentElement.scrollWidth - innerWidth, launcherHidden: ${q('.launcher')}.hidden };
    })()`);
    const phone = width <= 520;
    check(`20 layout ${vp}`, phone ? 'phone: full-screen sheet' : 'floating panel inside the viewport', phone ? welcome.panel.join() === `0,0,${width},${height}` : welcome.panel[0] >= 0 && welcome.panel[1] >= 0 && welcome.panel[2] <= width && welcome.panel[3] <= height, welcome.panel.join());
    check(`20 layout ${vp}`, 'discovery actions in one aligned list, each a comfortable target', welcome.columns === 1 && welcome.minCard >= (phone ? 44 : 40), `${welcome.columns} column(s), min ${Math.round(welcome.minCard)}px`);
    check(`20 layout ${vp}`, phone ? 'header controls at least 44px' : 'header controls at least 36px', welcome.minButton >= (phone ? 44 : 36), welcome.minButton);
    if (phone) check(`20 layout ${vp}`, 'phone: keyboard not raised on open (title focused)', welcome.focus === 'title', welcome.focus);
    check(`20 layout ${vp}`, 'no horizontal page scroll', welcome.pageScroll <= 0, welcome.pageScroll);
    await ask('Show me a table');
    await ask('Give me a long answer');
    const convo = await js(`(() => {
      const body = ${q('.body')};
      const box = body.getBoundingClientRect();
      const wide = [...body.querySelectorAll('*')].filter((n) => !n.closest('.table-scroll, pre') && n.getBoundingClientRect().right > box.right + 1).map((n) => n.className || n.localName).slice(0, 3);
      const composer = ${q('.composer')}.getBoundingClientRect();
      const header = ${q('.header')}.getBoundingClientRect();
      return { wide, bodyScroll: body.scrollWidth - body.clientWidth, composerBottom: Math.round(composer.bottom), headerTop: Math.round(header.top), pageScroll: document.documentElement.scrollWidth - innerWidth };
    })()`);
    check(`20 layout ${vp}`, 'long answers, tables and sources stay within the panel', convo.wide.length === 0 && convo.bodyScroll <= 0, convo.wide.join(','));
    check(`20 layout ${vp}`, 'composer and header on screen', convo.composerBottom <= height && convo.headerTop >= 0, `${convo.composerBottom}/${height}`);
    check(`20 layout ${vp}`, 'no horizontal page scroll in conversation', convo.pageScroll <= 0, convo.pageScroll);
    await js(`${q('.body')}.scrollTop = ${q('.body')}.scrollHeight`);
    await js(`[...${ROOT}.querySelectorAll('.message-assistant')].at(-2).scrollIntoView({ block: 'start' })`);
    await shot(`${vp}-conversation`);
    if (phone) {
      // The on-screen keyboard takes the bottom of the screen; the composer must stay above it.
      await js(`${q('textarea')}.focus()`);
      await send('Emulation.setDeviceMetricsOverride', { width, height: Math.round(height * 0.55), deviceScaleFactor: 1, mobile: true });
      await sleep(250);
      const squeezed = await js(`Math.round(${q('.composer')}.getBoundingClientRect().bottom) <= innerHeight && ${q('.panel')}.getBoundingClientRect().height <= innerHeight + 1`);
      check(`20 layout ${vp}`, 'keyboard open (viewport shrinks): composer still visible', squeezed);
      await shot(`${vp}-keyboard`);
    }
  });
}

check('runtime', 'no uncaught errors in the page', consoleErrors.length === 0, consoleErrors.slice(0, 3).join(' | '));

const failed = results.filter((result) => !result.ok);
await writeFile(join(OUT, 'results.json'), JSON.stringify({ passed: results.length - failed.length, failed: failed.length, results }, null, 2));
process.stdout.write(`\n${results.length - failed.length} passed, ${failed.length} failed. Screenshots and results.json in ${OUT}\n`);

ws.close();
chrome.kill();
mock.kill();
process.exit(failed.length === 0 ? 0 : 1);
