/**
 * Unit tests for the assistant widget's logic - everything that does not need a DOM.
 * Run: node --test tests/widget/   (also run by tests/test_assistant_widget.py)
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { ApiError, createApiClient, requestBody } from '../../static/widget/assistant/api.js';
import { emptyConversation, normaliseSources, reduce } from '../../static/widget/assistant/conversation.js';
import { describeFailure } from '../../static/widget/assistant/failures.js';
import { parseInline, parseMarkdown, plainText } from '../../static/widget/assistant/markdown.js';
import { createSession } from '../../static/widget/assistant/session.js';
import { describeSource, safeHref } from '../../static/widget/assistant/sources.js';
import { parseBlock, readSse } from '../../static/widget/assistant/sse.js';
import { DISCOVERY, discoveryFor, followUpsFor } from '../../static/widget/assistant/suggestions.js';
import { contrast, inkFor, themeFor } from '../../static/widget/assistant/theme.js';
import { CONFIG, NO_ANSWER, SCENARIOS, fragments } from './fixtures.mjs';

const encoder = new TextEncoder();

/** A ReadableStream that delivers the given strings (or byte arrays) as separate chunks. */
function streamOf(chunks) {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(typeof chunk === 'string' ? encoder.encode(chunk) : chunk);
      controller.close();
    },
  });
}

function sse(script) {
  return script.filter((step) => step.event).map((step) => `event: ${step.event}\ndata: ${JSON.stringify(step.data)}\n\n`).join('');
}

/** A fetch stub answering each call from a queue, recording what was sent. */
function fakeFetch(...responses) {
  const calls = [];
  const impl = async (url, init) => {
    calls.push({ url, init, body: init?.body ? JSON.parse(init.body) : undefined });
    const next = responses.shift();
    if (next instanceof Error) throw next;
    return typeof next === 'function' ? next(init) : next;
  };
  return { impl, calls };
}

async function collect(iterable) {
  const out = [];
  for await (const item of iterable) out.push(item);
  return out;
}

/** Run a whole turn through the API client and the conversation reducer, as the element does. */
async function playTurn(script, options = {}) {
  const { impl } = fakeFetch(new Response(streamOf(options.chunks ?? [sse(script)]), { headers: { 'content-type': 'text/event-stream' } }));
  const api = createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl });
  let state = reduce(emptyConversation(), { type: 'ask', id: 'a1', question: 'q', at: '2026-11-16T10:00:00Z' });
  let error;

  try {
    for await (const event of api.turn({ message: 'q' })) {
      if (event.type === 'delta') state = reduce(state, { type: 'delta', id: 'a1', text: event.text });
      if (event.type === 'start') state = reduce(state, { type: 'phase', id: 'a1', phase: 'received' });
      if (event.type === 'tool') state = reduce(state, { type: 'phase', id: 'a1', phase: event.phase === 'finished' ? 'preparing' : 'searching' });
      if (event.type === 'done') state = reduce(state, { type: 'done', id: 'a1', reply: event.reply });
    }
  } catch (caught) {
    error = caught;
    state = reduce(state, { type: 'failed', id: 'a1', failure: describeFailure(caught, { accepted: true }) });
  }

  return { state, answer: state.messages[1], error };
}

describe('SSE parsing', () => {
  it('parses named events and ignores keepalive comments', () => {
    assert.equal(parseBlock(': keepalive'), undefined);
    assert.deepEqual(parseBlock('event: delta\ndata: {"text":"hi"}'), { name: 'delta', data: { text: 'hi' } });
    assert.equal(parseBlock('event: delta\ndata: {broken'), undefined);
  });

  it('reassembles events split across network chunks, including a split multi-byte character', async () => {
    const whole = encoder.encode('event: delta\ndata: {"text":"Ångström 360°"}\n\n: keepalive\n\nevent: done\ndata: {"answer":"x"}\n\n');
    const chunks = [whole.slice(0, 7), whole.slice(7, 31), whole.slice(31, 33), whole.slice(33)];
    const events = await collect(readSse(streamOf(chunks)));

    assert.deepEqual(events, [
      { name: 'delta', data: { text: 'Ångström 360°' } },
      { name: 'done', data: { answer: 'x' } },
    ]);
  });

  it('accepts CRLF line endings', async () => {
    const events = await collect(readSse(streamOf(['event: delta\r\ndata: {"text":"a"}\r\n\r\n'])));
    assert.deepEqual(events, [{ name: 'delta', data: { text: 'a' } }]);
  });
});

describe('API client', () => {
  it('sends exactly { message, conversationId } and nothing about the host page', async () => {
    const { impl, calls } = fakeFetch(new Response(streamOf([sse(SCENARIOS.services)])));
    const api = createApiClient({ backendUrl: 'http://api.test/', fetchImpl: impl });

    await collect(api.turn({ message: 'Hello', conversationId: 'c_123' }));

    assert.equal(calls[0].url, 'http://api.test/v1/chat/stream');
    assert.deepEqual(calls[0].body, { message: 'Hello', conversationId: 'c_123' });
    assert.deepEqual(requestBody({ message: 'x' }), { message: 'x' });
    assert.equal(calls[0].init.credentials, undefined, 'no cookies are sent');
  });

  it('turns the stream into start, tool, delta and done events', async () => {
    const { impl } = fakeFetch(new Response(streamOf([sse(SCENARIOS.services)])));
    const events = await collect(createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl }).turn({ message: 'x' }));

    assert.equal(events[0].type, 'start');
    assert.equal(events[0].conversationId, 'c_fixture');
    assert.deepEqual(events.slice(1, 3).map((event) => event.phase), ['started', 'finished']);
    assert.equal(events.at(-1).type, 'done');
  });

  it('uses POST /v1/chat when the site turns streaming off, with the same events', async () => {
    const reply = { conversationId: 'c_1', messageId: 'm_1', answer: 'Hi', sources: [], finishReason: 'stop' };
    const { impl, calls } = fakeFetch(Response.json(reply));
    const events = await collect(createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl }).turn({ message: 'x', streaming: false }));

    assert.equal(calls[0].url, 'http://api.test/v1/chat');
    assert.deepEqual(events, [{ type: 'start', conversationId: 'c_1' }, { type: 'done', reply }]);
  });

  it('reports an HTTP failure by status and code only, with Retry-After', async () => {
    const { impl } = fakeFetch(Response.json(SCENARIOS['Rate limited'].body, { status: 429, headers: { 'retry-after': '7' } }));

    await assert.rejects(collect(createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl }).turn({ message: 'x' })), (error) => {
      assert.ok(error instanceof ApiError);
      assert.deepEqual([error.kind, error.status, error.code, error.retryAfter], ['http', 429, 'RATE_LIMITED', 7]);
      assert.doesNotMatch(error.message, /slow down|req-429/u, 'backend wording and request ids are dropped');
      return true;
    });
  });

  it('reports an `error` event as a stream failure', async () => {
    const { error } = await playTurn(SCENARIOS['Stream fails']);
    assert.equal(error.kind, 'stream');
    assert.equal(error.code, 'UPSTREAM_FAILURE');
  });

  it('reports a stream that ends without `done` as dropped', async () => {
    const script = SCENARIOS.services.filter((step) => step.event !== 'done');
    const { error } = await playTurn(script);
    assert.equal(error.kind, 'dropped');
  });

  it('times out when the response does not begin', async () => {
    const never = (init) => new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))));
    const { impl } = fakeFetch(never);
    const api = createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl, timeouts: { responseMs: 30 } });

    await assert.rejects(collect(api.turn({ message: 'x' })), (error) => error.kind === 'timeout');
  });

  it('times out when an open stream goes silent', async () => {
    const body = new ReadableStream({ start: (controller) => controller.enqueue(encoder.encode(sse(SCENARIOS['Never answers']))) });
    const { impl } = fakeFetch(new Response(body));
    const api = createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl, timeouts: { idleMs: 40 } });

    await assert.rejects(collect(api.turn({ message: 'x' })), (error) => error.kind === 'timeout');
  });

  it('tells a visitor-initiated stop apart from a timeout', async () => {
    const never = (init) => new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))));
    const { impl } = fakeFetch(never);
    const controller = new AbortController();
    const pending = collect(createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl }).turn({ message: 'x', signal: controller.signal }));

    controller.abort();
    await assert.rejects(pending, (error) => error.kind === 'aborted');
  });

  it('reports a refused connection as a network failure', async () => {
    const { impl } = fakeFetch(new TypeError('Failed to fetch'));
    await assert.rejects(collect(createApiClient({ backendUrl: 'http://api.test', fetchImpl: impl }).turn({ message: 'x' })), (error) => error.kind === 'network');
  });
});

describe('streaming into the conversation', () => {
  it('shows a streamed answer exactly once, equal to the completed answer', async () => {
    const { answer } = await playTurn(SCENARIOS.services);
    const done = SCENARIOS.services.at(-1).data;

    assert.equal(answer.status, 'complete');
    assert.equal(answer.text, done.answer);
    assert.equal(answer.sources.length, done.sources.length);
  });

  it('keeps every fragment when chunks split events at arbitrary bytes', async () => {
    const bytes = encoder.encode(sse(SCENARIOS.services));
    const chunks = [];
    for (let index = 0; index < bytes.length; index += 13) chunks.push(bytes.slice(index, index + 13));
    const { answer } = await playTurn(SCENARIOS.services, { chunks });

    assert.equal(answer.text, SCENARIOS.services.at(-1).data.answer);
  });

  it('replaces streamed text with the completed answer when they disagree', async () => {
    const { answer } = await playTurn(SCENARIOS['Corrected answer']);
    assert.equal(answer.text, 'The corrected, authoritative answer.');
  });

  it('shows the completed answer when no deltas arrived at all', async () => {
    const { answer } = await playTurn(SCENARIOS['Silent model']);
    assert.equal(answer.text, NO_ANSWER);
    assert.deepEqual(answer.sources, []);
  });

  it('keeps the partial text of an interrupted stream, labelled as interrupted', async () => {
    const { answer } = await playTurn(SCENARIOS['Stream fails']);
    assert.equal(answer.status, 'interrupted');
    assert.equal(answer.text, 'Acme Learning offers several services');
    assert.equal(answer.failure.retry, true);
    assert.doesNotMatch(JSON.stringify(answer.failure), /10\.0\.0\.12|req-123|exploded/u);
  });

  it('ignores events for an answer that is already complete', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'q', at: 't' });
    state = reduce(state, { type: 'done', id: 'a', reply: { answer: 'Final', sources: [] } });
    const after = reduce(reduce(state, { type: 'delta', id: 'a', text: 'late' }), { type: 'failed', id: 'a', failure: {} });

    assert.equal(after, state);
  });
});

describe('conversation state', () => {
  it('retries in the same slot, so the question is not repeated', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q', at: 't' });
    state = reduce(state, { type: 'delta', id: 'a', text: 'part' });
    state = reduce(state, { type: 'failed', id: 'a', failure: { retry: true } });
    state = reduce(state, { type: 'retry', id: 'a', at: 't2' });

    assert.equal(state.messages.length, 2);
    assert.equal(state.messages.filter((message) => message.role === 'user').length, 1);
    assert.deepEqual([state.messages[1].status, state.messages[1].text], ['pending', '']);
  });

  it('withdraws a question that never reached the assistant', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q1', at: 't' });
    state = reduce(state, { type: 'done', id: 'a', reply: { answer: 'A1', sources: [] } });
    state = reduce(state, { type: 'ask', id: 'b', question: 'Q2', at: 't' });
    state = reduce(state, { type: 'withdraw', id: 'b' });

    assert.deepEqual(state.messages.map((message) => message.text), ['Q1', 'A1']);
  });

  it('records only the stages the backend reported, in order', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q', at: 't' });

    assert.deepEqual(state.messages[1].steps, ['sending']);
    for (const phase of ['received', 'searching', 'searching', 'preparing']) state = reduce(state, { type: 'phase', id: 'a', phase });
    assert.deepEqual(state.messages[1].steps, ['sending', 'received', 'searching', 'preparing']);
    assert.equal(state.messages[1].phase, 'preparing');
  });

  it('a small-talk reply (start, then words) never shows a search', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Hello there', at: 't' });

    state = reduce(state, { type: 'phase', id: 'a', phase: 'received' });
    state = reduce(state, { type: 'delta', id: 'a', text: 'Hello!' });
    assert.ok(!state.messages[1].steps.includes('searching'));
    assert.equal(state.messages[1].status, 'streaming');
  });

  it('a retry starts its stages again', () => {
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q', at: 't' });

    state = reduce(state, { type: 'phase', id: 'a', phase: 'searching' });
    state = reduce(state, { type: 'failed', id: 'a', failure: { retry: true } });
    state = reduce(state, { type: 'retry', id: 'a', at: 't2' });
    assert.deepEqual(state.messages[1].steps, ['sending']);
  });

  it('starts empty after reset', () => {
    const state = reduce(reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q', at: 't' }), { type: 'reset' });
    assert.deepEqual(state.messages, []);
  });

  it('keeps sources as returned, de-duplicated, without inventing anything', () => {
    assert.deepEqual(
      normaliseSources([
        { title: 'A', url: 'https://acme-learning.example/a/' },
        { title: 'A again', url: 'https://acme-learning.example/a/' },
        { title: ' ' },
        { title: 'No link' },
        'junk',
      ]),
      [{ title: 'A', url: 'https://acme-learning.example/a/' }, { title: 'No link' }],
    );
  });
});

describe('failure messages', () => {
  const visitorFacing = (failure) => `${failure.title} ${failure.message}`;

  it('rate limiting gives the wait and restores the draft', () => {
    const failure = describeFailure(new ApiError('http', { status: 429, code: 'RATE_LIMITED', retryAfter: 7 }));
    assert.match(failure.message, /7 seconds/u);
    assert.equal(failure.restoreDraft, true);
  });

  it('a timeout and a dropped stream offer a retry', () => {
    assert.equal(describeFailure(new ApiError('timeout')).retry, true);
    assert.equal(describeFailure(new ApiError('dropped')).retry, true);
  });

  it('a stream error uses the site’s own fallback copy', () => {
    assert.equal(describeFailure(new ApiError('stream', { code: 'UPSTREAM_FAILURE' }), { fallbackMessage: CONFIG.fallbackMessage }).message, CONFIG.fallbackMessage);
  });

  it('never shows status codes, codes or exception text', () => {
    for (const error of [
      new ApiError('http', { status: 500, code: 'INTERNAL_ERROR' }),
      new ApiError('http', { status: 503, code: 'SERVICE_UNAVAILABLE' }),
      new ApiError('stream', { code: 'UPSTREAM_FAILURE' }),
      new Error('Traceback (most recent call last): ConnectionRefusedError 127.0.0.1:3100'),
    ]) {
      assert.doesNotMatch(visitorFacing(describeFailure(error)), /\b5\d\d\b|INTERNAL|UPSTREAM|SERVICE_|Traceback|127\.0\.0\.1/u);
    }
  });
});

describe('Markdown parsing', () => {
  it('parses headings, nested lists, tables and code', () => {
    const blocks = parseMarkdown(SCENARIOS['Show me a table'].at(-1).data.answer);

    assert.deepEqual(blocks.map((block) => block.type), ['heading', 'table', 'list', 'code']);
    assert.equal(blocks[1].head.length, 3);
    assert.deepEqual(blocks[1].align, ['left', undefined, 'right']);
    assert.equal(blocks[1].rows.length, 3);
    assert.equal(blocks[2].ordered, true);
    assert.equal(blocks[2].items[1].blocks[0].type, 'list');
    assert.equal(blocks[2].items[1].blocks[0].items.length, 2);
  });

  it('starts a list directly after a paragraph line, as the assistant writes them', () => {
    const blocks = parseMarkdown('Our services:\n- AI\n- Cloud');
    assert.deepEqual(blocks.map((block) => block.type), ['paragraph', 'list']);
  });

  it('keeps numbering of an ordered list that does not start at 1', () => {
    assert.equal(parseMarkdown('3. third\n4. fourth')[0].start, 3);
  });

  it('nests a link inside bold text', () => {
    const [strong] = parseInline("**[lumi'k](https://acme-learning.example/lumik/)**");
    assert.equal(strong.type, 'strong');
    assert.equal(strong.children[0].type, 'link');
    assert.equal(strong.children[0].href, 'https://acme-learning.example/lumik/');
  });

  it('links bare URLs without swallowing trailing punctuation', () => {
    const nodes = parseInline('See https://acme-learning.example/contact/.');
    assert.equal(nodes[1].href, 'https://acme-learning.example/contact/');
    assert.equal(nodes[2].value, '.');
  });

  it('treats HTML as text: the parser has no HTML node type at all', () => {
    const json = JSON.stringify(parseMarkdown(SCENARIOS['Unsafe output'].at(-1).data.answer));
    const types = new Set([...json.matchAll(/"type":"(\w+)"/gu)].map((match) => match[1]));

    assert.ok([...types].every((type) => ['paragraph', 'text', 'link', 'break'].includes(type)), [...types].join());
    assert.match(json, /<script>/u);
  });

  it('produces plain text for announcements and copying', () => {
    assert.equal(plainText(parseMarkdown('## Title\n\n- **A** item\n- [B](https://x.test)')), 'Title\n\n• A item\n• B');
  });
});

describe('sources and links', () => {
  it('only http(s), mailto and tel links are clickable', () => {
    assert.equal(safeHref('javascript:alert(1)'), undefined);
    assert.equal(safeHref('data:text/html,x'), undefined);
    assert.equal(safeHref('JaVaScRiPt:alert(1)'), undefined);
    assert.equal(safeHref('https://acme-learning.example/'), 'https://acme-learning.example/');
    assert.equal(safeHref('mailto:info@example.com'), 'mailto:info@example.com');
    assert.equal(safeHref('/contact/', 'https://acme-learning.example/'), 'https://acme-learning.example/contact/');
  });

  it('labels a citation from its own URL, and never invents one', () => {
    assert.deepEqual(describeSource({ title: 'A study', url: 'https://acme-learning.example/casestudy/x-y/' }, CONFIG.supportUrl), {
      title: 'A study',
      href: 'https://acme-learning.example/casestudy/x-y/',
      address: 'acme-learning.example › casestudy › x-y',
      label: 'Case study',
    });
    assert.equal(describeSource({ title: 'Elsewhere', url: 'https://example.com/blog/x' }, CONFIG.supportUrl).label, undefined);
    // Section labels are for the configured site's own pages only; with no site configured, none.
    assert.equal(describeSource({ title: 'A study', url: 'https://acme-learning.example/casestudy/x/' }).label, undefined);
    assert.equal(describeSource({ title: 'Other site', url: 'https://shop.example.org/blog/post' }, 'https://example.org/help').label, 'Blog');
    assert.deepEqual(describeSource({ title: 'No URL' }), { title: 'No URL', href: undefined, address: undefined, label: undefined });
    assert.equal(describeSource({ title: 'Bad', url: 'javascript:alert(1)' }).href, undefined);
  });
});

describe('suggestions', () => {
  it('offers six discovery actions, each sent as a normal question', () => {
    const named = discoveryFor(CONFIG.companyName);

    assert.equal(named.length, 6);
    assert.deepEqual(
      named.map((action) => action.title),
      ['Explore solutions and services', 'Discover industry expertise', 'Explore case studies', 'Browse insights and resources', 'Learn about Acme Learning', 'Talk to an expert'],
    );
    assert.equal(named[0].question, 'What solutions and services does Acme Learning offer?');
    for (const action of named) assert.match(action.question, /\?|\.$/u);
  });

  it('names no company unless one is configured', () => {
    assert.equal(DISCOVERY.length, 6);
    for (const action of DISCOVERY) {
      assert.doesNotMatch(`${action.title} ${action.description} ${action.question}`, /acme-learning|\{company\}/iu);
      assert.match(action.question, /\?|\.$/u);
    }
    assert.equal(discoveryFor('Acme')[4].title, 'Learn about Acme');
    assert.ok(followUpsFor({ question: 'Hello there', sources: [] }).includes('How can I talk to an expert?'));
  });

  it('follow-ups skip the topic just asked about and anything already asked', () => {
    const followUps = followUpsFor({ question: 'Can you show me some case studies?', sources: [{ title: 'x' }] }, ['Can you explain this in more detail?']);

    assert.equal(followUps.length, 3);
    assert.ok(!followUps.includes('Show me relevant case studies.'));
    assert.ok(!followUps.includes('Can you explain this in more detail?'));
  });

  it('an answer without sources leads back into the site instead of asking for more detail', () => {
    const followUps = followUpsFor({ question: 'Hello there', sources: [] }, [], CONFIG.companyName);
    assert.ok(!followUps.includes('Can you explain this in more detail?'));
    assert.ok(followUps.includes('How can I talk to an expert at Acme Learning?'));
  });
});

describe('theme', () => {
  it('keeps a low-contrast accent for decoration and derives a readable ink for text', () => {
    // The configured example accent is dark enough already; use an orange that is not.
    const theme = Object.fromEntries(themeFor({ ...CONFIG.branding, accentColor: '#E87500' }));

    assert.equal(theme['--ia-accent'], '#e87500');
    assert.ok(contrast('#e87500', '#ffffff') < 4.5, 'the raw accent is not text-safe');
    assert.ok(contrast(theme['--ia-accent-ink'], '#ffffff') >= 4.5);
    assert.ok(contrast(theme['--ia-on-primary'], theme['--ia-primary']) >= 4.5);
  });

  it('refuses colour values that are not plain hex', () => {
    assert.deepEqual(themeFor({ primaryColor: '#fff;} * { display:none', accentColor: 'red', surfaceColor: 'url(x)' }), []);
  });

  it('lightens the ink on a dark surface', () => {
    assert.ok(contrast(inkFor('#e87500', '#111111'), '#111111') >= 4.5);
  });
});

describe('session persistence', () => {
  function memoryStorage() {
    const data = new Map();
    return { getItem: (key) => data.get(key) ?? null, setItem: (key, value) => data.set(key, value), removeItem: (key) => data.delete(key), data };
  }

  it('restores finished messages and the conversation id, drops unfinished ones', () => {
    const storage = memoryStorage();
    const session = createSession({ storage });
    let state = reduce(emptyConversation(), { type: 'ask', id: 'a', question: 'Q', at: 't' });
    state = reduce(state, { type: 'done', id: 'a', reply: { answer: 'A', sources: [{ title: 'S', url: 'https://acme-learning.example/' }] } });
    state = reduce(state, { type: 'ask', id: 'b', question: 'Pending', at: 't' });

    session.save({ conversationId: 'c_1', messages: state.messages });
    const restored = session.load();

    assert.equal(restored.conversationId, 'c_1');
    assert.deepEqual(restored.messages.map((message) => message.text), ['Q', 'A', 'Pending']);
    assert.equal(restored.messages[2].role, 'user', 'the unanswered question is kept, its pending answer is not');
  });

  it('ignores tampered or malformed storage', () => {
    const storage = memoryStorage();
    storage.setItem('impelsys-assistant:v1', JSON.stringify({ conversationId: '../../etc', messages: [{ role: 'assistant', status: 'pending', id: 'x', text: 'y' }, { role: 'system', id: 'z', text: 'evil' }] }));
    assert.deepEqual(createSession({ storage }).load(), { conversationId: undefined, messages: [] });
    storage.setItem('impelsys-assistant:v1', '{not json');
    assert.deepEqual(createSession({ storage }).load(), { conversationId: undefined, messages: [] });
  });

  it('works with no storage at all', () => {
    const session = createSession({ storage: undefined });
    session.save({ conversationId: 'c', messages: [] });
    assert.deepEqual(session.load(), { conversationId: undefined, messages: [] });
  });
});

describe('fixtures', () => {
  it('fragments rejoin to the original text', () => {
    assert.equal(fragments('Ångström and more text').join(''), 'Ångström and more text');
  });
});
