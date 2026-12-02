/**
 * Deterministic backend responses for the assistant widget's tests.
 *
 * Shapes follow the real API exactly (src/shopsage/api/app.py and rag/assistant.py):
 *   SSE events  start {conversationId, messageId} | tool {name, phase} | delta {text}
 *               | done {conversationId, messageId, answer, sources, finishReason} | error {error: {...}}
 * tests/test_assistant_widget.py checks CONFIG against the real GET /v1/config and the `done`
 * payloads against AssistantReply.to_wire(), so these fixtures cannot drift from the backend.
 *
 * No fixture is produced by, or calls, a model. The answers are written by hand.
 */

/** GET /v1/config as the real server returns it for config/site-profile.json. */
export const CONFIG = Object.freeze({
  assistantName: 'Acme Assistant',
  companyName: 'Acme Learning',
  locale: 'en-US',
  welcomeMessage: "Hi! I'm Acme Assistant. Ask me about our services, industries, case studies, or careers.",
  fallbackMessage: 'Sorry, something went wrong on my end. Please try again in a moment.',
  quickReplies: ['What services do you offer?', 'Which industries do you work with?', 'Show me a case study', 'How do I contact your team?'],
  branding: {
    primaryColor: '#1F2937',
    accentColor: '#2563EB',
    surfaceColor: '#ffffff',
    position: 'bottom-right',
    launcherLabel: 'Ask Acme',
  },
  limits: { maxUserMessageLength: 2000 },
  features: { streaming: true },
  supportUrl: 'https://www.acme-learning.example/contact/',
});

export const NO_ANSWER =
  "I couldn't find that in the information available to me. Our team can help with it directly through our [contact page](https://www.acme-learning.example/contact/).";

const SOURCES = [
  { title: 'Certified, Governed AI Services for Enterprise AI Adoption', url: 'https://acme-learning.example/services/artificial-intelligence/' },
  { title: 'Transforming Content into High-Value Digital Assets', url: 'https://acme-learning.example/services/content-services/' },
  { title: 'Build an Intelligent Enterprise with Data and AI Analytics', url: 'https://acme-learning.example/services/data-analytics/' },
  { title: 'Forecast: 100% Uptime, Zero Compromise, 360° Cloud Observability', url: 'https://acme-learning.example/services/cloud-services/' },
  { title: 'Learner-Centric Courseware Designed to Empower and Inspire', url: 'https://acme-learning.example/services/learning-services/' },
];

const SERVICES_ANSWER = [
  'Acme Learning offers services across several areas:',
  '',
  '- **[Artificial intelligence](https://acme-learning.example/services/artificial-intelligence/)** - certified, governed AI services for enterprise adoption.',
  '- **[Content services](https://acme-learning.example/services/content-services/)** - turning content into high-value digital assets.',
  '- **[Data analytics](https://acme-learning.example/services/data-analytics/)** - data and AI analytics.',
  '- **[Cloud services](https://acme-learning.example/services/cloud-services/)** - cloud observability and uptime.',
  '',
  'Would you like more detail on any of these?',
].join('\n');

const TABLE_ANSWER = [
  '## Services at a glance',
  '',
  '| Area | What it covers | Page |',
  '| :--- | --- | ---: |',
  '| AI | Governed, certified AI adoption | [AI services](https://acme-learning.example/services/artificial-intelligence/) |',
  '| Content | Digital content transformation and accessibility work across large back catalogues | [Content services](https://acme-learning.example/services/content-services/) |',
  '| Learning | Courseware | [Learning services](https://acme-learning.example/services/learning-services/) |',
  '',
  '1. First, an ordered step',
  '2. A second step with `inline code`',
  '   - a nested bullet',
  '   - another nested bullet',
  '3. A third step',
  '',
  '```',
  'const example = "a very long line of code that must scroll sideways inside its own box rather than widen the panel";',
  '```',
].join('\n');

const LONG_ANSWER = Array.from(
  { length: 14 },
  (_, index) =>
    `Paragraph ${index + 1}. Acme Learning works with publishers, education providers and healthcare organisations on content, learning and technology programmes. This paragraph is deliberately long so that the answer is taller than any phone screen and the transcript has to scroll.`,
).join('\n\n');

const UNSAFE_ANSWER = [
  'Here is <script>window.__pwned = true</script> some text.',
  '',
  '<img src=x onerror="window.__pwned = true">',
  '',
  '[click me](javascript:window.__pwned=true) and [data link](data:text/html,<b>x</b>) and [safe](https://acme-learning.example/).',
  '',
  '<a href="https://evil.example" onclick="window.__pwned=true">raw anchor</a>',
].join('\n');

/**
 * Split text into deltas the way a model streams: short, uneven fragments that break words.
 *
 * @param {string} text
 */
export function fragments(text) {
  const parts = [];
  let index = 0;
  let size = 3;

  while (index < text.length) {
    parts.push(text.slice(index, index + size));
    index += size;
    size = size === 3 ? 7 : size === 7 ? 5 : 3;
  }
  return parts;
}

/**
 * @param {string} answer
 * @param {object[]} sources
 * @param {{ finishReason?: string, deltas?: string[], delayMs?: number, searchMs?: number }} [options]
 */
function streamed(answer, sources, options = {}) {
  const deltas = options.deltas ?? fragments(answer);

  return [
    { event: 'start', data: { conversationId: 'c_fixture', messageId: 'm_fixture' } },
    { event: 'tool', data: { name: 'searchKnowledge', phase: 'started' }, delayMs: 20 },
    { event: 'tool', data: { name: 'searchKnowledge', phase: 'finished' }, delayMs: options.searchMs ?? 250 },
    ...deltas.map((text) => ({ event: 'delta', data: { text }, delayMs: options.delayMs ?? 8 })),
    {
      event: 'done',
      delayMs: 20,
      data: { conversationId: 'c_fixture', messageId: 'm_fixture', answer, sources, finishReason: options.finishReason ?? 'stop' },
    },
  ];
}

/**
 * Scenario by question. The mock server answers each question with its script; anything not listed
 * gets `services`.
 */
export const SCENARIOS = Object.freeze({
  services: streamed(SERVICES_ANSWER, SOURCES),
  'What solutions and services does Acme Learning offer?': streamed(SERVICES_ANSWER, SOURCES),
  'Show me a table': streamed(TABLE_ANSWER, SOURCES.slice(0, 2)),
  'Give me a long answer': streamed(LONG_ANSWER, SOURCES.slice(0, 1), { delayMs: 1 }),
  'Hello there': streamed('Hello! How can I help you with Acme Learning today?', []),
  'Something unknown': streamed(NO_ANSWER, []),
  'Unsafe output': streamed(UNSAFE_ANSWER, [{ title: 'Bad <b>source</b>', url: 'javascript:alert(1)' }, { title: 'Untitled link' }]),
  'Slow answer': streamed(SERVICES_ANSWER, SOURCES, { searchMs: 1500, delayMs: 60 }),
  // Deltas that disagree with the final answer: the `done` text must win, shown once.
  'Corrected answer': streamed('The corrected, authoritative answer.', SOURCES.slice(0, 1), { deltas: ['The corr', 'ected, auth', 'ected, authoritative', ' answer.'] }),
  // A model that wrote no prose: zero deltas, the text arrives only in `done`.
  'Silent model': streamed(NO_ANSWER, [], { deltas: [] }),
  'Empty answer': streamed('', [], { deltas: [] }),
  'Cut short': streamed('This answer stops because it reached the length limit', SOURCES.slice(0, 1), { finishReason: 'length' }),
  'Stream fails': [
    { event: 'start', data: { conversationId: 'c_fixture', messageId: 'm_fail' } },
    { event: 'tool', data: { name: 'searchKnowledge', phase: 'started' } },
    { event: 'tool', data: { name: 'searchKnowledge', phase: 'finished' }, delayMs: 50 },
    { event: 'delta', data: { text: 'Acme Learning offers ' }, delayMs: 20 },
    { event: 'delta', data: { text: 'several services' }, delayMs: 20 },
    { event: 'error', data: { error: { code: 'UPSTREAM_FAILURE', message: 'gateway exploded at 10.0.0.12', requestId: 'req-123' } }, delayMs: 20 },
  ],
  'Fails before text': [
    { event: 'start', data: { conversationId: 'c_fixture', messageId: 'm_fail' } },
    { event: 'error', data: { error: { code: 'INTERNAL_ERROR', message: 'Traceback (most recent call last)', requestId: 'req-9' } }, delayMs: 20 },
  ],
  'Connection drops': [
    { event: 'start', data: { conversationId: 'c_fixture', messageId: 'm_drop' } },
    { event: 'delta', data: { text: 'Partial words before the drop' }, delayMs: 30 },
    { destroy: true, delayMs: 30 },
  ],
  'Never answers': [{ event: 'start', data: { conversationId: 'c_fixture', messageId: 'm_hang' } }, { hang: true }],
  'Rate limited': { status: 429, headers: { 'retry-after': '7' }, body: { error: { code: 'RATE_LIMITED', message: 'Too many requests; please slow down', requestId: 'req-429' } } },
  'Service busy': { status: 503, body: { error: { code: 'SERVICE_UNAVAILABLE', message: 'Too many concurrent streams', requestId: 'req-503' } } },
  'Server error': { status: 500, body: { error: { code: 'INTERNAL_ERROR', message: 'Internal server error', requestId: 'req-500' } } },
  // Fails the first time, succeeds on retry (the mock counts attempts per question).
  'Flaky question': { firstAttempt: 'Stream fails', then: 'services' },
});
