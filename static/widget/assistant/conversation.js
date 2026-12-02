/**
 * The conversation as plain data, changed only through `reduce`.
 *
 * Kept free of the DOM so the rules that matter most - the completed answer replaces the streamed
 * text, nothing is shown twice, a retry re-uses the question rather than repeating it - are tested
 * directly rather than through a browser.
 *
 * A user message:      { id, role: 'user', text, at }
 * An assistant answer: { id, role: 'assistant', question, status, phase, text, sources,
 *                        finishReason, failure, at, rev }
 *
 * status: 'pending'     waiting for the first words (see `phase`)
 *         'streaming'   words are arriving
 *         'complete'    the backend's `done` answer is in place
 *         'interrupted' some words arrived, then the stream failed - the partial text is kept and
 *                       labelled, because it was really said
 *         'stopped'     the visitor stopped it
 *         'failed'      nothing arrived
 * phase:  while pending or streaming, the latest stage the backend has actually reported:
 *         'sending'   the request is on its way (nothing heard yet)
 *         'received'  the backend accepted it (`start`)
 *         'searching' the knowledge base is being searched (`tool` started)
 *         'preparing' the search finished and the answer is being prepared (`tool` finished)
 *         'writing'   words are arriving (`delta`)
 * steps:  every stage reached so far, in order - so the view can show what has really happened,
 *         and nothing that has not (a small-talk reply never searches, so never shows a search)
 *
 * `rev` increases on every change, so the view re-renders only the answer that changed.
 */

/** @typedef {{ messages: any[] }} State */

/** @returns {State} */
export function emptyConversation() {
  return { messages: [] };
}

/**
 * @param {State} state
 * @param {any} action
 * @returns {State}
 */
export function reduce(state, action) {
  switch (action.type) {
    case 'ask':
      return {
        messages: [
          ...state.messages,
          { id: `${action.id}-q`, role: 'user', text: action.question, at: action.at },
          {
            id: action.id,
            role: 'assistant',
            question: action.question,
            status: 'pending',
            phase: 'sending',
            steps: ['sending'],
            text: '',
            sources: [],
            finishReason: undefined,
            failure: undefined,
            at: action.at,
            rev: 0,
          },
        ],
      };

    case 'phase':
      return update(state, action.id, (answer) =>
        isOpen(answer) && answer.phase !== action.phase
          ? { phase: action.phase, steps: (answer.steps ?? []).includes(action.phase) ? answer.steps : [...(answer.steps ?? []), action.phase] }
          : undefined,
      );

    case 'delta':
      return update(state, action.id, (answer) =>
        isOpen(answer) && action.text.length > 0
          ? { status: 'streaming', phase: 'writing', text: answer.text + action.text }
          : undefined,
      );

    case 'done':
      return update(state, action.id, (answer) => (isOpen(answer) ? completed(action.reply, answer, action.at) : undefined));

    case 'failed':
      return update(state, action.id, (answer) =>
        isOpen(answer)
          ? {
              status: answer.text.length > 0 ? 'interrupted' : 'failed',
              phase: undefined,
              failure: action.failure,
            }
          : undefined,
      );

    case 'stopped':
      return update(state, action.id, (answer) =>
        isOpen(answer) ? { status: answer.text.length > 0 ? 'stopped' : 'failed', phase: undefined, failure: answer.text.length > 0 ? undefined : action.failure } : undefined,
      );

    case 'retry':
      // The same answer slot is re-used: the visitor's question stays where it is, once.
      return update(state, action.id, (answer) =>
        answer.status === 'failed' || answer.status === 'interrupted' || answer.status === 'stopped'
          ? { status: 'pending', phase: 'sending', steps: ['sending'], text: '', sources: [], failure: undefined, finishReason: undefined, at: action.at }
          : undefined,
      );

    case 'withdraw':
      // The question never reached the assistant: remove it, and its empty answer, entirely.
      return {
        messages: state.messages.filter((message) => message.id !== action.id && message.id !== `${action.id}-q`),
      };

    case 'reset':
      return emptyConversation();

    default:
      return state;
  }
}

/**
 * The backend's `done` payload is the answer of record. Whatever the deltas said, this replaces it:
 * a model that produced no prose sends zero deltas and the no-answer text arrives only here, and a
 * stream that repeated or dropped a fragment is corrected here.
 *
 * @param {any} reply
 * @param {any} answer
 * @param {string} at
 */
function completed(reply, answer, at) {
  const text = typeof reply?.answer === 'string' ? reply.answer : answer.text;

  return {
    status: 'complete',
    phase: undefined,
    text,
    sources: normaliseSources(reply?.sources),
    finishReason: typeof reply?.finishReason === 'string' ? reply.finishReason : undefined,
    at: at ?? answer.at,
  };
}

/**
 * Citations exactly as the backend returned them - title and, when present, URL - de-duplicated by
 * URL. Nothing is added: no invented excerpt, date or relationship.
 *
 * @param {unknown} sources
 * @returns {{ title: string, url?: string }[]}
 */
export function normaliseSources(sources) {
  if (!Array.isArray(sources)) return [];

  const seen = new Set();
  /** @type {{ title: string, url?: string }[]} */
  const usable = [];

  for (const source of sources) {
    const title = typeof source?.title === 'string' ? source.title.trim() : '';
    const url = typeof source?.url === 'string' && source.url.trim().length > 0 ? source.url.trim() : undefined;
    const key = url ?? title;

    if (title.length === 0 || seen.has(key)) continue;
    seen.add(key);
    usable.push(url === undefined ? { title } : { title, url });
  }

  return usable;
}

/** @param {any} answer */
export function isOpen(answer) {
  return answer?.role === 'assistant' && (answer.status === 'pending' || answer.status === 'streaming');
}

/**
 * @param {State} state
 * @param {string} id
 * @param {(answer: any) => object | undefined} change
 * @returns {State}
 */
function update(state, id, change) {
  const index = state.messages.findIndex((message) => message.id === id);

  if (index === -1) return state;

  const patch = change(state.messages[index]);

  if (patch === undefined) return state;

  const messages = state.messages.slice();

  messages[index] = { ...messages[index], ...patch, rev: (messages[index].rev ?? 0) + 1 };
  return { messages };
}
