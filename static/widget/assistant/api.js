import { readSse } from './sse.js';

/**
 * The widget's only connection to the backend: the three public endpoints that already exist.
 *
 *   GET  /v1/config        names, copy, colours, limits
 *   POST /v1/chat/stream   one question, answered as Server-Sent Events
 *   POST /v1/chat          the same answer in one response, when a site turns streaming off
 *
 * The request body is exactly `{ message, conversationId? }`. The backend rejects unknown fields
 * (`extra="forbid"`), and nothing about the host page - its URL, title or content - is ever sent.
 *
 * Both chat paths are presented to the caller as the same sequence of events (`start`, `tool`,
 * `delta`, `done`), so the conversation code has one shape to handle.
 */

/** @typedef {'network' | 'timeout' | 'http' | 'stream' | 'dropped' | 'aborted'} FailureKind */

export class ApiError extends Error {
  /**
   * @param {FailureKind} kind
   * @param {{ status?: number, code?: string, retryAfter?: number }} [details]
   */
  constructor(kind, details = {}) {
    super(`assistant request failed: ${kind}${details.status ? ` ${details.status}` : ''}`);
    this.name = 'ApiError';
    this.kind = kind;
    this.status = details.status;
    this.code = details.code;
    this.retryAfter = details.retryAfter;
  }
}

export const DEFAULT_TIMEOUTS = Object.freeze({
  /** Waiting for the response to begin. Retrieval happens after the headers, so this is short. */
  responseMs: 30_000,
  /** Silence inside an open stream. The server sends a keepalive every 15 s, so 45 s is three. */
  idleMs: 45_000,
  configMs: 10_000,
});

/**
 * @param {{
 *   backendUrl: string,
 *   fetchImpl?: typeof fetch,
 *   timeouts?: Partial<typeof DEFAULT_TIMEOUTS>,
 * }} options
 */
export function createApiClient(options) {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  const base = options.backendUrl.replace(/\/+$/u, '');
  const timeouts = { ...DEFAULT_TIMEOUTS, ...options.timeouts };

  return {
    /** @returns {Promise<any>} */
    async config() {
      const guard = deadline(undefined, timeouts.configMs);

      try {
        const response = await fetchImpl(`${base}/v1/config`, {
          headers: { accept: 'application/json' },
          signal: guard.signal,
        });

        if (!response.ok) throw await httpError(response);
        return await response.json();
      } finally {
        guard.clear();
      }
    },

    /**
     * Ask one question. Yields `{ type: 'start' | 'tool' | 'delta' | 'done', ... }`.
     * Throws `ApiError` for every failure, with `kind` saying which.
     *
     * @param {{ message: string, conversationId?: string, signal?: AbortSignal, streaming?: boolean }} input
     * @returns {AsyncGenerator<any>}
     */
    async *turn(input) {
      const guard = deadline(input.signal, timeouts.responseMs);
      const path = input.streaming === false ? '/v1/chat' : '/v1/chat/stream';

      try {
        let response;

        try {
          response = await fetchImpl(`${base}${path}`, {
            method: 'POST',
            headers: {
              accept: input.streaming === false ? 'application/json' : 'text/event-stream',
              'content-type': 'application/json',
            },
            body: JSON.stringify(requestBody(input)),
            signal: guard.signal,
          });
        } catch (error) {
          throw guard.explain(error, 'network');
        }

        if (!response.ok) throw await httpError(response);

        if (input.streaming === false) {
          const reply = await guard.run(() => response.json(), 'network');

          yield { type: 'start', conversationId: reply?.conversationId };
          yield { type: 'done', reply };
          return;
        }

        if (response.body === null) throw new ApiError('dropped');

        guard.restart(timeouts.idleMs);
        yield* events(response.body, guard, timeouts.idleMs);
      } finally {
        guard.clear();
      }
    },
  };
}

/**
 * Exactly the two fields the API accepts - nothing else, ever.
 *
 * @param {{ message: string, conversationId?: string }} input
 */
export function requestBody(input) {
  return {
    message: input.message,
    ...(typeof input.conversationId === 'string' ? { conversationId: input.conversationId } : {}),
  };
}

/**
 * @param {ReadableStream<Uint8Array>} body
 * @param {ReturnType<typeof deadline>} guard
 * @param {number} idleMs
 */
async function* events(body, guard, idleMs) {
  const stream = readSse(body, () => guard.restart(idleMs), guard.signal);
  let finished = false;

  for (;;) {
    let next;

    try {
      next = await stream.next();
    } catch (error) {
      throw guard.explain(error, 'dropped');
    }

    if (next.done) break;

    const { name, data } = next.value;

    if (name === 'error') {
      throw new ApiError('stream', { code: typeof data?.error?.code === 'string' ? data.error.code : undefined });
    }
    if (name === 'start') yield { type: 'start', conversationId: data?.conversationId };
    else if (name === 'tool') yield { type: 'tool', phase: data?.phase };
    else if (name === 'delta' && typeof data?.text === 'string') yield { type: 'delta', text: data.text };
    else if (name === 'done') {
      finished = true;
      yield { type: 'done', reply: data };
      return;
    }
  }

  // The connection closed without a `done` event: the answer is incomplete, whatever arrived. (If
  // the read was cancelled by a timeout or a stop, the error says so instead.)
  if (!finished) throw guard.explain(undefined, 'dropped');
}

/**
 * One AbortController that ends a request for any of three reasons - the caller cancelled, the
 * response did not begin in time, or an open stream went quiet - and remembers which, so the error
 * the caller sees says what actually happened.
 *
 * @param {AbortSignal | undefined} outer
 * @param {number} ms
 */
function deadline(outer, ms) {
  const controller = new AbortController();
  /** @type {'timeout' | 'aborted' | undefined} */
  let reason;
  /** @type {ReturnType<typeof setTimeout> | undefined} */
  let timer;

  const stop = (/** @type {'timeout' | 'aborted'} */ why) => {
    reason ??= why;
    controller.abort();
  };
  const onOuterAbort = () => stop('aborted');

  if (outer?.aborted) stop('aborted');
  outer?.addEventListener('abort', onOuterAbort, { once: true });

  const restart = (/** @type {number} */ after) => {
    clearTimeout(timer);
    timer = setTimeout(() => stop('timeout'), after);
  };

  restart(ms);

  return {
    signal: controller.signal,
    restart,
    clear() {
      clearTimeout(timer);
      outer?.removeEventListener('abort', onOuterAbort);
    },
    /**
     * @param {unknown} error
     * @param {FailureKind} otherwise
     */
    explain(error, otherwise) {
      if (error instanceof ApiError) return error;
      return new ApiError(reason ?? otherwise);
    },
    /**
     * @template T
     * @param {() => Promise<T>} work
     * @param {FailureKind} otherwise
     */
    async run(work, otherwise) {
      try {
        return await work();
      } catch (error) {
        throw this.explain(error, otherwise);
      }
    },
  };
}

/**
 * The backend's error envelope (`{ error: { code, message, requestId } }`) reduced to what the
 * widget may act on: the status, the stable `code`, and `Retry-After`. The message and requestId are
 * deliberately dropped - visitors are shown the widget's own wording, never backend text.
 *
 * @param {Response} response
 */
async function httpError(response) {
  let code;

  try {
    const body = await response.json();

    code = typeof body?.error?.code === 'string' ? body.error.code : undefined;
  } catch {
    code = undefined;
  }

  const retryAfter = Number.parseInt(response.headers.get('retry-after') ?? '', 10);

  return new ApiError('http', {
    status: response.status,
    code,
    retryAfter: Number.isFinite(retryAfter) && retryAfter >= 0 ? retryAfter : undefined,
  });
}
