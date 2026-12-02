/**
 * What to tell a visitor when a question fails, and what the widget may safely do next.
 *
 * Every message here is the widget's own wording. Backend error messages, request ids, status codes,
 * hostnames and stack traces never reach the visitor (they are in the server log under the request
 * id, which is where they belong).
 *
 *   retry        - offer "Try again". Only when re-sending cannot double-apply anything: the backend
 *                  stores a turn only after the full answer is generated, so a failed or interrupted
 *                  turn left nothing behind.
 *   restoreDraft - the question never reached the assistant (it was refused or never sent), so it is
 *                  taken out of the conversation and put back in the composer for the visitor to send
 *                  again or edit.
 */

/**
 * @typedef {{ kind: string, title: string, message: string, retry: boolean, restoreDraft: boolean }} Failure
 */

/**
 * @param {any} error an ApiError (see api.js), or anything else thrown
 * @param {{ accepted?: boolean, fallbackMessage?: unknown }} [context]
 * @returns {Failure}
 */
export function describeFailure(error, context = {}) {
  const fallback =
    typeof context.fallbackMessage === 'string' && context.fallbackMessage.trim().length > 0
      ? context.fallbackMessage
      : 'Sorry, something went wrong on our side. Please try again in a moment.';
  const kind = typeof error?.kind === 'string' ? error.kind : 'unknown';

  if (kind === 'network') {
    return {
      kind: 'offline',
      title: 'Connection problem',
      message: 'We couldn’t reach the assistant. Check your connection and try again.',
      retry: false,
      restoreDraft: true,
    };
  }

  if (kind === 'timeout') {
    return {
      kind: 'timeout',
      title: 'No response',
      message: 'The assistant took too long to respond. Please try again.',
      retry: true,
      restoreDraft: false,
    };
  }

  if (kind === 'dropped') {
    return {
      kind: 'interrupted',
      title: 'Answer interrupted',
      message: 'The connection was interrupted before the answer finished.',
      retry: true,
      restoreDraft: false,
    };
  }

  if (kind === 'http') return httpFailure(error, fallback);

  return {
    kind: 'failed',
    title: 'Something went wrong',
    message: fallback,
    retry: true,
    restoreDraft: false,
  };
}

/**
 * @param {any} error
 * @param {string} fallback
 * @returns {Failure}
 */
function httpFailure(error, fallback) {
  const status = Number(error?.status);

  if (status === 429) {
    const wait = Number(error?.retryAfter);
    const when =
      Number.isFinite(wait) && wait > 0
        ? `in ${Math.ceil(wait)} second${Math.ceil(wait) === 1 ? '' : 's'}`
        : 'in a moment';

    return {
      kind: 'rate-limited',
      title: 'Too many questions',
      message: `You’re sending questions faster than we can answer. Please try again ${when}.`,
      retry: false,
      restoreDraft: true,
    };
  }

  if (status === 503 || status === 502 || status === 504) {
    return {
      kind: 'unavailable',
      title: 'Assistant unavailable',
      message: 'The assistant is busy or temporarily unavailable. Please try again in a moment.',
      retry: false,
      restoreDraft: true,
    };
  }

  if (status === 400 || status === 413 || status === 422) {
    return {
      kind: 'rejected',
      title: 'Message not sent',
      message: 'That message couldn’t be sent. Please shorten or rephrase it and try again.',
      retry: false,
      restoreDraft: true,
    };
  }

  return {
    kind: 'failed',
    title: 'Something went wrong',
    message: fallback,
    retry: true,
    restoreDraft: false,
  };
}
