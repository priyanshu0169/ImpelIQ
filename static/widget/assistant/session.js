/**
 * What the widget keeps between page loads, in the visitor's own browser, for this tab only.
 *
 * - The conversation id, so a question asked on the next page continues the same conversation
 *   (exactly as the existing widget does). It is never shown to the visitor.
 * - The finished messages, so moving to another page of the site does not blank the conversation
 *   while the backend still remembers it.
 *
 * sessionStorage, not localStorage: it is cleared when the tab closes, and nothing here is sent
 * anywhere. "New conversation" clears it. If storage is unavailable (private modes, blocked site
 * data), nothing is persisted and everything still works within the page.
 */

const KEY = 'impelsys-assistant:v1';
const CONVERSATION_ID = /^[A-Za-z0-9_-]{1,64}$/u;
const KEEP = 40;
const MAX_TEXT = 20_000;

/**
 * @param {{ storage?: Storage | undefined, key?: string }} [options]
 */
export function createSession(options = {}) {
  const storage = 'storage' in options ? options.storage : safeStorage();
  const key = options.key ?? KEY;

  return {
    /** @returns {{ conversationId: string | undefined, messages: any[] }} */
    load() {
      try {
        const raw = storage?.getItem(key);
        const saved = raw ? JSON.parse(raw) : undefined;

        return {
          conversationId:
            typeof saved?.conversationId === 'string' && CONVERSATION_ID.test(saved.conversationId)
              ? saved.conversationId
              : undefined,
          messages: Array.isArray(saved?.messages) ? saved.messages.map(restore).filter(Boolean) : [],
        };
      } catch {
        return { conversationId: undefined, messages: [] };
      }
    },

    /**
     * @param {{ conversationId: string | undefined, messages: any[] }} state
     */
    save(state) {
      try {
        const messages = state.messages.filter(settled).slice(-KEEP).map(keep);

        storage?.setItem(key, JSON.stringify({ conversationId: state.conversationId, messages }));
      } catch {
        // Quota or a blocked store: the conversation simply is not restored on the next page.
      }
    },

    clear() {
      try {
        storage?.removeItem(key);
      } catch {
        // Nothing to clear.
      }
    },
  };
}

/** Only finished turns are kept; a half-streamed answer is not something to restore. */
function settled(/** @type {any} */ message) {
  return message.role === 'user' || ['complete', 'interrupted', 'stopped'].includes(message.status);
}

/** @param {any} message */
function keep(message) {
  if (message.role === 'user') return { id: message.id, role: 'user', text: message.text, at: message.at };
  return {
    id: message.id,
    role: 'assistant',
    question: message.question,
    status: message.status,
    text: message.text,
    sources: message.sources,
    finishReason: message.finishReason,
    at: message.at,
  };
}

/**
 * Re-validated on the way in: storage is shared with every script on the host page.
 *
 * @param {any} message
 */
function restore(message) {
  const text = typeof message?.text === 'string' ? message.text.slice(0, MAX_TEXT) : undefined;
  const id = typeof message?.id === 'string' && /^[\w-]{1,80}$/u.test(message.id) ? message.id : undefined;
  const at = typeof message?.at === 'string' ? message.at : undefined;

  if (text === undefined || id === undefined) return undefined;
  if (message.role === 'user') return { id, role: 'user', text, at };
  if (message.role !== 'assistant' || !['complete', 'interrupted', 'stopped'].includes(message.status)) return undefined;

  return {
    id,
    role: 'assistant',
    question: typeof message.question === 'string' ? message.question : '',
    status: message.status,
    phase: undefined,
    text,
    sources: Array.isArray(message.sources)
      ? message.sources
          .filter((/** @type {any} */ source) => typeof source?.title === 'string')
          .map((/** @type {any} */ source) => (typeof source.url === 'string' ? { title: source.title, url: source.url } : { title: source.title }))
      : [],
    finishReason: typeof message.finishReason === 'string' ? message.finishReason : undefined,
    failure: undefined,
    at,
    rev: 0,
  };
}

function safeStorage() {
  try {
    const storage = globalThis.sessionStorage;

    storage.getItem(KEY);
    return storage;
  } catch {
    return undefined;
  }
}
