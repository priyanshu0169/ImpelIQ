/**
 * Server-Sent Events, read from a fetch() body.
 *
 * The backend (`POST /v1/chat/stream`) writes `event: <name>` and `data: <json>` blocks separated by
 * a blank line, plus `: keepalive` comments every 15 seconds. EventSource cannot POST, so the stream
 * is read by hand.
 *
 * Bytes are decoded with a streaming TextDecoder, so a multi-byte character split across two network
 * chunks is joined rather than turned into a replacement character, and a block split across chunks
 * is buffered until its terminating blank line arrives - which is what keeps streamed text from being
 * lost or duplicated at chunk boundaries.
 *
 * Aborting `signal` cancels the read even if the body itself never errors, so a timeout always ends
 * the stream rather than leaving a read pending forever.
 *
 * @param {ReadableStream<Uint8Array>} body
 * @param {() => void} [onActivity] called for every chunk received, keepalives included
 * @param {AbortSignal} [signal]
 * @returns {AsyncGenerator<{ name: string, data: any }>}
 */
export async function* readSse(body, onActivity, signal) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const cancel = () => {
    reader.cancel().catch(() => undefined);
  };
  let buffered = '';

  signal?.addEventListener('abort', cancel, { once: true });

  try {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    for (;;) {
      const { done, value } = await reader.read();

      if (done) break;
      onActivity?.();
      buffered += decoder.decode(value, { stream: true }).replaceAll('\r\n', '\n');

      const blocks = buffered.split('\n\n');

      buffered = blocks.pop() ?? '';
      for (const block of blocks) {
        const event = parseBlock(block);

        if (event !== undefined) yield event;
      }
    }

    buffered += decoder.decode();
    const last = parseBlock(buffered);

    if (last !== undefined) yield last;
  } finally {
    signal?.removeEventListener('abort', cancel);
    reader.releaseLock();
  }
}

/**
 * One SSE block to `{ name, data }`, or undefined for a comment, a nameless block or bad JSON.
 *
 * @param {string} block
 * @returns {{ name: string, data: any } | undefined}
 */
export function parseBlock(block) {
  let name;
  const data = [];

  for (const line of block.split('\n')) {
    if (line.startsWith(':')) continue;
    if (line.startsWith('event:')) name = line.slice(6).trim();
    else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /u, ''));
  }

  if (name === undefined || name.length === 0 || data.length === 0) return undefined;

  try {
    return { name, data: JSON.parse(data.join('\n')) };
  } catch {
    return undefined;
  }
}
