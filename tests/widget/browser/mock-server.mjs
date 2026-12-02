/**
 * A stand-in for the ShopSage API, for browser tests of the assistant widget. No model, no
 * embeddings, no network beyond localhost: every answer is a fixture from ../fixtures.mjs.
 *
 * Serves:
 *   /                          a neutral host page (host.html) that loads the widget
 *   /widget/assistant/*        the real widget files from static/widget/assistant
 *   GET  /v1/config            the fixture config
 *   POST /v1/chat/stream       the scenario for the question asked (SSE)
 *   POST /v1/chat              the same scenario, buffered
 *   GET  /__requests           every chat request body received (for assertions)
 *   POST /__reset              forget recorded requests and attempt counts
 *
 * Like the real API, a request body with any field other than `message` and `conversationId` is
 * rejected with 400 - so a widget that sent page context would fail these tests.
 *
 * usage: node mock-server.mjs [port] [host-page.html]
 *   host-page.html  optional page to serve at / instead of host.html (e.g. a local review page)
 */
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { CONFIG, SCENARIOS } from '../fixtures.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const widgetRoot = resolve(here, '../../../static/widget/assistant');
const PORT = Number(process.argv[2] ?? 4310);
const HOST_PAGE = process.argv[3] === undefined ? join(here, 'host.html') : resolve(process.argv[3]);
const TYPES = { '.js': 'text/javascript; charset=utf-8', '.html': 'text/html; charset=utf-8' };

/** @type {any[]} */
let requests = [];
/** @type {Map<string, number>} */
let attempts = new Map();
let configMode = 'normal';

const server = createServer(async (request, response) => {
  const url = new URL(request.url ?? '/', `http://127.0.0.1:${PORT}`);

  try {
    if (url.pathname === '/' || url.pathname === '/host.html') return await file(response, HOST_PAGE);
    if (url.pathname.startsWith('/widget/assistant/')) {
      const target = normalize(join(widgetRoot, url.pathname.slice('/widget/assistant/'.length)));

      if (!target.startsWith(widgetRoot)) return json(response, 404, {});
      return await file(response, target);
    }
    if (url.pathname === '/__requests') return json(response, 200, requests);
    if (url.pathname === '/__reset') {
      requests = [];
      attempts = new Map();
      configMode = url.searchParams.get('config') ?? 'normal';
      return json(response, 200, { ok: true });
    }
    if (url.pathname === '/v1/config') {
      if (configMode === 'down') return json(response, 503, { error: { code: 'SERVICE_UNAVAILABLE', message: 'down' } });
      const config = configMode === 'buffered' ? { ...CONFIG, features: { streaming: false } } : CONFIG;
      return json(response, 200, config, { 'cache-control': 'no-store' });
    }
    if ((url.pathname === '/v1/chat/stream' || url.pathname === '/v1/chat') && request.method === 'POST') {
      return await chat(request, response, url.pathname === '/v1/chat/stream');
    }
    return json(response, 404, { error: { code: 'NOT_FOUND', message: 'Not found' } });
  } catch (error) {
    if (!response.headersSent) json(response, 500, { error: { code: 'INTERNAL_ERROR', message: String(error) } });
  }
});

/**
 * @param {import('node:http').IncomingMessage} request
 * @param {import('node:http').ServerResponse} response
 * @param {boolean} streaming
 */
async function chat(request, response, streaming) {
  let body = '';

  for await (const chunk of request) body += chunk;

  let parsed;

  try {
    parsed = JSON.parse(body);
  } catch {
    return json(response, 400, { error: { code: 'VALIDATION_FAILED', message: 'bad json' } });
  }

  requests.push({ path: request.url, body: parsed });

  const extra = Object.keys(parsed).filter((key) => key !== 'message' && key !== 'conversationId');

  if (extra.length > 0) return json(response, 400, { error: { code: 'VALIDATION_FAILED', message: `${extra[0]}: Extra inputs are not permitted` } });

  const attempt = (attempts.get(parsed.message) ?? 0) + 1;

  attempts.set(parsed.message, attempt);

  /** @type {any} */
  let scenario = SCENARIOS[parsed.message] ?? SCENARIOS.services;

  if (scenario.firstAttempt !== undefined) scenario = SCENARIOS[attempt === 1 ? scenario.firstAttempt : scenario.then];

  if (!Array.isArray(scenario)) {
    return json(response, scenario.status, scenario.body, scenario.headers ?? {});
  }

  if (!streaming) {
    const done = scenario.find((step) => step.event === 'done');

    await sleep(300);
    if (done === undefined) return json(response, 500, { error: { code: 'INTERNAL_ERROR', message: 'Internal server error' } });
    return json(response, 200, done.data);
  }

  response.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-cache' });
  response.flushHeaders();

  for (const step of scenario) {
    if (step.delayMs) await sleep(step.delayMs);
    if (response.destroyed) return;
    if (step.hang) return; // never write again; the widget's idle timeout has to end it
    if (step.destroy) {
      response.socket?.destroy();
      return;
    }
    response.write(`event: ${step.event}\ndata: ${JSON.stringify(step.data)}\n\n`);
  }
  response.end();
}

/**
 * @param {import('node:http').ServerResponse} response
 * @param {string} path
 */
async function file(response, path) {
  try {
    const content = await readFile(path);

    response.writeHead(200, { 'content-type': TYPES[/** @type {'.js'} */ (extname(path))] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    response.end(content);
  } catch {
    json(response, 404, { error: { code: 'NOT_FOUND', message: 'Not found' } });
  }
}

/**
 * @param {import('node:http').ServerResponse} response
 * @param {number} status
 * @param {unknown} body
 * @param {Record<string, string>} [headers]
 */
function json(response, status, body, headers = {}) {
  response.writeHead(status, { 'content-type': 'application/json', ...headers });
  response.end(JSON.stringify(body));
}

/** @param {number} ms */
function sleep(ms) {
  return new Promise((done) => setTimeout(done, ms));
}

server.listen(PORT, '127.0.0.1', () => process.stdout.write(`mock ShopSage API on http://127.0.0.1:${PORT}\n`));
