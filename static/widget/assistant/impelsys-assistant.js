import { ImpelsysAssistant } from './element.js';

/**
 * Entry point for the Acme Learning visitor assistant.
 *
 * Add to any page of the site:
 *
 *   <script type="module" src="https://<assistant-host>/widget/assistant/impelsys-assistant.js"></script>
 *
 * The assistant mounts itself and talks to the backend it was loaded from. Optional data attributes
 * on the script tag: `data-backend-url` (a different API origin), `data-open` (start open),
 * `data-response-timeout` / `data-idle-timeout` (milliseconds; see element.js), and `data-manual`
 * (define the element but do not mount it - place <impelsys-assistant> yourself).
 *
 * Plain ES modules with no build step and no dependencies. A module script is fetched with CORS,
 * so the site's origin must be in the backend's CORS_ALLOWED_ORIGINS - which it already has to be
 * for the chat requests themselves.
 */

const TAG = 'impelsys-assistant';
const scriptOrigin = new URL(import.meta.url).origin;

ImpelsysAssistant.defaultBackend = scriptOrigin;

if (globalThis.customElements !== undefined && customElements.get(TAG) === undefined) {
  customElements.define(TAG, ImpelsysAssistant);
}

mount();

function mount() {
  const script = [...document.querySelectorAll('script[type="module"][src]')].find(
    (candidate) => /** @type {HTMLScriptElement} */ (candidate).src === import.meta.url,
  );

  if (!(script instanceof HTMLScriptElement) || script.dataset.manual !== undefined) return;
  if (document.querySelector(TAG) !== null) return;

  const element = document.createElement(TAG);

  element.setAttribute('backend-url', script.dataset.backendUrl ?? scriptOrigin);
  if (script.dataset.open !== undefined) element.setAttribute('open', '');
  if (script.dataset.responseTimeout !== undefined) element.setAttribute('response-timeout', script.dataset.responseTimeout);
  if (script.dataset.idleTimeout !== undefined) element.setAttribute('idle-timeout', script.dataset.idleTimeout);

  const place = () => document.body.append(element);

  if (document.body === null) document.addEventListener('DOMContentLoaded', place, { once: true });
  else place();
}
