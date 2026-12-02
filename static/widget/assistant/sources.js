/**
 * How a citation is displayed, derived only from what the backend returned (`{ title, url? }`).
 *
 * The card shows the title, the address it links to, and - for pages on the site's own domain (the
 * host of the configured `supportUrl`, passed in as `base`) - the content type that the address
 * itself names (`/casestudy/...` is a case study). That label is read from the URL only; nothing is
 * guessed from the title or the answer, and no excerpt, date or relationship is invented. No
 * company or domain is hardcoded here.
 */

const SECTIONS = Object.freeze([
  ['casestudy', 'Case study'],
  ['casestudies', 'Case studies'],
  ['blog', 'Blog'],
  ['news', 'News'],
  ['newsroom', 'News'],
  ['webinar', 'Webinar'],
  ['webinars', 'Webinars'],
  ['whitepaper', 'White paper'],
  ['event', 'Event'],
  ['events', 'Events'],
  ['services', 'Services'],
  ['industries', 'Industries'],
  ['about-us', 'Company'],
  ['careers', 'Careers'],
  ['jobs', 'Careers'],
  ['contact', 'Contact'],
]);

/**
 * @param {{ title: string, url?: string }} source
 * @param {string} [base] the site's own address: resolves a relative URL, and names the site's domain
 * @returns {{ title: string, href: string | undefined, address: string | undefined, label: string | undefined }}
 */
export function describeSource(source, base) {
  const href = safeHref(source.url, base);

  if (href === undefined) return { title: source.title, href: undefined, address: undefined, label: undefined };

  const url = new URL(href);
  const host = url.hostname.replace(/^www\./u, '');
  const segments = url.pathname.split('/').filter((segment) => segment.length > 0);
  const site = siteHost(base);
  const label =
    site !== undefined && (host === site || host.endsWith(`.${site}`))
      ? SECTIONS.find(([segment]) => segment === segments[0]?.toLowerCase())?.[1]
      : undefined;
  const path = segments.length === 0 ? '' : ` › ${segments.map(decodeSegment).join(' › ')}`;

  return { title: source.title, href, address: `${host}${path}`, label };
}

/**
 * Only http(s), mailto and tel links are ever made clickable. `javascript:`, `data:` and anything
 * unparseable render as plain text.
 *
 * @param {unknown} value
 * @param {string} [base]
 * @returns {string | undefined}
 */
export function safeHref(value, base) {
  if (typeof value !== 'string' || value.trim().length === 0) return undefined;

  try {
    const url = new URL(value.trim(), base);

    return ['http:', 'https:', 'mailto:', 'tel:'].includes(url.protocol) ? url.href : undefined;
  } catch {
    return undefined;
  }
}

/**
 * The site's own domain, from its configured address (without `www.`).
 *
 * @param {string | undefined} base
 * @returns {string | undefined}
 */
function siteHost(base) {
  const href = safeHref(base);

  if (href === undefined || !/^https?:/u.test(href)) return undefined;
  return new URL(href).hostname.replace(/^www\./u, '');
}

/** @param {string} segment */
function decodeSegment(segment) {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}
