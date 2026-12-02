import { parseMarkdown } from './markdown.js';
import { safeHref } from './sources.js';

/**
 * Parsed Markdown (markdown.js) to DOM, using createElement and textContent only.
 *
 * There is no innerHTML anywhere in this widget. Model output therefore cannot create elements,
 * attributes or event handlers: the only elements that can appear are the ones built here, and the
 * only attribute taken from the answer is a link's href, which must be http(s), mailto or tel.
 *
 * Answer headings start at h3 - the panel's own title is the h2 - so a screen reader's heading list
 * stays in order.
 *
 * @param {string} markdown
 * @param {{ base?: string }} [options]
 * @returns {DocumentFragment}
 */
export function renderMarkdown(markdown, options = {}) {
  const fragment = document.createDocumentFragment();

  for (const block of parseMarkdown(markdown)) fragment.append(renderBlock(block, options));
  return fragment;
}

/**
 * @param {any} block
 * @param {{ base?: string }} options
 * @returns {Node}
 */
function renderBlock(block, options) {
  switch (block.type) {
    case 'heading': {
      const heading = document.createElement(block.level <= 2 ? 'h3' : block.level === 3 ? 'h4' : 'h5');

      heading.append(renderInline(block.children, options));
      return heading;
    }
    case 'paragraph': {
      const paragraph = document.createElement('p');

      paragraph.append(renderInline(block.children, options));
      return paragraph;
    }
    case 'list':
      return renderList(block, options);
    case 'table':
      return renderTable(block, options);
    case 'code': {
      const pre = document.createElement('pre');
      const code = document.createElement('code');

      code.textContent = block.text;
      pre.append(code);
      // Focusable so a keyboard user can scroll a long line sideways.
      pre.tabIndex = 0;
      pre.setAttribute('aria-label', block.language ? `${block.language} code` : 'Code');
      return pre;
    }
    case 'quote': {
      const quote = document.createElement('blockquote');

      for (const child of block.blocks) quote.append(renderBlock(child, options));
      return quote;
    }
    default:
      return document.createElement('hr');
  }
}

/**
 * @param {any} block
 * @param {{ base?: string }} options
 */
function renderList(block, options) {
  const list = document.createElement(block.ordered ? 'ol' : 'ul');

  if (block.ordered && block.start !== 1) list.setAttribute('start', String(block.start));

  for (const entry of block.items) {
    const item = document.createElement('li');

    item.append(renderInline(entry.children, options));
    for (const child of entry.blocks) item.append(renderBlock(child, options));
    list.append(item);
  }

  return list;
}

/**
 * Tables scroll sideways inside their own focusable region, so a wide table never widens the panel
 * (or the page) on a phone.
 *
 * @param {any} block
 * @param {{ base?: string }} options
 */
function renderTable(block, options) {
  const wrapper = document.createElement('div');
  const table = document.createElement('table');
  const head = document.createElement('thead');
  const headRow = document.createElement('tr');
  const body = document.createElement('tbody');

  wrapper.className = 'table-scroll';
  wrapper.tabIndex = 0;
  wrapper.setAttribute('role', 'region');
  wrapper.setAttribute('aria-label', 'Table');

  block.head.forEach((/** @type {any[]} */ cell, /** @type {number} */ column) => {
    const th = document.createElement('th');

    th.scope = 'col';
    if (block.align[column]) th.style.textAlign = block.align[column];
    th.append(renderInline(cell, options));
    headRow.append(th);
  });

  for (const row of block.rows) {
    const tr = document.createElement('tr');

    row.forEach((/** @type {any[]} */ cell, /** @type {number} */ column) => {
      const td = document.createElement('td');

      if (block.align[column]) td.style.textAlign = block.align[column];
      td.append(renderInline(cell, options));
      tr.append(td);
    });
    body.append(tr);
  }

  head.append(headRow);
  table.append(head, body);
  wrapper.append(table);
  return wrapper;
}

/**
 * @param {any[]} nodes
 * @param {{ base?: string }} options
 * @returns {DocumentFragment}
 */
function renderInline(nodes, options) {
  const fragment = document.createDocumentFragment();

  for (const node of nodes) {
    switch (node.type) {
      case 'text':
        fragment.append(document.createTextNode(node.value));
        break;
      case 'break':
        fragment.append(document.createElement('br'));
        break;
      case 'code': {
        const code = document.createElement('code');

        code.textContent = node.value;
        fragment.append(code);
        break;
      }
      case 'strong':
      case 'em': {
        const element = document.createElement(node.type);

        element.append(renderInline(node.children, options));
        fragment.append(element);
        break;
      }
      default:
        fragment.append(renderLink(node, options));
    }
  }

  return fragment;
}

/**
 * @param {any} node
 * @param {{ base?: string }} options
 */
function renderLink(node, options) {
  const href = safeHref(node.href, options.base);
  const label = renderInline(node.children, options);

  if (href === undefined) return label;

  const anchor = document.createElement('a');

  anchor.href = href;
  if (/^https?:/u.test(href)) {
    anchor.target = '_blank';
    anchor.rel = 'noopener noreferrer';
  }
  anchor.append(label);
  return anchor;
}
