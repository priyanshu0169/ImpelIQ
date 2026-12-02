/**
 * A small Markdown parser for assistant answers, producing plain data (no DOM, no HTML strings).
 *
 * render-markdown.js turns the result into DOM nodes with createElement and textContent only, so
 * model output can never become markup: `<script>` in an answer is the eight characters `<script>`.
 *
 * Supported, because the assistant's answers use them: headings, paragraphs (single newlines kept as
 * line breaks), bulleted and numbered lists with nesting, pipe tables, fenced code, block quotes,
 * horizontal rules; inline code, links, bare URLs, bold and italics (nestable, so `**[lumi'k](url)**`
 * renders as a bold link). Anything else is shown as the text it is.
 */

/**
 * @typedef {{ type: 'text', value: string } | { type: 'code', value: string } | { type: 'break' }
 *   | { type: 'link', href: string, children: Inline[] } | { type: 'strong', children: Inline[] }
 *   | { type: 'em', children: Inline[] }} Inline
 */

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/u;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/u;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/u;
const QUOTE = /^ {0,3}> ?(.*)$/u;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/u;
const TABLE_SEPARATOR = /^\s*\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)*\|?\s*$/u;
const MAX_DEPTH = 8;

/**
 * @param {string} source
 * @returns {any[]} blocks
 */
export function parseMarkdown(source) {
  const lines = String(source ?? '').replaceAll('\r\n', '\n').replaceAll('\r', '\n').split('\n');

  return parseBlocks(lines, 0);
}

/**
 * @param {string[]} lines
 * @param {number} depth
 */
function parseBlocks(lines, depth) {
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().length === 0) {
      i += 1;
      continue;
    }

    const fence = FENCE.exec(line);

    if (fence !== null) {
      const body = [];
      const marker = fence[1];

      i += 1;
      while (i < lines.length && !closesFence(lines[i], marker)) {
        body.push(lines[i]);
        i += 1;
      }
      i += 1;
      blocks.push({ type: 'code', language: fence[2], text: body.join('\n') });
      continue;
    }

    const heading = HEADING.exec(line);

    if (heading !== null) {
      blocks.push({ type: 'heading', level: heading[1].length, children: parseInline(heading[2]) });
      i += 1;
      continue;
    }

    if (RULE.test(line)) {
      blocks.push({ type: 'rule' });
      i += 1;
      continue;
    }

    if (depth < MAX_DEPTH && QUOTE.test(line)) {
      const quoted = [];

      while (i < lines.length && QUOTE.test(lines[i])) {
        quoted.push(/** @type {RegExpExecArray} */ (QUOTE.exec(lines[i]))[1]);
        i += 1;
      }
      blocks.push({ type: 'quote', blocks: parseBlocks(quoted, depth + 1) });
      continue;
    }

    if (isTableStart(lines, i)) {
      const table = parseTable(lines, i);

      blocks.push(table.block);
      i = table.next;
      continue;
    }

    if (ITEM.test(line)) {
      const list = parseList(lines, i, indentOf(line), depth);

      blocks.push(list.block);
      i = list.next;
      continue;
    }

    const paragraph = [];

    while (i < lines.length && lines[i].trim().length > 0 && (paragraph.length === 0 || !startsBlock(lines, i))) {
      paragraph.push(lines[i].trim());
      i += 1;
    }
    blocks.push({ type: 'paragraph', children: joinLines(paragraph) });
  }

  return blocks;
}

/**
 * @param {string[]} lines
 * @param {number} i
 */
function startsBlock(lines, i) {
  const line = lines[i];

  return (
    FENCE.test(line) || HEADING.test(line) || RULE.test(line) || QUOTE.test(line) || ITEM.test(line) || isTableStart(lines, i)
  );
}

/**
 * @param {string} line
 * @param {string} marker
 */
function closesFence(line, marker) {
  const trimmed = line.trim();

  return trimmed.startsWith(marker) && trimmed.replaceAll(marker[0], '').length === 0;
}

/** @param {string} line */
function indentOf(line) {
  return /^\s*/u.exec(line.replaceAll('\t', '    '))?.[0].length ?? 0;
}

/**
 * A list at one indentation level. Deeper items become a nested list inside the item above them;
 * shallower items end it. Lines indented under an item, or following it directly, continue it.
 *
 * @param {string[]} lines
 * @param {number} start
 * @param {number} indent
 * @param {number} depth
 * @returns {{ block: any, next: number }}
 */
function parseList(lines, start, indent, depth) {
  const first = /** @type {RegExpExecArray} */ (ITEM.exec(lines[start]));
  const ordered = /\d/u.test(first[2]);
  const items = [];
  let i = start;

  while (i < lines.length) {
    const line = lines[i];
    const item = ITEM.exec(line);
    const lineIndent = indentOf(line);

    if (item !== null && lineIndent <= indent + 1 && lineIndent >= indent) {
      if (/\d/u.test(item[2]) !== ordered) break;
      items.push({ lines: [item[3].trim()], blocks: [] });
      i += 1;
      continue;
    }

    if (items.length === 0 || lineIndent < indent) break;

    const current = items[items.length - 1];

    if (line.trim().length === 0) {
      const next = lines.slice(i + 1).findIndex((candidate) => candidate.trim().length > 0);
      const following = next === -1 ? undefined : lines[i + 1 + next];

      if (following !== undefined && (indentOf(following) > indent || (ITEM.test(following) && indentOf(following) >= indent))) {
        i += 1;
        continue;
      }
      break;
    }

    if (item !== null && lineIndent > indent + 1 && depth < MAX_DEPTH) {
      const nested = parseList(lines, i, lineIndent, depth + 1);

      current.blocks.push(nested.block);
      i = nested.next;
      continue;
    }

    if (lineIndent > indent || (!startsBlock(lines, i) && lines[i - 1]?.trim().length > 0)) {
      current.lines.push(line.trim());
      i += 1;
      continue;
    }

    break;
  }

  return {
    block: {
      type: 'list',
      ordered,
      start: ordered ? Number.parseInt(first[2], 10) : 1,
      items: items.map((entry) => ({ children: joinLines(entry.lines), blocks: entry.blocks })),
    },
    next: i,
  };
}

/**
 * @param {string[]} lines
 * @param {number} i
 */
function isTableStart(lines, i) {
  return (
    lines[i].includes('|') &&
    i + 1 < lines.length &&
    lines[i + 1].includes('-') &&
    TABLE_SEPARATOR.test(lines[i + 1]) &&
    (lines[i + 1].includes('|') || splitRow(lines[i]).length > 1)
  );
}

/**
 * @param {string[]} lines
 * @param {number} start
 */
function parseTable(lines, start) {
  const head = splitRow(lines[start]);
  const align = splitRow(lines[start + 1]).map((cell) => {
    const left = cell.startsWith(':');
    const right = cell.endsWith(':');

    if (left && right) return 'center';
    if (right) return 'right';
    return left ? 'left' : undefined;
  });
  const rows = [];
  let i = start + 2;

  while (i < lines.length && lines[i].trim().length > 0 && lines[i].includes('|')) {
    const cells = splitRow(lines[i]);

    rows.push(head.map((_, column) => parseInline(cells[column] ?? '')));
    i += 1;
  }

  return {
    block: {
      type: 'table',
      align: head.map((_, column) => align[column]),
      head: head.map((cell) => parseInline(cell)),
      rows,
    },
    next: i,
  };
}

/** @param {string} line */
function splitRow(line) {
  let text = line.trim();

  if (text.startsWith('|')) text = text.slice(1);
  if (text.endsWith('|') && !text.endsWith('\\|')) text = text.slice(0, -1);

  return text.split(/(?<!\\)\|/u).map((cell) => cell.trim().replaceAll('\\|', '|'));
}

/**
 * Lines of one paragraph or list item, with the line breaks kept.
 *
 * @param {string[]} lines
 * @returns {Inline[]}
 */
function joinLines(lines) {
  /** @type {Inline[]} */
  const children = [];

  lines.forEach((line, index) => {
    if (index > 0) children.push({ type: 'break' });
    children.push(...parseInline(line));
  });
  return children;
}

const INLINE = [
  { name: 'escape', expression: /\\([\\`*_{}[\]()#+\-.!|>~])/u },
  { name: 'code', expression: /(`+)([^`\n]|[^`\n][\s\S]*?[^`\n])\1(?!`)/u },
  {
    name: 'link',
    expression: /\[((?:[^[\]\n]|\[[^[\]\n]*\])+)\]\(\s*<?((?:[^()\s<>]|\([^()\s]*\))+)>?(?:\s+"[^"\n]*")?\s*\)/u,
  },
  { name: 'autolink', expression: /<((?:https?:\/\/|mailto:)[^\s<>]+)>/u },
  { name: 'url', expression: /\bhttps?:\/\/[^\s<>()[\]"']*[^\s<>()[\]"'.,;:!?*_]/u },
  { name: 'strong', expression: /\*\*(?=\S)([\s\S]*?\S)\*\*|__(?=\S)([\s\S]*?\S)__(?!\w)/u },
  { name: 'em', expression: /(?<![*\w])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![*\w])|(?<![_\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?![_\w])/u },
];

/**
 * @param {string} text
 * @param {{ inLink?: boolean, depth?: number }} [context]
 * @returns {Inline[]}
 */
export function parseInline(text, context = {}) {
  /** @type {Inline[]} */
  const out = [];
  const depth = context.depth ?? 0;
  let rest = text;

  while (rest.length > 0) {
    const match = depth >= MAX_DEPTH ? undefined : earliest(rest, context.inLink === true);

    if (match === undefined) {
      pushText(out, rest);
      break;
    }

    if (match.index > 0) pushText(out, rest.slice(0, match.index));
    out.push(...toInline(match, context, depth));
    rest = rest.slice(match.index + match.text.length);
  }

  return out;
}

/**
 * @param {string} text
 * @param {boolean} inLink
 */
function earliest(text, inLink) {
  let best;

  for (const { name, expression } of INLINE) {
    if (inLink && (name === 'link' || name === 'autolink' || name === 'url')) continue;

    const found = expression.exec(text);

    if (found === null || (best !== undefined && found.index >= best.index)) continue;
    best = { name, index: found.index, text: found[0], groups: found.slice(1) };
  }

  return best;
}

/**
 * @param {{ name: string, text: string, groups: (string | undefined)[] }} match
 * @param {{ inLink?: boolean }} context
 * @param {number} depth
 * @returns {Inline[]}
 */
function toInline(match, context, depth) {
  const [first, second] = match.groups;
  const inner = { ...context, depth: depth + 1 };

  switch (match.name) {
    case 'escape':
      return [{ type: 'text', value: first ?? '' }];
    case 'code':
      return [{ type: 'code', value: (second ?? '').trim() || (second ?? '') }];
    case 'link':
      return [{ type: 'link', href: second ?? '', children: parseInline(first ?? '', { ...inner, inLink: true }) }];
    case 'autolink':
      return [{ type: 'link', href: first ?? '', children: [{ type: 'text', value: (first ?? '').replace(/^mailto:/u, '') }] }];
    case 'url':
      return [{ type: 'link', href: match.text, children: [{ type: 'text', value: match.text }] }];
    case 'strong':
      return [{ type: 'strong', children: parseInline(first ?? second ?? '', inner) }];
    default:
      return [{ type: 'em', children: parseInline(first ?? second ?? '', inner) }];
  }
}

/**
 * @param {Inline[]} out
 * @param {string} value
 */
function pushText(out, value) {
  const last = out[out.length - 1];

  if (last?.type === 'text') last.value += value;
  else out.push({ type: 'text', value });
}

/**
 * The text a screen reader announcement or a clipboard copy should carry: the words, without
 * Markdown punctuation.
 *
 * @param {any[]} blocks
 * @returns {string}
 */
export function plainText(blocks) {
  /** @param {Inline[]} children */
  const inline = (children) =>
    children
      .map((node) => {
        if (node.type === 'text' || node.type === 'code') return node.value;
        if (node.type === 'break') return '\n';
        return inline(node.children);
      })
      .join('');

  /** @param {any} block @returns {string} */
  const block = (item) => {
    switch (item.type) {
      case 'heading':
      case 'paragraph':
        return inline(item.children);
      case 'code':
        return item.text;
      case 'quote':
        return item.blocks.map(block).join('\n\n');
      case 'rule':
        return '';
      case 'table':
        return [item.head, ...item.rows].map((row) => row.map(inline).join('\t')).join('\n');
      default:
        return item.items
          .map(
            (/** @type {any} */ entry, /** @type {number} */ index) =>
              `${item.ordered ? `${item.start + index}.` : '•'} ${inline(entry.children)}${entry.blocks.length > 0 ? `\n${entry.blocks.map(block).join('\n').replace(/^/gmu, '  ')}` : ''}`,
          )
          .join('\n');
    }
  };

  return blocks.map(block).filter((text) => text.length > 0).join('\n\n');
}
