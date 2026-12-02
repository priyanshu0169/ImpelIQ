/**
 * Line icons, drawn for this widget on a 24px grid. Decorative: every one is aria-hidden, and the
 * control it sits in carries the accessible name.
 */

const PATHS = Object.freeze({
  chat: ['M20 11.5a7.5 7.5 0 0 1-7.5 7.5H8l-4 3 1.2-4.4A7.5 7.5 0 1 1 20 11.5Z'],
  plus: ['M12 5v14', 'M5 12h14'],
  compose: ['M4 20h4l10.5-10.5a2.1 2.1 0 0 0-3-3L5 17v3Z', 'M13.5 7.5l3 3'],
  mail: ['M4 6h16v12H4z', 'm4 7 8 6 8-6'],
  close: ['M6 6l12 12', 'M18 6 6 18'],
  send: ['M12 19V5', 'm6 11 6-6 6 6'],
  stop: ['M8 8h8v8H8z'],
  copy: ['M9 9h10v10H9z', 'M5 15V5h10'],
  check: ['m5 12.5 4.5 4.5L19 7.5'],
  chevron: ['m6 9 6 6 6-6'],
  external: ['M14 5h5v5', 'M19 5l-8 8', 'M17 14v5H5V7h5'],
  down: ['M12 5v14', 'm6 13 6 6 6-6'],
  retry: ['M4 12a8 8 0 1 0 2.4-5.7', 'M4 4v5h5'],
  alert: ['M12 8v5', 'M12 16.5v.01', 'M10.3 4.2 2.8 17.5A2 2 0 0 0 4.5 20.5h15a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0Z'],
  layers: ['m12 4 8 4-8 4-8-4 8-4Z', 'm4 12 8 4 8-4', 'm4 16 8 4 8-4'],
  building: ['M5 20V5h9v15', 'M14 9h5v11', 'M3 20h18', 'M8 8h3', 'M8 12h3', 'M8 16h3'],
  award: ['M12 3a5 5 0 1 1 0 10 5 5 0 0 1 0-10Z', 'm8.5 12-1.5 9 5-3 5 3-1.5-9'],
  book: ['M4 5h6a2 2 0 0 1 2 2v13a2 2 0 0 0-2-2H4Z', 'M20 5h-6a2 2 0 0 0-2 2v13a2 2 0 0 1 2-2h6Z'],
  info: ['M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18Z', 'M12 11v5', 'M12 7.5v.01'],
  people: ['M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7Z', 'M3 20a6 6 0 0 1 12 0', 'M16 4.5a3.5 3.5 0 0 1 0 6.5', 'M18 14.5a6 6 0 0 1 3 5.5'],
  arrow: ['M5 12h14', 'm13 6 6 6-6 6'],
});

/**
 * @param {keyof typeof PATHS} name
 * @param {number} [size]
 * @returns {SVGSVGElement}
 */
export function icon(name, size = 18) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');

  for (const [attribute, value] of Object.entries({
    width: String(size),
    height: String(size),
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    'stroke-width': '1.8',
    'stroke-linecap': 'round',
    'stroke-linejoin': 'round',
    'aria-hidden': 'true',
    focusable: 'false',
  })) {
    svg.setAttribute(attribute, value);
  }

  for (const d of PATHS[name] ?? []) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');

    path.setAttribute('d', d);
    svg.append(path);
  }

  return svg;
}
