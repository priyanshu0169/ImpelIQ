/**
 * The site's brand colours (from `GET /v1/config` -> branding) as CSS custom properties, adjusted
 * only where needed to keep text readable.
 *
 * A mid-tone accent such as orange (#E87500) is 3.0:1 against white: fine for a focus ring, an icon or a
 * border (WCAG's 3:1 for non-text), not for body-size text (4.5:1). So the accent is used as given
 * for decoration, and links and accent-coloured text use `--ia-accent-ink`, the same hue darkened
 * to 5.2:1 on the surface - enough margin to stay above 4.5:1 on the lightly tinted backgrounds
 * (source labels, hovered cards) as well. Text on the primary colour is white or near-black,
 * whichever reads better.
 *
 * Only `#rgb`/`#rrggbb` values are accepted. Anything else - including a value that could close the
 * rule and inject CSS - is ignored and the built-in default stays.
 */

const HEX = /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/iu;

/**
 * @param {any} branding
 * @returns {[string, string][]} custom property declarations
 */
export function themeFor(branding) {
  const primary = colour(branding?.primaryColor);
  const accent = colour(branding?.accentColor);
  const surface = colour(branding?.surfaceColor);
  const ground = surface ?? '#ffffff';
  /** @type {[string, string][]} */
  const declarations = [];

  if (surface !== undefined) declarations.push(['--ia-surface', surface]);

  if (primary !== undefined) {
    declarations.push(['--ia-primary', primary], ['--ia-on-primary', readableOn(primary)]);
  }

  if (accent !== undefined) {
    declarations.push(['--ia-accent', accent], ['--ia-accent-ink', inkFor(accent, ground, 5.2)]);
  }

  return declarations;
}

/**
 * @param {unknown} value
 * @returns {string | undefined}
 */
export function colour(value) {
  return typeof value === 'string' && HEX.test(value.trim()) ? expand(value.trim()) : undefined;
}

/**
 * The colour darkened (or lightened, on a dark surface) in small steps until it reaches `minimum`
 * contrast against `surface`.
 *
 * @param {string} color
 * @param {string} surface
 * @param {number} [minimum]
 */
export function inkFor(color, surface, minimum = 4.5) {
  const towards = luminance(surface) > 0.4 ? [0, 0, 0] : [255, 255, 255];
  let candidate = rgb(color);

  for (let step = 0; step < 40 && contrast(toHex(candidate), surface) < minimum; step += 1) {
    candidate = candidate.map((channel, index) => Math.round(channel + (towards[index] - channel) * 0.06));
  }

  return toHex(candidate);
}

/** @param {string} background */
export function readableOn(background) {
  return contrast('#ffffff', background) >= contrast('#1a1a1a', background) ? '#ffffff' : '#1a1a1a';
}

/**
 * WCAG 2 contrast ratio.
 *
 * @param {string} a
 * @param {string} b
 */
export function contrast(a, b) {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);

  return (light + 0.05) / (dark + 0.05);
}

/** @param {string} color */
export function luminance(color) {
  const [r, g, b] = rgb(color).map((channel) => {
    const value = channel / 255;

    return value <= 0.039_28 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });

  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** @param {string} color */
function rgb(color) {
  const hex = expand(color).slice(1);

  return [0, 2, 4].map((offset) => Number.parseInt(hex.slice(offset, offset + 2), 16));
}

/** @param {number[]} channels */
function toHex(channels) {
  return `#${channels.map((channel) => Math.max(0, Math.min(255, channel)).toString(16).padStart(2, '0')).join('')}`;
}

/** @param {string} color */
function expand(color) {
  const value = color.toLowerCase();

  return value.length === 4 ? `#${[...value.slice(1)].map((digit) => digit + digit).join('')}` : value;
}
