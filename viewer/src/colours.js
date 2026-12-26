// The colour scales. The legend and the 3D view are painted from the same table.
// Heights run from dark to light and slopes from light to dark, both without a turn in lightness,
// so they also work for people who see few colours. Differences run blue, grey, red. Uncertainty
// runs from pale to deep violet: the darker, the less a height can be trusted.

const SCALES = {
  height: ["#17324d", "#1f5a75", "#2d8386", "#6aa879", "#bcc573", "#f6e9b8"],
  slope: ["#f4efe4", "#eac49a", "#d98a5c", "#b04e4a", "#71284a", "#2f1236"],
  difference: ["#1b4f8f", "#5b8fc4", "#a9c3dc", "#dcdcda", "#e4b3a2", "#cc6a55", "#96271f"],
  uncertainty: ["#f1eff6", "#cdc6e2", "#a596cb", "#7e65b0", "#583a8c", "#321658"],
};
export const ROWS = Object.keys(SCALES);

const number = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
export const toLinear = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const toScreen = (v) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

// Björn Ottosson's OKLab (public domain): mixing in it keeps the steps even to the eye.
function toLab(hex) {
  const [r, g, b] = number(hex).map(toLinear);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function fromLab([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
    .map((v) => Math.round(255 * Math.min(1, Math.max(0, toScreen(v)))));
}

export function colourAt(scale, t) {
  const stops = SCALES[scale].map(toLab);
  const at = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(at));
  return fromLab(stops[i].map((v, k) => v + (stops[i + 1][k] - v) * (at - i)));
}

// One row of 256 colours per scale.
export function colourTable() {
  const table = new Uint8Array(ROWS.length * 256 * 4);
  ROWS.forEach((scale, row) => {
    for (let i = 0; i < 256; i++) {
      table.set([...colourAt(scale, i / 255), 255], (row * 256 + i) * 4);
    }
  });
  return table;
}

export function gradient(scale) {
  const steps = Array.from({ length: 13 }, (_, i) => `rgb(${colourAt(scale, i / 12).join(" ")})`);
  return `linear-gradient(90deg, ${steps.join(", ")})`;
}
