// Where water would stand: every pixel that is lower than the water and connected to its source,
// side by side, over pixels that are lower too. Nothing in this file knows how water is drawn.
//
// One walk from the source finds, for every pixel, the level that the water has to pass before it
// gets there: the highest point of the lowest way. After that every water level is only a lookup,
// so the numbers stay exact while a slider moves, for photos of any size.

import { NO_DATA } from "./data.js";

export class Flood {
  // `source` is the pixel { row, column } the water comes from.
  constructor(layer, source) {
    Object.assign(this, { layer, source });
    const { codes, rows, columns } = layer;
    const count = rows * columns;
    // The stored number that the water has to pass, per pixel. NO_DATA: it never gets there.
    const pass = this.pass = new Uint16Array(count).fill(NO_DATA);
    // Pixels wait in one list per number, and the lowest list goes first (Barnes, Lehman and Mulla
    // 2014, "Priority-flood", with lists in place of a queue, as the heights are whole numbers).
    const first = new Int32Array(NO_DATA).fill(-1);
    const next = new Int32Array(count);
    const visit = (i, level) => {
      if (pass[i] !== NO_DATA || codes[i] === NO_DATA) return;
      const own = codes[i] > level ? codes[i] : level;
      pass[i] = own;
      next[i] = first[own];
      first[own] = i;
    };
    const start = source.row * columns + source.column;
    visit(start, 0);
    for (let level = codes[start]; level < NO_DATA; level++) {
      for (let i = first[level]; i >= 0; i = first[level]) {
        first[level] = next[i];
        const column = i % columns;
        if (column) visit(i - 1, level);
        if (column < columns - 1) visit(i + 1, level);
        if (i >= columns) visit(i - columns, level);
        if (i < count - columns) visit(i + columns, level);
      }
    }
    this.addUp();
  }

  // For every number: how many pixels are wet once the water has passed it, the sum of their
  // heights and the lowest of them.
  addUp() {
    const { pass, layer: { codes } } = this;
    this.pixels = new Float64Array(NO_DATA);
    this.sums = new Float64Array(NO_DATA);
    this.least = new Uint16Array(NO_DATA).fill(NO_DATA);
    this.known = 0;
    for (let i = 0; i < codes.length; i++) {
      const code = codes[i];
      if (code !== NO_DATA) this.known++;
      if (pass[i] === NO_DATA) continue;
      this.pixels[pass[i]]++;
      this.sums[pass[i]] += code;
      if (code < this.least[pass[i]]) this.least[pass[i]] = code;
    }
    for (let k = 1; k < NO_DATA; k++) {
      this.pixels[k] += this.pixels[k - 1];
      this.sums[k] += this.sums[k - 1];
      this.least[k] = Math.min(this.least[k], this.least[k - 1]);
    }
  }

  // How many of the stored numbers stand for a height below the level. Those have been passed.
  limit(level) {
    const { offset, step } = this.layer;
    let limit = Math.max(0, Math.min(NO_DATA, Math.round((level - offset) / step)));
    while (limit < NO_DATA && offset + step * limit < level) limit++; // rounding decides nothing
    while (limit > 0 && offset + step * (limit - 1) >= level) limit--;
    return limit;
  }

  // The numbers for a water level. `pixel` is the size of a pixel, down and across.
  at(level, pixel) {
    const last = this.limit(level) - 1;
    const pixels = last < 0 ? 0 : this.pixels[last];
    if (!pixels) return { pixels: 0, share: 0, area: 0, deepest: NaN, mean: NaN };
    const { offset, step } = this.layer;
    return { pixels, share: pixels / this.known, area: pixels * pixel[0] * pixel[1],
      deepest: level - (offset + step * this.least[last]),
      mean: level - (offset + (step * this.sums[last]) / pixels) };
  }

  // The depth of the water at one pixel, or NaN where it is dry or unknown.
  depthAt(row, column, level) {
    const height = this.layer.at(row, column);
    if (Number.isNaN(height)) return NaN;
    return this.pass[row * this.layer.columns + column] < this.limit(level) ? level - height : NaN;
  }
}

// The lowest place at the edge of the scene, as { row, column, height }. The edge is the outline of
// the known pixels. The middle one of a stretch of neighbours speaks for it, so that a few faulty
// pixels decide nothing.
export function lowestEdge(layer) {
  const { codes, rows, columns } = layer;
  const known = (i) => codes[i] !== NO_DATA;
  const sides = [[], [], [], []];
  // From both ends of each line inwards, to the first pixel with a height.
  const look = (lines, length, lineStep, step, near, far) => {
    for (let line = 0; line < lines; line++) {
      const start = line * lineStep;
      let [a, b] = [0, length - 1];
      while (a < length && !known(start + a * step)) a++;
      if (a === length) continue;
      while (!known(start + b * step)) b--;
      near.push(start + a * step);
      far.push(start + b * step);
    }
  };
  look(rows, columns, columns, 1, sides[0], sides[1]);
  look(columns, rows, 1, columns, sides[2], sides[3]);
  let best = -1;
  for (const side of sides) {
    if (!side.length) return null; // no heights at all
    const wide = Math.max(5, Math.round(side.length / 50));
    const last = Math.max(0, side.length - wide);
    const hops = Math.ceil(last / Math.ceil(wide / 2));
    for (let k = 0; k <= hops; k++) {
      const from = Math.min(last, k * Math.ceil(wide / 2));
      const stretch = side.slice(from, from + wide).sort((a, b) => codes[a] - codes[b]);
      const middle = stretch[(stretch.length - 1) >> 1];
      if (best < 0 || codes[middle] < codes[best]) best = middle;
    }
  }
  const [row, column] = [Math.floor(best / columns), best % columns];
  return { row, column, height: layer.at(row, column) };
}
