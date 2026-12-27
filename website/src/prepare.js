// Turns the layers of a scene into what the graphics card takes. This is the slow part, so it runs
// in worker.js, beside the page. Nothing here may use three.js or the page.

import { Surface, blurred, sharpened } from "../../viewer/src/surface.js";
import { halved, scanOrder } from "./data.js";

const JUMP = 1.1; // metres: a larger step between neighbours becomes a wall

// Numbers of half length, as graphics cards read them. The rest is cut off, not rounded.
const asFloat = new Float32Array(1);
const bits = new Uint32Array(asFloat.buffer);
export function half(value) {
  asFloat[0] = value;
  const x = bits[0];
  const sign = (x >>> 16) & 0x8000;
  const power = ((x >>> 23) & 0xff) - 112;
  if (power >= 31) return sign | 0x7bff; // the largest number there is
  if (power <= 0) return power < -10 ? sign : sign | (((x & 0x7fffff) | 0x800000) >>> (14 - power));
  return sign | (power << 10) | ((x >>> 13) & 0x3ff);
}
const halves = (values) => Uint16Array.from(values, half);

const flatNumbers = (layer) => ({ ...layer, heights: Float32Array.from(layer.heights,
  (v) => (Number.isNaN(v) ? 0 : v)) });

// Slope to the east and south. A jump is a wall, not a slope.
function slopes(heights, rows, columns, cell, jump) {
  const [east, south] = [new Float32Array(heights.length), new Float32Array(heights.length)];
  const step = (a, b) => (Math.abs(b - a) <= jump ? b - a : 0);
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++, i++) {
      east[i] = ((c ? step(heights[i - 1], heights[i]) : 0)
        + (c < columns - 1 ? step(heights[i], heights[i + 1]) : 0)) / (2 * cell);
      south[i] = ((r ? step(heights[i - columns], heights[i]) : 0)
        + (r < rows - 1 ? step(heights[i], heights[i + columns]) : 0)) / (2 * cell);
    }
  }
  return [blurred(east, rows, columns, 1), blurred(south, rows, columns, 1)];
}

function corners(surface, terrain, rows, columns) {
  const corners = surface.levels.length;
  const walls = surface.wallPlaces.length / 4;
  const cell = new Float32Array(2 * (corners + walls));
  const level = new Float32Array(2 * (corners + walls));
  const wall = new Int8Array(4 * (corners + walls));
  const ground = (x, y) => { // between the four cells around a place
    const [px, py] = [x - 0.5, y - 0.5];
    const [c, r] = [Math.floor(px), Math.floor(py)];
    const at = (i, j) => terrain[Math.min(rows - 1, Math.max(0, j)) * columns
      + Math.min(columns - 1, Math.max(0, i))];
    const [u, v] = [px - c, py - r];
    return (at(c, r) * (1 - u) + at(c + 1, r) * u) * (1 - v)
      + (at(c, r + 1) * (1 - u) + at(c + 1, r + 1) * u) * v;
  };
  for (let i = 0; i < corners; i++) {
    const [x, y] = [surface.cells[2 * i], surface.cells[2 * i + 1]];
    cell[2 * i] = x; cell[2 * i + 1] = y;
    level[2 * i] = surface.levels[i]; level[2 * i + 1] = ground(x, y);
    wall[4 * i] = -1;
  }
  for (let i = 0; i < walls; i++) {
    const j = corners + i;
    const [x, y, h] = surface.wallPlaces.subarray(4 * i, 4 * i + 3);
    const [side, cut] = [surface.wallKinds[4 * i], surface.wallKinds[4 * i + 1]];
    cell[2 * j] = x; cell[2 * j + 1] = y;
    level[2 * j] = h; level[2 * j + 1] = ground(x, y);
    wall.set([side, cut && i % 4 > 1 ? 1 : 0, cut, 0], 4 * j);
  }
  const index = new Uint32Array(surface.faces.length + surface.wallFaces.length);
  index.set(surface.faces);
  for (let i = 0; i < surface.wallFaces.length; i++) {
    index[surface.faces.length + i] = surface.wallFaces[i] + corners;
  }
  return { cell, level, wall, index };
}

// One surface that can rise: ours, or the one of the laser.
function sheet(above, terrain, { sharpen, size, fine }) {
  const { rows, columns } = above;
  const [down, across] = [size[1] / rows, size[0] / columns];
  const tiles = sharpen ? sharpened(above, down, across) : above;
  const lines = (count, step) => Float32Array.from({ length: count + 1 }, (_, i) => i * step);
  const jump = JUMP * Math.max(1, across);
  const surface = new Surface({ heights: tiles.heights, rows, columns },
    { down: lines(rows, down), across: lines(columns, across) }, jump, -1);
  const count = rows * columns;
  const [a, b] = slopes(tiles.heights, rows, columns, across, jump);
  const [c, d] = slopes(terrain, rows, columns, across, 1e9);
  const facing = new Uint16Array(4 * count);
  const levels = new (fine ? Float32Array : Uint16Array)(2 * count);
  const only = new Uint16Array(count);
  let [highest, top] = [0, 0];
  for (let i = 0; i < count; i++) {
    const h = Number.isNaN(tiles.heights[i]) ? 0 : tiles.heights[i];
    facing[4 * i] = half(a[i] || 0); facing[4 * i + 1] = half(b[i] || 0);
    facing[4 * i + 2] = half(c[i] || 0); facing[4 * i + 3] = half(d[i] || 0);
    levels[2 * i] = fine ? h : half(h); levels[2 * i + 1] = fine ? terrain[i] : half(terrain[i]);
    only[i] = half(h);
    highest = Math.max(highest, h + terrain[i]);
    top = Math.max(top, h);
  }
  return { ...corners(surface, terrain, rows, columns), facing, levels, above: only, highest, top,
    heights: tiles.heights, terrain, rows, columns };
}

function picture({ planes, shape }) {
  const [bands, rows, columns] = shape.length === 3 ? shape : [1, ...shape];
  const data = new Uint8Array(rows * columns * 4).fill(255);
  for (let i = 0; i < rows * columns; i++) {
    for (let b = 0; b < bands; b++) data[4 * i + b] = planes[b * rows * columns + i];
  }
  return { data, rows, columns };
}

function blocks({ heights, rows, columns }, base) {
  const each = new Float32Array(rows * columns * 3);
  let [low, high] = [Infinity, -Infinity];
  heights.forEach((h, i) => {
    const y = h - base;
    each.set([i % columns, Math.floor(i / columns), y], 3 * i);
    [low, high] = [Math.min(low, y), Math.max(high, y)];
  });
  return { each, rows, columns, low, high };
}

// `small`: every second row and column, for phones. `fine`: the card can mix long numbers.
export function prepare(about, layers, { small = false, fine = true } = {}) {
  const make = (layer) => flatNumbers(small ? halved(layer) : layer);
  const size = about.size_m;
  const above = make(layers.above);
  const { rows, columns } = above;
  const count = rows * columns;
  let terrain = new Float32Array(count);
  let base = 0;
  if (layers.coarse) {
    const [coarse, low] = [layers.coarse, layers.low].map(make);
    terrain = coarse.heights.map((v, i) => v - low.heights[i]);
    // The surface is our heights on this terrain. Its lowest place becomes 0.
    base = terrain.reduce((lowest, v, i) => Math.min(lowest, v + above.heights[i]), Infinity);
    terrain = terrain.map((v) => v - base);
  }
  const ready = { size, base, rows, columns, sheet: sheet(above, terrain, { sharpen: true, size, fine }),
    order: halves(scanOrder(about.windows)), pictures: { patches: picture(layers.patches), sky: picture(layers.sky) } };
  if (layers.kinds) ready.pictures.kinds = picture(layers.kinds);
  if (layers.blocks) ready.blocks = blocks(layers.blocks, base);
  if (layers.laser) {
    const laser = small ? halved(layers.laser) : layers.laser;
    const heights = laser.heights.map((v) => (Number.isNaN(v) ? 0 : v - base));
    ready.laser = sheet({ heights, rows, columns }, new Float32Array(count), { sharpen: false, size, fine });
    ready.difference = halves(above.heights.map((v, i) => v + terrain[i] - heights[i]));
  }
  return ready;
}

// Everything that can be handed over to the page without copying.
export function buffers(thing, found = new Set()) {
  for (const value of Object.values(thing)) {
    if (ArrayBuffer.isView(value)) found.add(value.buffer);
    else if (value && typeof value === "object") buffers(value, found);
  }
  return [...found];
}
