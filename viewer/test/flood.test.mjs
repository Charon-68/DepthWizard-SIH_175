import assert from "node:assert/strict";
import test from "node:test";
import { Layer, NO_DATA } from "../src/data.js";
import { Flood, lowestEdge } from "../src/flood.js";

// Maps are drawn as text: a digit is a height in metres and a dot is a missing pixel.
function layerOf(lines, step = 0.01, offset = 0) {
  const [rows, columns] = [lines.length, lines[0].length];
  const codes = Uint16Array.from(lines.join(""),
    (sign) => (sign === "." ? NO_DATA : Math.round((Number(sign) - offset) / step)));
  return new Layer("Estimate", codes, rows, columns, offset, step);
}

function wetMap(layer, flood, level) {
  return Array.from({ length: layer.rows }, (_, r) => Array.from({ length: layer.columns },
    (_, c) => (Number.isNaN(flood.depthAt(r, c, level)) ? "-" : "w")).join(""));
}

const METRE = [1, 1];

test("a bowl behind a wall stays dry, although it lies lower than the water", () => {
  const layer = layerOf(["1119111", "1119001", "1119001", "1119111"]);
  const flood = new Flood(layer, { row: 0, column: 0 });
  assert.deepEqual(wetMap(layer, flood, 3), ["www----", "www----", "www----", "www----"]);
  const numbers = flood.at(3, METRE);
  assert.equal(numbers.pixels, 12);
  assert.equal(numbers.area, 12);
  assert.ok(Math.abs(numbers.share - 12 / 28) < 1e-12);
  assert.ok(Math.abs(numbers.deepest - 2) < 1e-9 && Math.abs(numbers.mean - 2) < 1e-9);
});

test("a gap in the wall lets the water in, but not across a corner", () => {
  const open = layerOf(["1119111", "1112001", "1119001", "1119111"]);
  const flood = new Flood(open, { row: 0, column: 0 });
  assert.deepEqual(wetMap(open, flood, 3), ["www-www", "wwwwwww", "www-www", "www-www"]);
  const numbers = flood.at(3, METRE);
  assert.equal(numbers.pixels, 25);
  assert.ok(Math.abs(numbers.deepest - 3) < 1e-9);
  assert.ok(Math.abs(numbers.mean - (20 * 2 + 1 + 4 * 3) / 25) < 1e-9);
  // The sill of the gap is 2 m high: water at that level does not run over it yet.
  assert.deepEqual(wetMap(open, flood, 2), ["www----", "www----", "www----", "www----"]);

  const corner = layerOf(["119", "191", "911"]);
  assert.deepEqual(wetMap(corner, new Flood(corner, { row: 0, column: 0 }), 5),
    ["ww-", "w--", "---"]);
});

test("missing pixels stop the water and count nowhere", () => {
  const layer = layerOf(["11.11", "11.11", "11.11"]);
  const flood = new Flood(layer, { row: 1, column: 0 });
  assert.deepEqual(wetMap(layer, flood, 9), ["ww---", "ww---", "ww---"]);
  assert.ok(Math.abs(flood.at(9, METRE).share - 0.5) < 1e-12, "a share of the known pixels");
  const nowhere = new Flood(layer, { row: 1, column: 2 });
  assert.equal(nowhere.at(9, METRE).pixels, 0, "a source without a height gives no water");
});

test("a source on dry land floods nothing, and the numbers say so", () => {
  const layer = layerOf(["1111", "1511", "1111"]);
  const flood = new Flood(layer, { row: 1, column: 1 });
  for (const level of [0, 1, 3, 5]) {
    assert.deepEqual(flood.at(level, METRE),
      { pixels: 0, share: 0, area: 0, deepest: NaN, mean: NaN });
  }
  assert.equal(flood.at(5.01, METRE).pixels, 12);
});

test("a pixel exactly as high as the water is dry", () => {
  const layer = layerOf(["123"], 0.002, 0.7); // steps that have no exact number in binary
  for (const [level, wet] of [[1, 0], [1.001, 1], [2, 1], [2.001, 2], [3, 2], [3.001, 3]]) {
    const flood = new Flood(layer, { row: 0, column: 0 });
    let below = 0;
    for (let c = 0; c < 3; c++) if (layer.at(0, c) < level) below++;
    assert.equal(flood.at(level, METRE).pixels, below, `${level}`);
    assert.ok(Math.abs(below - wet) <= 1);
  }
});

test("the area follows pixels that are not square", () => {
  const layer = layerOf(["1111", "1111", "9999"]);
  const flood = new Flood(layer, { row: 0, column: 3 });
  assert.equal(flood.at(2, [2, 0.5]).area, 8);
  assert.equal(flood.at(2, [0.5, 3]).area, 12);
});

test("the whole scene under water", () => {
  const layer = layerOf(["1234", "5678", "8765"]);
  const numbers = new Flood(layer, { row: 2, column: 2 }).at(10, METRE);
  assert.equal(numbers.pixels, 12);
  assert.equal(numbers.share, 1);
  assert.ok(Math.abs(numbers.deepest - 9) < 1e-9);
  assert.ok(Math.abs(numbers.mean - (10 - 62 / 12)) < 1e-9);
});

// Repeatable random numbers (mulberry32, public domain).
function random(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The rule word for word: spread from the source over lower pixels, one level at a time.
function plainFill(layer, source, level) {
  const wet = new Set();
  const open = [[source.row, source.column]];
  while (open.length) {
    const [row, column] = open.pop();
    const key = row * layer.columns + column;
    if (wet.has(key) || !(layer.at(row, column) < level)) continue;
    wet.add(key);
    open.push([row - 1, column], [row + 1, column], [row, column - 1], [row, column + 1]);
  }
  return wet;
}

test("every level agrees with a plain fill on random maps", () => {
  const dice = random(11);
  for (let round = 0; round < 40; round++) {
    const [rows, columns] = [1 + Math.floor(dice() * 23), 1 + Math.floor(dice() * 23)];
    const codes = Uint16Array.from({ length: rows * columns },
      () => (dice() < 0.1 ? NO_DATA : Math.floor(dice() ** 2 * 3000)));
    codes[0] = 65534; // the highest height there can be
    const layer = new Layer("Estimate", codes, rows, columns, -4, 0.002);
    const source = { row: Math.floor(dice() * rows), column: Math.floor(dice() * columns) };
    const flood = new Flood(layer, source);
    for (const level of [-5, -4, -3.9, -3, -2, -1.2, 0, 2.1, 200]) {
      const wet = plainFill(layer, source, level);
      const depths = [...wet].map((i) => level - layer.at(Math.floor(i / columns), i % columns));
      const numbers = flood.at(level, [2, 3]);
      assert.equal(numbers.pixels, wet.size);
      assert.equal(numbers.area, wet.size * 6);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < columns; c++) {
          assert.equal(!Number.isNaN(flood.depthAt(r, c, level)), wet.has(r * columns + c));
        }
      }
      if (!wet.size) continue;
      assert.ok(Math.abs(numbers.deepest - Math.max(...depths)) < 1e-9);
      assert.ok(Math.abs(numbers.mean - depths.reduce((a, b) => a + b) / wet.size) < 1e-9);
    }
  }
});

function hill(rows, columns, height) {
  const codes = Uint16Array.from({ length: rows * columns }, (_, i) => {
    const h = height(Math.floor(i / columns), i % columns);
    return Number.isNaN(h) ? NO_DATA : Math.round(h * 100);
  });
  return new Layer("Estimate", codes, rows, columns, 0, 0.01);
}

test("the first source is the low end of the edge, not one faulty pixel", () => {
  const slope = (r, c) => 50 + 0.1 * c - 0.05 * r; // lowest at the bottom left
  const fault = (r, c) => ((r === 0 && c === 70) || (r === 40 && c === 99) ? 0 : slope(r, c));
  const found = lowestEdge(hill(100, 100, fault));
  assert.ok(found.row > 90 && found.column < 10, `${found.row}, ${found.column}`);
  assert.ok(Math.abs(found.height - slope(found.row, found.column)) < 0.01);
  assert.ok(found.height < slope(99, 0) + 0.6);
});

test("the first source stands on the outline of the data, wherever that runs", () => {
  // Data in a circle, as in a turned photo, with a pit in the middle that does not count.
  const inside = (r, c) => Math.hypot(r - 50, c - 50) < 40;
  const layer = hill(101, 101, (r, c) => (!inside(r, c) ? NaN
    : Math.hypot(r - 50, c - 50) < 5 ? 1 : 30 + 0.1 * r));
  const found = lowestEdge(layer);
  assert.ok(inside(found.row, found.column) && found.row < 20, `${found.row}, ${found.column}`);
  assert.equal(layer.at(found.row, found.column), found.height);
  const tiny = lowestEdge(layerOf([".3"]));
  assert.deepEqual([tiny.row, tiny.column], [0, 1]);
});
