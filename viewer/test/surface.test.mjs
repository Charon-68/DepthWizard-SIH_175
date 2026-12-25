import assert from "node:assert/strict";
import test from "node:test";
import { Layer, NO_DATA } from "../src/data.js";
import { shadowCeiling } from "../src/light.js";
import { Surface, sharpened, tilesOf } from "../src/surface.js";
import { profileTable } from "../src/chart.js";

// Repeatable random numbers (mulberry32, public domain).
function random(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function layerOf(rows, columns, height, step = 0.01) {
  const codes = new Uint16Array(rows * columns);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++) {
      const h = height(r, c);
      codes[r * columns + c] = Number.isNaN(h) ? NO_DATA : Math.round(h / step);
    }
  }
  return new Layer("Estimate", codes, rows, columns, 0, step);
}

function surfaceOf(layer, { factor = 1, down = 0.5, across = 0.5, jump = 1.5, floor = -2 } = {}) {
  const tiles = tilesOf(layer, factor);
  const edges = {
    down: Float64Array.from({ length: tiles.rows + 1 },
      (_, r) => Math.min(r * factor, layer.rows) * down),
    across: Float64Array.from({ length: tiles.columns + 1 },
      (_, c) => Math.min(c * factor, layer.columns) * across) };
  return new Surface(tiles, edges, jump, floor);
}

// Every triangle of the block, with the floor, as corner places.
function triangles(surface) {
  const { faces, cells, levels, wallFaces, wallPlaces } = surface;
  const list = [];
  for (let k = 0; k < faces.length; k += 3) {
    const face = [0, 1, 2].map((j) => faces[k + j]);
    if (face[0] === face[1]) continue;
    list.push(face.map((i) => [cells[2 * i], levels[i], cells[2 * i + 1]]));
  }
  for (let k = 0; k < wallFaces.length; k += 3) {
    list.push([0, 1, 2].map((j) => 4 * wallFaces[k + j])
      .map((i) => [wallPlaces[i], wallPlaces[i + 2], wallPlaces[i + 1]]));
  }
  return list;
}

const box = (r, c) => (r >= 10 && r < 20 && c >= 8 && c < 25 ? 12 : 0);

test("a box gets a flat roof, four walls and nothing in between", () => {
  const surface = surfaceOf(layerOf(30, 40, box));
  const inner = [];
  for (let i = 0; i < surface.wallPlaces.length; i += 16) {
    if (!surface.wallKinds[i + 1]) inner.push(surface.wallPlaces.slice(i, i + 16));
  }
  assert.equal(inner.length, 2 * (10 + 17));
  for (const wall of inner) {
    assert.ok(Math.abs(wall[2] - 12) < 1e-5 && Math.abs(wall[3] - 12) < 1e-5 && wall[10] === 0);
  }
  assert.ok(surface.levels.every((h) => Math.abs(h) < 1e-5 || Math.abs(h - 12) < 1e-5));
});

// The volume of a closed body is the same from every origin. A hole or a wall that faces the wrong
// way changes that. Seen from above it must also equal the volume below the tiles.
for (const [name, rows, columns, factor] of [["square", 40, 40, 1], ["wide", 23, 151, 1],
  ["one row of pieces", 5, 300, 1], ["reduced, with a rest", 101, 67, 3]]) {
  test(`no holes: ${name}`, () => {
    const dice = random(rows);
    const surface = surfaceOf(layerOf(rows, columns, () => {
      const v = dice();
      return v < 0.05 ? NaN : v < 0.5 ? 3 * dice() : 20 * dice();
    }), { factor, floor: 0 });
    const area = [0, 0, 0];
    let volume = 0;
    for (const [a, b, c] of triangles(surface)) {
      const [e, f] = [b.map((v, i) => v - a[i]), c.map((v, i) => v - a[i])];
      const n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
      n.forEach((v, i) => { area[i] += v / 2; });
      volume += (n[0] * a[0] + n[1] * a[1] + n[2] * a[2]) / 6;
    }
    let [known, below] = [0, 0];
    for (let r = 0; r < surface.rows; r++) {
      for (let c = 0; c < surface.columns; c++) {
        if (Number.isNaN(surface.heights[r * surface.columns + c])) continue;
        known++;
        const f = surface.placeOf[r * surface.columns + c];
        for (const k of [f, f + 3]) {
          below += [0, 1, 2].reduce((s, j) => s + surface.levels[surface.faces[k + j]], 0) / 6;
        }
      }
    }
    assert.ok(Math.abs(area[0]) < 1e-2 && Math.abs(area[2]) < 1e-2, `open sides ${area}`);
    assert.ok(Math.abs(area[1] - known) < 1e-2, "the tops cover every known tile once");
    assert.ok(Math.abs(volume - below) / below < 1e-4, `volume ${volume}, expected ${below}`);
  });
}

test("a ray finds the tile it points at, from above and from the side", () => {
  const surface = surfaceOf(layerOf(30, 40, box));
  const down = surface.hit([10.1, 100, 7.6], [0, -1, 0]);
  assert.deepEqual([down.row, down.column, down.wall], [15, 20, false]);
  assert.ok(Math.abs(down.place[1] - 12) < 1e-5);
  const wall = surface.hit([10, 5, 14.9], [0, 0, -1]); // northwards at 5 m, into the south wall
  assert.deepEqual([wall.row, wall.column, wall.wall], [19, 20, true]);
  assert.ok(Math.abs(wall.place[2] - 10) < 1e-9);
  assert.equal(surface.hit([10, 100, 10], [0, 1, 0]), null);
});

test("rays agree with a check of every triangle", () => {
  const dice = random(7);
  const surface = surfaceOf(layerOf(24, 31, () => (dice() < 0.06 ? NaN : 8 * dice())),
    { floor: 0 });
  const all = triangles(surface).map((t) => t.map(([x, y, z]) => [x * 0.5, y, z * 0.5]));
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let compared = 0;
  for (let n = 0; n < 300; n++) {
    const origin = [-3 + 21 * dice(), 9 + 10 * dice(), -3 + 18 * dice()];
    const ray = sub([15.5 * dice(), 4 * dice(), 12 * dice()], origin);
    let nearest = Infinity;
    for (const [a, b, c] of all) {
      const [e, f] = [sub(b, a), sub(c, a)];
      const p = cross(ray, f);
      const size = dot(e, p);
      if (size < 1e-12) continue; // seen from behind
      const s = sub(origin, a);
      const u = dot(s, p) / size;
      const q = cross(s, e);
      const v = dot(ray, q) / size;
      if (u >= 0 && v >= 0 && u + v <= 1 && dot(f, q) / size > 0) {
        nearest = Math.min(nearest, dot(f, q) / size);
      }
    }
    const found = surface.hit(origin, ray);
    if (nearest === Infinity) { // only the floor is left, which is not in this list
      if (found) assert.ok(Math.abs(found.place[1]) < 1e-6);
      continue;
    }
    const expected = origin.map((v, i) => v + ray[i] * nearest);
    assert.ok(found && Math.hypot(...sub(found.place, expected)) < 1e-3,
      `${found?.place} instead of ${expected}`);
    compared++;
  }
  assert.ok(compared > 200);
});

test("sharpening turns a soft edge into one step in its middle and leaves hills alone", () => {
  const soft = layerOf(40, 60, (r, c) => 10 / (1 + Math.exp(-(c - 29.5) / 1.5)));
  const tiles = tilesOf(soft, 1);
  assert.ok(surfaceOf(soft, { floor: 0 }).wallKinds.filter((v, i) => i % 4 === 1 && !v).length
    <= 40 * 4 * 3);
  const { heights } = sharpened(tiles, 0.25, 0.25);
  const row = Array.from(heights.slice(20 * 60, 21 * 60));
  const steps = row.slice(1).map((h, i) => h - row[i]);
  assert.equal(steps.indexOf(Math.max(...steps)), 29);
  assert.ok(Math.max(...steps) > 9 && steps.filter((s) => s > 0.6).length === 1, `${steps}`);
  const hill = layerOf(40, 60, (r, c) => 30 + 0.15 * c + 0.1 * r);
  assert.deepEqual(sharpened(tilesOf(hill, 1), 0.25, 0.25).heights, tilesOf(hill, 1).heights);
});

test("height above the ground nearby holds on a slope and beside a house", () => {
  const layer = layerOf(200, 200, (r, c) => 50 + 0.2 * c + 0.1 * r
    + (r > 90 && r < 120 && c > 90 && c < 130 ? 9 : 0));
  const ground = layer.groundNear(105, 110, 0.5, 0.5, 30);
  assert.ok(Math.abs(ground - (50 + 22 + 10.5)) < 0.8, `${ground}`);
});

test("slope in degrees of a plane, with pixels that are not square", () => {
  const layer = layerOf(20, 20, (r, c) => 0.4 * c * 0.5 + 0.3 * r * 2, 0.001);
  const degrees = (Math.atan(layer.steepness(9, 9, 2, 0.5)) * 180) / Math.PI;
  assert.ok(Math.abs(degrees - (Math.atan(0.5) * 180) / Math.PI) < 0.05, `${degrees}`);
  assert.ok(Number.isNaN(layer.steepness(-1, 0, 1, 1)));
});

test("a post throws a shadow of the right length away from the sun", () => {
  const layer = layerOf(60, 60, (r, c) => (r === 30 && c === 30 ? 9 : 0));
  for (const [degrees, dr, dc] of [[0, 1, 0], [90, 0, -1], [180, -1, 0], [270, 0, 1]]) {
    const ceiling = shadowCeiling(tilesOf(layer, 1), 1, 1, degrees, 1, -2);
    let length = 0;
    while (ceiling[(30 + dr * (length + 1)) * 60 + 30 + dc * (length + 1)] > 0) length++;
    assert.equal(length, Math.floor(9 / Math.tan((42 * Math.PI) / 180)), `${degrees}`);
  }
});

test("a saved profile says whether its heights have a unit", () => {
  const series = [{ name: "Estimate", values: [0.0123456, NaN, 2] }];
  assert.equal(profileTable(series, 10, true),
    "distance (metres),Estimate (metres)\n0.000,0.012\n5.000,\n10.000,2.000");
  assert.equal(profileTable(series, 10, false).split("\n").slice(0, 2).join("|"),
    "distance (pixels),Estimate (relative height without a unit)|0.000,0.0123456");
});
