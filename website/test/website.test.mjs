import assert from "node:assert/strict";
import { test } from "node:test";
import { fetchScene, halved, heightsOf, numbersOf, scanOrder } from "../src/data.js";
import { Pace, approach } from "../src/pace.js";
import { buffers, half, prepare } from "../src/prepare.js";
import { stepsFor, viewAt } from "../src/phases.js";
import { words } from "../src/words.js";

const everything = { layers: { kinds: {}, blocks: { shape: [2, 20, 20] }, laser: {} } };

test("steps that a place has no data for are left out", () => {
  assert.deepEqual(stepsFor({ layers: {} }), ["result", "photo", "look", "heights", "draped"]);
  assert.deepEqual(stepsFor(everything), ["result", "photo", "look", "heights", "kinds", "terrain", "joined",
    "draped", "check"]);
});

test("each step shows its own state exactly, and nothing jumps on the way", () => {
  const names = stepsFor(everything);
  const flat = viewAt(names, 1);
  assert.equal(flat.lift[0], 0);
  assert.equal(viewAt(names, names.length - 1).laser, 1);
  let before = viewAt(names, 0);
  for (let at = 0.01; at <= names.length - 1; at += 0.01) {
    const now = viewAt(names, at);
    for (const key of ["turn", "tilt", "close", "gap", "sunk", "blocks", "solid"]) {
      const most = { turn: 4, tilt: 3, close: 0.05, gap: 0.03 }[key] ?? 0.08;
      assert.ok(Math.abs(now[key] - before[key]) < most, `${key} jumps at ${at.toFixed(2)}`);
    }
    before = now;
  }
});

test("a place outside the steps stays at the first or last one", () => {
  const names = stepsFor(everything);
  assert.equal(viewAt(names, -3).name, "result");
  assert.equal(viewAt(names, 99).name, "check");
});

test("heights come back as they were packed, 0 means none", () => {
  const { heights } = heightsOf(Uint8Array.of(0, 1, 0, 0, 2, 1), { shape: [2, 1, 3], low: 10, step: 0.5 });
  assert.ok(Number.isNaN(heights[0]));
  assert.deepEqual([...heights.slice(1)], [10 + 257 * 0.5, 10]);
});

test("phones get every second cell", () => {
  const small = halved({ heights: Float32Array.from({ length: 16 }, (_, i) => i), rows: 4, columns: 4 });
  assert.deepEqual([...small.heights], [0, 2, 8, 10]);
});

test("windows are read one after the other", () => {
  const order = scanOrder([[0, 0, 0.6, 1], [0.4, 0, 1, 1]], 10);
  assert.ok(order[5] < 0.5, "covered by the first window already");
  assert.ok(order[9] > 0.5 && order[9] <= 1);
});

test("the texts take their numbers from the scene and escape its words", () => {
  const about = { title: "A <b>", text: "x", size_m: [600, 600], windows: [1, 2], patch_m: 7,
    patches: [100, 1024], colours_keep: 0.4, above_max: 23.4, pins: [], ...everything, surface: [1, 2],
    scores: { RMSE: 3.21 }, alone: { RMSE: 4.5 }, name: "a" };
  assert.match(words("look", about), /1,024 numbers/);
  assert.match(words("heights", about), /23 m/);
  assert.match(words("check", about), /3\.2 m[\s\S]*4\.5 m/);
  assert.ok(!words("photo", about).includes("<b>"));
});

test("light files hold the step from the neighbour on the left, also downwards", () => {
  // The numbers 5, 7, 6 are packed as 5, +2, -1. The second row starts anew.
  const planes = Uint8Array.of(0, 0, 255, 0, 0, 0, 5, 2, 255, 1, 0, 1);
  assert.deepEqual([...numbersOf(planes, { shape: [2, 2, 3], delta: true })], [5, 7, 6, 1, 1, 2]);
  const { heights } = heightsOf(planes, { shape: [2, 2, 3], low: 10, step: 1, delta: true });
  assert.deepEqual([...heights], [14, 16, 15, 10, 10, 11]);
});

test("the model glides to where the page is, equally far at 60 and 120 pictures a second", () => {
  let [slow, fast] = [0, 0];
  for (let i = 0; i < 6; i++) slow = approach(slow, 1, 1 / 60);
  for (let i = 0; i < 12; i++) fast = approach(fast, 1, 1 / 120);
  assert.ok(Math.abs(slow - fast) < 1e-6 && slow > 0.5 && slow < 1);
  for (let i = 0; i < 120; i++) slow = approach(slow, 1, 1 / 60);
  assert.equal(slow, 1, "it arrives, so the page can stop drawing");
});

test("slow drawing lowers the sharpness step by step, one hiccup does not", () => {
  const pace = new Pace(2);
  const start = pace.ratio;
  for (let i = 0; i < 40; i++) pace.seen(16.7);
  pace.seen(90);
  for (let i = 0; i < 40; i++) pace.seen(16.7);
  assert.equal(pace.ratio, start);
  // Fewer points help here: the time follows their number.
  for (let i = 0; i < 900; i++) pace.seen(12 + 11 * pace.ratio ** 2);
  assert.ok(pace.ratio < 1.1 && pace.ratio >= 1, "never coarser than one point for each pixel of the page");
  // A screen that shows 30 pictures a second stays at 33 ms, however little is drawn.
  const lazy = new Pace(2);
  for (let i = 0; i < 900; i++) lazy.seen(33.3);
  assert.equal(lazy.ratio, start, "sharp again, because less did not help");
  assert.equal(new Pace(1).ratio, 1);
});

const fromHalf = (x) => (x & 0x8000 ? -1 : 1) * ((x >> 10) & 31 ? 2 ** (((x >> 10) & 31) - 15) * (1 + (x & 1023) / 1024)
  : 2 ** -14 * ((x & 1023) / 1024));

test("the background thread makes complete shapes, and half numbers come back", () => {
  for (const value of [0, 1, -2.5, 0.1, 812.3, 1e-5, 70000]) {
    const back = fromHalf(half(value));
    assert.ok(Math.abs(back - Math.min(value, 65504)) <= Math.abs(value) * 0.001 + 1e-7, `${value} became ${back}`);
  }
  const [rows, columns] = [12, 16];
  const layer = (of) => ({ rows, columns, heights: Float32Array.from({ length: rows * columns }, (_, i) => of(i)) });
  const planes = (bands) => ({ planes: new Uint8Array(bands * rows * columns).fill(9), shape: [bands, rows, columns] });
  const layers = { above: layer((i) => (i % columns > 8 ? 12 : 0)), coarse: layer((i) => 500 + i / 100), low: layer(() => 2),
    laser: layer((i) => (i === 5 ? NaN : 505)), sky: { planes: new Uint8Array(rows * columns), shape: [rows, columns] },
    patches: planes(3), kinds: planes(3), blocks: { rows: 2, columns: 2, heights: Float32Array.of(500, 501, 502, 503) } };
  const ready = prepare({ size_m: [16, 12], windows: [[0, 0, 1, 1]] }, layers);
  const { cell, wall, index, highest, top } = ready.sheet;
  assert.equal(Math.round(ready.base), 498, "the lowest place of the surface is 0");
  assert.ok(Math.abs(top - 12) < 0.01 && highest >= 12);
  assert.equal(cell.length / 2, wall.length / 4);
  assert.ok(index.every((k) => k < cell.length / 2), "no triangle points outside");
  assert.ok(ready.laser && ready.difference.length === rows * columns);
  assert.equal(new Set(buffers(ready)).size, buffers(ready).length);
});

test("a place still arrives when the line breaks once, and phones ask for the small files", async (t) => {
  const asked = [];
  t.mock.method(globalThis, "fetch", async (address) => {
    asked.push(address);
    if (address.endsWith(".bin") && asked.filter((a) => a === address).length === 1) throw new TypeError("Failed to fetch");
    return new Response(address.endsWith(".json")
      ? JSON.stringify({ layers: {}, light: { layers: { a: 1 }, bytes: 6 }, phone: { layers: { b: 1 }, bytes: 6 } }) : "abc");
  });
  const wide = await fetchScene("x", { pause: 1 });
  assert.equal(await wide.packed.text(), "abc");
  assert.deepEqual(wide.where, { a: 1 });
  const phone = await fetchScene("x", { small: true, pause: 1 });
  assert.deepEqual(phone.where, { b: 1 });
  assert.ok(phone.halved && asked.includes("scenes/x/phone.webp") && !asked.includes("scenes/x/photo.webp"));
});
