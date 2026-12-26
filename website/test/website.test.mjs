import assert from "node:assert/strict";
import { test } from "node:test";
import { halved, heightsOf, scanOrder } from "../src/data.js";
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
