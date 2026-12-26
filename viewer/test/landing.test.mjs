import assert from "node:assert/strict";
import test from "node:test";
import { Layer, NO_DATA } from "../src/data.js";
import { Landing } from "../src/landing.js";

// A map from a formula: `height(y, x)` in metres at a place in metres. NaN is a gap.
function layerOf(metres, pixel, height) {
  const count = Math.round(metres / pixel);
  const [offset, step] = [-50, 0.002];
  const codes = Uint16Array.from({ length: count * count }, (_, i) => {
    const value = height((Math.floor(i / count) + 0.5) * pixel, ((i % count) + 0.5) * pixel);
    return Number.isNaN(value) ? NO_DATA : Math.round((value - offset) / step);
  });
  return new Layer("Estimate", codes, count, count, offset, step);
}
const inside = (y, x, top, left, bottom, right) => y > top && y < bottom && x > left && x < right;
const find = (layer, pixel, width, slope, more) => {
  const landing = new Landing(layer, [pixel, pixel], more);
  landing.allow(slope);
  return landing.at(width);
};

test("flat land is one place, and the widest circle touches the edges of the map", () => {
  const found = find(layerOf(60, 0.5, () => 3), 0.5, 20, 5);
  assert.equal(found.places.length, 1);
  assert.ok(Math.abs(found.widest - 60) <= 2, `${found.widest}`);
  assert.ok(found.share > 0.9);
  const [best] = found.places;
  assert.ok(Math.abs(best.row - 60) <= 4 && Math.abs(best.column - 60) <= 4);
  assert.equal(find(layerOf(60, 0.5, () => 3), 0.5, 70, 5).places.length, 0, "too wide for the map");
});

test("the slope decides, whichever way it runs and whatever the pixel size", () => {
  for (const pixel of [0.33, 0.5, 2]) {
    const tilted = layerOf(60, pixel, (y, x) => Math.tan((8 * Math.PI) / 180) * (0.6 * x + 0.8 * y));
    assert.equal(find(tilted, pixel, 20, 7).places.length, 0, `${pixel} m`);
    assert.equal(find(tilted, pixel, 20, 9).places.length, 1, `${pixel} m`);
  }
});

test("a post, a kerb and a gap each keep the circle away", () => {
  const things = {
    post: (y, x) => (inside(y, x, 29, 29, 30, 30) ? 2 : 0),
    kerb: (y, x) => (x > 30 ? 0.6 : 0),
    gap: (y, x) => (inside(y, x, 28, 28, 32, 32) ? NaN : 0),
  };
  for (const [name, height] of Object.entries(things)) {
    const { widest } = find(layerOf(60, 0.5, height), 0.5, 20, 5);
    assert.ok(widest < 38 && widest > 26, `${name}: ${widest}`);
  }
});

test("a flat roof is no landing place, but a yard between houses is", () => {
  const roof = layerOf(100, 0.5, (y, x) => 200 / 10 + (inside(y, x, 30, 30, 70, 70) ? 9 : 0));
  const landing = new Landing(roof, [0.5, 0.5]);
  landing.allow(5);
  assert.ok(landing.widestAt(100, 100) === 0, "the middle of the roof");
  assert.ok(landing.at(20).places.every(({ row, column }) => !inside(row / 2, column / 2,
    30, 30, 70, 70)));

  const yard = layerOf(100, 0.5, (y, x) => 20 + (inside(y, x, 30, 30, 70, 70) ? 0 : 9));
  const found = find(yard, 0.5, 20, 5);
  assert.equal(found.places.length, 1);
  assert.ok(found.places[0].width < 40 && found.places[0].width > 32);
});

test("heights above ground say themselves what is not ground", () => {
  // A roof that fills the map: without a street in sight only its height gives it away.
  const roof = layerOf(60, 0.5, () => 9);
  assert.equal(find(roof, 0.5, 20, 5).places.length, 1);
  assert.equal(find(roof, 0.5, 20, 5, { aboveGround: true }).places.length, 0);
});

test("two fields are two places, the wider one first, and the numbers fit together", () => {
  const layer = layerOf(100, 0.5, (y, x) => (x > 60 && x < 64 ? 5 : 0));
  const found = find(layer, 0.5, 20, 5);
  assert.equal(found.places.length, 2);
  assert.ok(found.places[0].width > found.places[1].width);
  assert.ok(found.places[0].column < 120 && found.places[1].column > 128);
  assert.equal(found.widest, found.places[0].width);
  assert.ok(Math.abs(found.area - found.share * 100 * 100) < 1);
});

test("a place can be left out, such as a river, and stays out when the width changes", () => {
  const layer = layerOf(100, 0.5, (y, x) => (x > 60 && x < 64 ? 5 : 0));
  const landing = new Landing(layer, [0.5, 0.5]);
  landing.allow(5);
  const all = landing.at(20);
  const river = [{ row: 100, column: 40 }];
  for (const width of [10, 20]) {
    const rest = landing.at(width, river);
    assert.equal(rest.places.length, 1);
    assert.ok(rest.places[0].column > 128);
    assert.equal(rest.widest, rest.places[0].width);
    assert.ok(rest.area < 0.5 * all.area);
    assert.equal(landing.isPlace(rest, 100, 40), false);
    assert.equal(landing.isPlace(rest, 100, 165), true);
  }
  assert.equal(landing.at(20, [{ row: 100, column: 124 }]).places.length, 2, "no place there");
});
