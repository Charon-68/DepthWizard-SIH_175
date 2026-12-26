import assert from "node:assert/strict";
import { test } from "node:test";

import { ROWS, colourAt, colourTable, toLinear } from "../src/colours.js";

const light = (scale, t) => {
  const [r, g, b] = colourAt(scale, t).map((v) => toLinear(v / 255));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

test("a scale with one direction never turns in lightness", () => {
  for (const [scale, way] of [["height", 1], ["slope", -1], ["uncertainty", -1]]) {
    for (let i = 1; i <= 20; i++) {
      const step = light(scale, i / 20) - light(scale, (i - 1) / 20);
      assert.ok(step * way > 0, `${scale} turns at ${i / 20}`);
    }
  }
});

test("the table has a row for every scale", () => {
  assert.deepEqual(ROWS, ["height", "slope", "difference", "uncertainty"]);
  assert.equal(colourTable().length, ROWS.length * 256 * 4);
});
