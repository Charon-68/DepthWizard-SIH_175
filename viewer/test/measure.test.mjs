import assert from "node:assert/strict";
import test from "node:test";
import { doubtOfDifference } from "../src/data.js";

test("the errors of both ends count for a height difference", () => {
  assert.equal(doubtOfDifference(3, 4), 5);
  assert.equal(doubtOfDifference(0, 2), 2);
});

test("an end whose error is not known gives no number", () => {
  assert.equal(doubtOfDifference(null, 2), null);
  assert.equal(doubtOfDifference(1, NaN), null);
});
