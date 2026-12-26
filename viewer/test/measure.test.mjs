import assert from "node:assert/strict";
import test from "node:test";
import { doubtOfDifference, scoreText } from "../src/data.js";

test("the errors of both ends count for a height difference", () => {
  assert.equal(doubtOfDifference(3, 4), 5);
  assert.equal(doubtOfDifference(0, 2), 2);
});

test("an end whose error is not known gives no number", () => {
  assert.equal(doubtOfDifference(null, 2), null);
  assert.equal(doubtOfDifference(1, NaN), null);
});

test("scores have a unit where there is one, and a number of pixels has no decimals", () => {
  assert.equal(scoreText("RMSE", 5.546, true), "5.55 m");
  assert.equal(scoreText("RMSE", 5.546, false), "5.55");
  assert.equal(scoreText("correlation", 0.976, true), "0.98");
  assert.equal(scoreText("pixels", 2500, true), "2,500");
  assert.equal(scoreText("bias", null, true), "not known");
});
