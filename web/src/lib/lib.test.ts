import assert from "node:assert/strict";
import { test } from "node:test";

import { duration, loss, parameters, parseLayers, title } from "./format.ts";
import { bytes, labelSpot, levels, place, ringPath, ticks } from "./map.ts";

test("levels have equal ratios and start at the lowest loss", () => {
  const found = levels([[0.1, 1.6]], 4);
  assert.deepEqual(
    found.map((l) => Number(l.toFixed(3))),
    [0.1, 0.2, 0.4, 0.8],
  );
  assert.ok(levels([[0.5, 0.5]], 3).every(Number.isFinite));
  assert.ok(levels([[0, Number.NaN, 2]], 3)[0] > 0);
});

test("contours reach the edges and north is up", () => {
  const square = [
    [
      [
        [0.5, 0.5],
        [4.5, 0.5],
        [4.5, 4.5],
        [0.5, 4.5],
      ],
    ],
  ];
  assert.equal(ringPath(square, 5, 100, 50), "M0.0,50.0L100.0,50.0L100.0,0.0L0.0,0.0Z");
  assert.equal(labelSpot(square, 5, 100, 50), null);
});

test("places on an axis", () => {
  assert.equal(place(5, [0, 4, 10], 200), 100);
});

test("ticks are round and inside the range", () => {
  assert.deepEqual(ticks(0.03, 0.42), [0.1, 0.2, 0.3, 0.4]);
  assert.deepEqual(ticks(1, 30, 6), [5, 10, 15, 20, 25, 30]);
  assert.deepEqual(ticks(2, 2), [2]);
});

test("layer sizes", () => {
  assert.deepEqual(parseLayers("256, 128"), [256, 128]);
  assert.deepEqual(parseLayers(""), []);
  for (const wrong of ["0", "12.5", "abc", "2000", "1 1 1 1 1 1 1"])
    assert.equal(parseLayers(wrong), null);
  assert.equal(parameters([256, 128]), 235_146);
  assert.equal(parameters([]), 7_850);
});

test("text", () => {
  assert.equal(duration(119.7), "2 min 0 s");
  assert.equal(duration(8.4), "8 s");
  assert.equal(loss(0.08921), "0.0892");
  assert.equal(title("deep_wide"), "Deep wide");
  assert.deepEqual([...bytes(btoa("\x00\xff"))], [0, 255]);
});
