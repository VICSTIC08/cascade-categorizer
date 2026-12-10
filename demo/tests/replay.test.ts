// The page counts its numbers from the recorded lines. They must be the numbers in results/results.json.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { monthly, rulesAt, upTo, type Replay } from "../src/replay.ts";

const here = new URL(".", import.meta.url);
const read = (name: string) => JSON.parse(readFileSync(new URL(`../public/data/${name}`, here), "utf8"));
const replay: Replay = read("replay.json");
const numbers = read("numbers.json");

test("each month's shares match the results file", () => {
  const keys = ["rule right", "rule wrong", "model right", "model wrong", "person"];
  monthly(replay).forEach((shares, m) => {
    keys.forEach((key, i) => assert.equal(Math.round(shares[i] * 1e4) / 1e4, numbers.months[m][key], `${m + 1} ${key}`));
  });
});

test("upTo counts the events on or before a day", () => {
  const events: [number][] = [[0], [0], [3], [9]];
  assert.deepEqual([-1, 0, 2, 3, 9, 20].map((d) => upTo(events, d)), [0, 2, 2, 3, 4, 4]);
});

test("the café's fuel rule changes account in August", () => {
  const cafe = replay.businesses.indexOf("cafe");
  assert.equal(rulesAt(replay, 180, cafe).get("QUIKFUEL")?.account, "Delivery");
  assert.equal(rulesAt(replay, 364, cafe).get("QUIKFUEL")?.account, "Owner draws");
});

test("a rule suggested and approved on the same day ends the day approved", () => {
  const states = replay.businesses.flatMap((_, b) => [...rulesAt(replay, 364, b).values()].map((r) => r.state));
  assert.ok(states.filter((s) => s === "approved").length > 40, "most rules should be answering by December");
  assert.ok(!states.includes("suggested"), "the replay approves every suggestion the day it is made");
});
