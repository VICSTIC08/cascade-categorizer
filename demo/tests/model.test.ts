// The browser model must give Python's answers. parity.json holds Python's output for about 40 lines per business.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { answer, features, payee, probabilities, type Model } from "../src/model.ts";

type Sample = { text: string; amount: number; day: string; payee: string; p: number[]; top: string; confidence: number };

const here = new URL(".", import.meta.url);
const samples: Record<string, Sample[]> = JSON.parse(readFileSync(new URL("parity.json", here), "utf8"));
const load = (business: string): Model =>
  JSON.parse(readFileSync(new URL(`../public/data/model_${business}.json`, here), "utf8"));

for (const [business, lines] of Object.entries(samples)) {
  const model = load(business);

  test(`${business}: same payee, probabilities, top account and confidence as Python`, () => {
    for (const s of lines) {
      assert.equal(payee(s.text), s.payee, s.text);
      const p = probabilities(model, features(s.text, s.amount, s.day, model.vocab));
      p.forEach((v, i) => assert.ok(Math.abs(v - s.p[i]) < 1e-6, `${s.text}: ${model.classes[i]} ${v} vs ${s.p[i]}`));
      const a = answer(model, s.text, s.amount, s.day);
      assert.equal(a.ranked[0].account, s.top, s.text);
      assert.ok(Math.abs(a.ranked[0].confidence - s.confidence) < 1e-6, s.text);
    }
  });
}
