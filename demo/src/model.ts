// The Python categorizer, run in the browser: the same payee cleaner, the same features, LightGBM's trees
// walked by hand and the same confidence map. tests/model.test.ts checks it against Python's own answers.

export type Tree = { f: number[]; t: number[]; l: number[]; r: number[]; v: number[] };

export type Model = {
  business: string;
  version: string;
  classes: string[];
  vocab: string[];
  map: { x: number[]; y: number[] };
  threshold: number;
  numClass: number;
  trees: Tree[];
};

export type Ranked = { account: string; raw: number; confidence: number };

export type Answer = {
  payee: string;
  ranked: Ranked[]; // best first
  clears: boolean; // the top answer is over the business's bar
};

const FEED_WORDS = new Set(["POS", "PURCHASE", "PREAUTH", "VISA", "DEBIT", "PAD", "RECURRING"]);

export function payee(text: string): string {
  return text
    .toUpperCase()
    .split(/\s+/)
    .map((word) => word.replace(/^[.,*#]+|[.,*#]+$/g, ""))
    .filter((word) => word && !FEED_WORDS.has(word) && !/\d/.test(word))
    .join(" ");
}

// Python stores features as float32, so every value is rounded the same way here before it meets a threshold.
export function features(text: string, amount: number, day: string, vocab: string[]): Float64Array {
  const x = new Float64Array(4 + vocab.length);
  const [y, m, d] = day.split("-").map(Number);
  const weekday = (new Date(Date.UTC(y, m - 1, d)).getUTCDay() + 6) % 7; // Monday is 0, as in Python
  x[0] = Math.fround(Math.log1p(Math.abs(amount) / 100));
  x[1] = amount > 0 ? 1 : 0;
  x[2] = d;
  x[3] = weekday;
  const index = new Map(vocab.map((word, i) => [word, i]));
  for (const word of payee(text).split(" ")) {
    const i = index.get(word);
    if (i !== undefined) x[4 + i] = 1;
  }
  return x;
}

function leaf(tree: Tree, x: Float64Array): number {
  let node = 0;
  while (node >= 0) node = x[tree.f[node]] <= tree.t[node] ? tree.l[node] : tree.r[node];
  return tree.v[~node];
}

// Tree i adds to account i % numClass; a softmax turns the totals into probabilities.
export function probabilities(model: Model, x: Float64Array): number[] {
  const totals = new Array<number>(model.numClass).fill(0);
  model.trees.forEach((tree, i) => (totals[i % model.numClass] += leaf(tree, x)));
  const top = Math.max(...totals);
  const exp = totals.map((t) => Math.exp(t - top));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map((e) => e / sum);
}

// The isotonic map: straight lines between its points, flat past the last one, and down to 0 below the first.
export function calibrate(map: Model["map"], raw: number): number {
  const xs = map.x[0] > 0 ? [0, ...map.x] : map.x;
  const ys = map.x[0] > 0 ? [0, ...map.y] : map.y;
  if (raw <= xs[0]) return ys[0];
  if (raw >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 1;
  while (xs[i] < raw) i++;
  return ys[i - 1] + ((raw - xs[i - 1]) / (xs[i] - xs[i - 1])) * (ys[i] - ys[i - 1]);
}

export function answer(model: Model, text: string, amount: number, day: string): Answer {
  const p = probabilities(model, features(text, amount, day, model.vocab));
  const ranked = model.classes
    .map((account, i) => ({ account, raw: p[i], confidence: calibrate(model.map, p[i]) }))
    .sort((a, b) => b.raw - a.raw);
  return { payee: payee(text), ranked, clears: ranked[0].confidence >= model.threshold };
}
