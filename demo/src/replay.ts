// The recorded year, as scripts/export_demo.py writes it, and the questions the page asks of it.

// [day of year, business, bank text, amount in cents, outcome, account suggested, right account]
export type LineEvent = [number, number, string, number, number, string | null, string | null];
// [day of year, business, payee, "suggested" | "approved" | "needs review", account]
export type RuleEvent = [number, number, string, string, string];

export type Replay = {
  start: string;
  businesses: string[];
  outcomes: string[]; // "rule right", "rule wrong", "model right", "model wrong", "person"
  lines: LineEvent[];
  models: [number, number, boolean][]; // [day, business, promoted]
  rules: RuleEvent[];
};

export const RULE_RIGHT = 0;
export const RULE_WRONG = 1;
export const MODEL_RIGHT = 2;
export const MODEL_WRONG = 3;
export const PERSON = 4;

// How many events happened on or before `day`. Events are sorted by day, so a binary search finds it.
export function upTo(events: { 0: number }[], day: number): number {
  let lo = 0;
  let hi = events.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (events[mid][0] <= day) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function monthOf(start: string, day: number): number {
  const d = new Date(start + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + day);
  return d.getUTCMonth();
}

// Share of each outcome in each month, counted from the lines themselves.
export function monthly(replay: Replay, business?: number): number[][] {
  const counts = Array.from({ length: 12 }, () => [0, 0, 0, 0, 0]);
  for (const [day, b, , , outcome] of replay.lines) {
    if (business === undefined || b === business) counts[monthOf(replay.start, day)][outcome] += 1;
  }
  return counts.map((c) => {
    const total = c.reduce((a, b) => a + b, 0);
    return c.map((n) => (total ? n / total : 0));
  });
}

// Each payee's rule as it stands at the end of `day`: its account and its state.
export function rulesAt(replay: Replay, day: number, business: number): Map<string, { account: string; state: string }> {
  const rules = new Map<string, { account: string; state: string }>();
  for (const [d, b, payee, event, account] of replay.rules.slice(0, upTo(replay.rules, day))) {
    if (b === business && d <= day) rules.set(payee, { account, state: event });
  }
  return rules;
}
