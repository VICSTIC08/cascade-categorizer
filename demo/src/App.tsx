import { useEffect, useState } from "react";

import type { Replay } from "./replay.ts";
import { ReplayView } from "./Replay.tsx";
import { TryALine } from "./TryALine.tsx";

type Numbers = {
  newest: { cases: number; rules_only: Record<string, number>; rules_and_model: Record<string, number> };
  calibration: { ece_raw: number; ece_calibrated: number };
  latency: { rule_us_p95: number };
};

const data = (name: string) => fetch(`${import.meta.env.BASE_URL}data/${name}`).then((r) => r.json());
const pct = (x: number) => `${Math.round(x * 100)}%`;

export function App() {
  const [replay, setReplay] = useState<Replay>();
  const [numbers, setNumbers] = useState<Numbers>();

  useEffect(() => {
    data("replay.json").then(setReplay);
    data("numbers.json").then(setNumbers);
  }, []);

  if (!replay || !numbers) return <main className="page">Loading…</main>;
  const rules = numbers.newest.rules_only["rule right"];
  const both = numbers.newest.rules_and_model["rule right"] + numbers.newest.rules_and_model["model right"];

  return (
    <main className="page">
      <header>
        <p className="muted">cascade-categorizer</p>
        <h1>Watch it learn a year of bookkeeping</h1>
        <p>
          Every bank line goes to a rule learned from the bookkeeper, then to a model trained on that business, and
          only then to a person. Synthetic data for three made-up businesses.
        </p>
        <div className="stats">
          <Stat big={`${pct(rules)} → ${pct(both)}`} small="filled in correctly, rules alone vs with the model" />
          <Stat
            big={`${(numbers.calibration.ece_raw * 100).toFixed(1)}% → ${(numbers.calibration.ece_calibrated * 100).toFixed(1)}%`}
            small="calibration error, before and after the map"
          />
          <Stat big={`${numbers.latency.rule_us_p95.toFixed(1)} µs`} small="to match a line against 500 rules (p95)" />
        </div>
      </header>

      <ReplayView replay={replay} />
      <TryALine replay={replay} />

      <footer className="muted">
        Numbers come from results/results.json. Code on{" "}
        <a href="https://github.com/VICSTIC08/cascade-categorizer">GitHub</a>.
      </footer>
    </main>
  );
}

function Stat({ big, small }: { big: string; small: string }) {
  return (
    <div className="stat">
      <div className="big">{big}</div>
      <div className="muted">{small}</div>
    </div>
  );
}
