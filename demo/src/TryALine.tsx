import { useEffect, useState } from "react";

import { answer, payee, type Answer, type Model } from "./model.ts";
import { rulesAt, type Replay } from "./replay.ts";

const EXAMPLES: [string, string, number][] = [
  ["landscaping", "TAP *IVY HARDWARE", -4210],
  ["cafe", "POS PURCHASE QUIKFUEL #4021", -6150],
  ["physio", "E-TFR FROM L CHEN", 18000],
];

export function TryALine({ replay }: { replay: Replay }) {
  const [business, setBusiness] = useState(replay.businesses[0]);
  const [text, setText] = useState("TAP *IVY DINER");
  const [amount, setAmount] = useState(-2350);
  const [day, setDay] = useState("2025-12-15");
  const [model, setModel] = useState<Model>();

  // Only the chosen business's model is downloaded.
  useEffect(() => {
    setModel(undefined);
    fetch(`${import.meta.env.BASE_URL}data/model_${business}.json`)
      .then((r) => r.json())
      .then(setModel);
  }, [business]);

  const rule = rulesAt(replay, 364, replay.businesses.indexOf(business)).get(payee(text));
  const result: Answer | undefined = model && answer(model, text, amount, day);

  return (
    <section>
      <h2>Try a bank line</h2>
      <p className="muted">The real model for each business, running in your browser.</p>
      <div className="controls">
        <select value={business} onChange={(e) => setBusiness(e.target.value)}>
          {replay.businesses.map((b) => (
            <option key={b}>{b}</option>
          ))}
        </select>
        <input value={text} onChange={(e) => setText(e.target.value)} aria-label="Bank line" />
        <input
          type="number"
          value={amount / 100}
          step="0.01"
          onChange={(e) => setAmount(Math.round(Number(e.target.value) * 100))}
          aria-label="Amount in dollars, negative for money out"
        />
        <input type="date" value={day} onChange={(e) => setDay(e.target.value)} aria-label="Date" />
      </div>
      <div className="controls">
        {EXAMPLES.map(([b, t, a]) => (
          <button key={t} onClick={() => (setBusiness(b), setText(t), setAmount(a))}>
            {t}
          </button>
        ))}
      </div>

      <ol className="steps">
        <li>
          Payee <code>{payee(text) || "—"}</code>
        </li>
        <li>
          {rule?.state === "approved"
            ? `Rule: ${rule.account}, confidence 1. Done.`
            : rule
              ? `Rule ${rule.state}, so it doesn't answer.`
              : "No rule for this payee."}
        </li>
        {result && rule?.state !== "approved" && (
          <li>
            Model
            {result.ranked.slice(0, 3).map((r) => (
              <div key={r.account} className="bar">
                <span>{r.account}</span>
                <meter min={0} max={1} value={r.confidence} />
                <span className="muted">
                  {Math.round(r.raw * 100)}% raw → {Math.round(r.confidence * 100)}% calibrated
                </span>
              </div>
            ))}
            <p>
              {result.clears
                ? `Over the bar (${Math.round(model!.threshold * 100)}%), so it fills in ${result.ranked[0].account}.`
                : `Under the bar (${Math.round(model!.threshold * 100)}%), so it goes to the bookkeeper.`}
            </p>
          </li>
        )}
      </ol>
      {/* TODO: show the words that moved the answer (TreeSHAP in the browser, or exported per example). */}
    </section>
  );
}
