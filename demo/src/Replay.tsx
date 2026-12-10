import { useEffect, useRef, useState } from "react";

import { MODEL_RIGHT, MODEL_WRONG, RULE_RIGHT, RULE_WRONG, monthOf, rulesAt, upTo, type Replay } from "./replay.ts";

// Same colours as the figures: blue for rules, green for the model, orange for mistakes, grey for the bookkeeper.
const COLOR = ["#257de0", "#f47230", "#1baf7a", "#f47230", "#b9b8b2"];
const LANE = [0, 0, 1, 1, 2]; // outcome -> lane: rule, model, bookkeeper
const LANES = ["rule", "model", "bookkeeper"];
const DAYS_PER_SECOND = 12; // the year in about 30 seconds at 1x
const TRAIL = 10; // days a dot stays on screen
const MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split(" ");

export function ReplayView({ replay }: { replay: Replay }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [day, setDay] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  // The playhead: moves while playing, about 60 times a second.
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      setDay((d) => Math.min(364, d + ((now - last) / 1000) * DAYS_PER_SECOND * speed));
      last = now;
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing, speed]);

  useEffect(() => draw(canvas.current, replay, day), [replay, day]);

  const shown = replay.lines.slice(0, upTo(replay.lines, Math.floor(day)));
  const month = monthOf(replay.start, Math.floor(day));
  const thisMonth = shown.filter(([d]) => monthOf(replay.start, d) === month);
  const right = thisMonth.filter(([, , , , o]) => o === RULE_RIGHT || o === MODEL_RIGHT).length;
  const flagged = replay.rules.slice(0, upTo(replay.rules, day)).filter(([, , , e]) => e === "needs review");
  const approved = replay.businesses.reduce(
    (n, _, b) => n + [...rulesAt(replay, day, b).values()].filter((r) => r.state === "approved").length,
    0,
  );

  return (
    <section>
      <h2>The year, replayed</h2>
      <div className="controls">
        <button onClick={() => setPlaying((p) => !p)}>{playing ? "Pause" : day >= 364 ? "Replay" : "Play"}</button>
        {[1, 4].map((s) => (
          <button key={s} className={s === speed ? "on" : ""} onClick={() => setSpeed(s)}>
            {s}×
          </button>
        ))}
        <input
          type="range"
          min={0}
          max={364}
          value={Math.floor(day)}
          onChange={(e) => setDay(Number(e.target.value))}
          aria-label="Day of the year"
        />
        <span className="muted">{MONTHS[month]}</span>
      </div>
      <canvas ref={canvas} className="lanes" />
      <div className="stats">
        <div className="stat">
          <div className="big">{thisMonth.length ? `${Math.round((100 * right) / thisMonth.length)}%` : "–"}</div>
          <div className="muted">filled in correctly this month</div>
        </div>
        <div className="stat">
          <div className="big">{approved}</div>
          <div className="muted">rules answering right now</div>
        </div>
        <div className="stat">
          <div className="big">{flagged.length}</div>
          <div className="muted">rules flagged for review so far</div>
        </div>
      </div>
      {/* TODO: a rule shelf, the model's retrains as markers, the café's fuel card moment in August. */}
    </section>
  );
}

// Each line falls down its lane for TRAIL days after it arrives.
function draw(el: HTMLCanvasElement | null, replay: Replay, day: number) {
  if (!el) return;
  const ratio = window.devicePixelRatio || 1;
  const width = el.clientWidth;
  const height = el.clientHeight;
  el.width = width * ratio;
  el.height = height * ratio;
  const g = el.getContext("2d")!;
  g.scale(ratio, ratio);
  g.clearRect(0, 0, width, height);
  const lane = width / LANES.length;

  g.font = "12px Inter, sans-serif";
  g.fillStyle = "#6b6a64";
  LANES.forEach((name, i) => g.fillText(name, i * lane + 8, 16));

  const from = upTo(replay.lines, day - TRAIL);
  const to = upTo(replay.lines, day);
  for (const [d, , text, , outcome] of replay.lines.slice(from, to)) {
    const age = (day - d) / TRAIL;
    const x = LANE[outcome] * lane + 16 + (hash(text + d) % (lane - 32));
    const y = 28 + age * (height - 40);
    g.globalAlpha = 1 - age * 0.8;
    g.fillStyle = COLOR[outcome];
    g.beginPath();
    g.arc(x, y, outcome === RULE_WRONG || outcome === MODEL_WRONG ? 5 : 4, 0, Math.PI * 2);
    g.fill();
  }
  g.globalAlpha = 1;
}

function hash(s: string): number {
  let h = 0;
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return h;
}
