// Building blocks shared by the Verify ResultCard and the Login result.
import { useState } from "react";
import type { Decision, FaceBox } from "../api";
import { OUTCOMES } from "../lib/outcomes";
import { formatPercent } from "../lib/images";

export type { Tone } from "../lib/outcomes";

export function OutcomeBadge({ decision }: { decision: Decision }) {
  const o = OUTCOMES[decision];
  return (
    <div className={`outcome-badge outcome-${o.tone}`} data-testid="outcome-badge">
      {o.label}
    </div>
  );
}

export function ScoreBar(props: {
  label: string;
  hint: string;
  /** Overrides the "not computed" text shown when value is null. */
  naText?: string;
  value: number | null;
  threshold: number;
  thresholdLabel: string;
  pass: boolean;
  format: (v: number) => string;
  rule: string;
}) {
  const { label, hint, value, threshold, thresholdLabel, pass, format, rule, naText = "not computed (no face)" } = props;
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const fill = value === null ? 0 : clamp(value) * 100;
  const marker = clamp(threshold) * 100;

  return (
    <div className="score">
      <div className="score-head">
        <div>
          <span className="score-label">{label}</span>
          <span className="muted small"> · {hint}</span>
        </div>
        <span className={`score-value ${value === null ? "na" : pass ? "pass" : "fail"}`}>
          {value === null ? "n/a" : format(value)}
        </span>
      </div>
      <div
        className="bar"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={value ?? undefined}
      >
        {value !== null && <div className={`bar-fill ${pass ? "pass" : "fail"}`} style={{ width: `${fill}%` }} />}
        <div className="bar-marker" style={{ left: `${marker}%` }} />
        <div className="bar-marker-label" style={{ left: `${marker}%` }}>
          {thresholdLabel} {format(threshold)}
        </div>
      </div>
      <div className="score-foot muted small">
        <span>0</span>
        <span>{value === null ? naText : rule}</span>
        <span>1</span>
      </div>
    </div>
  );
}

export function ProbeImage({ url, box, tone, alt = "Probe" }: { url: string; box: FaceBox | null; tone: string; alt?: string }) {
  const [natural, setNatural] = useState<{ w: number; h: number; url: string } | null>(null);
  const size = natural && natural.url === url ? natural : null;

  // Box coordinates are in the image's natural pixel space; expressing them as
  // percentages of the natural size scales them to whatever size the image is displayed at.
  const style =
    box && size
      ? {
          left: `${(box.x1 / size.w) * 100}%`,
          top: `${(box.y1 / size.h) * 100}%`,
          width: `${((box.x2 - box.x1) / size.w) * 100}%`,
          height: `${((box.y2 - box.y1) / size.h) * 100}%`,
        }
      : null;

  return (
    <figure className="probe">
      <div className="probe-frame">
        <img
          src={url}
          alt={alt}
          onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight, url })}
        />
        {style && box && (
          <div className={`face-box face-box-${tone}`} style={style}>
            <span className="face-box-label">face {formatPercent(box.score, 0)}</span>
          </div>
        )}
      </div>
      <figcaption className="muted small">
        {box ? `Face box (${Math.round(box.x1)}, ${Math.round(box.y1)}) to (${Math.round(box.x2)}, ${Math.round(box.y2)}) px` : "No face box returned"}
      </figcaption>
    </figure>
  );
}

export function Timings({ timings }: { timings: Record<string, number> }) {
  const entries = Object.entries(timings);
  if (entries.length === 0) return null;
  const total = timings.total;
  const steps = entries.filter(([k]) => k !== "total");
  return (
    <div className="timings">
      <div className="section-label">Timings</div>
      <dl>
        {steps.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v.toFixed(1)} ms</dd>
          </div>
        ))}
        {total !== undefined && (
          <div className="timings-total">
            <dt>total</dt>
            <dd>{total.toFixed(1)} ms</dd>
          </div>
        )}
      </dl>
    </div>
  );
}

export function DecisionIcon({ tone }: { tone: string }) {
  const common = { width: 28, height: 28, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 2.2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true };
  if (tone === "ok")
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="10" />
        <path d="M7.5 12.5l3 3 6-6.5" />
      </svg>
    );
  if (tone === "neutral" || tone === "warn")
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="10" />
        <path d="M12 8v4.5M12 16h.01" />
      </svg>
    );
  return (
    <svg {...common}>
      <circle cx="12" cy="12" r="10" />
      <path d="M8.5 8.5l7 7M15.5 8.5l-7 7" />
    </svg>
  );
}
