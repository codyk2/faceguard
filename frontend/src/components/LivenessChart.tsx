// Inline SVG of head yaw and pitch per frame, with ±threshold lines, the challenge windows
// (from the client's own capture timestamps) and a marker where each step was reached.
import type { LivenessResult } from "../api";
import { STEP_SHORT, stepAxis } from "../lib/liveness";

interface Props {
  liveness: LivenessResult;
  /** Capture times (ms from first frame) of the frames that were sent, if known. */
  timestampsMs?: number[];
  /** Challenge timing, to shade the window allotted to each step. */
  holdFrontalS?: number;
  stepSeconds?: number;
}

const W = 640;
const H = 220;
const PAD = { l: 38, r: 10, t: 22, b: 22 };
const PW = W - PAD.l - PAD.r;
const PH = H - PAD.t - PAD.b;

function linePath(values: (number | null)[], x: (i: number) => number, y: (v: number) => number): string {
  let d = "";
  let pen = false;
  values.forEach((v, i) => {
    if (v === null || !Number.isFinite(v)) {
      pen = false;
      return;
    }
    d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}

export default function LivenessChart({ liveness, timestampsMs, holdFrontalS, stepSeconds }: Props) {
  const { yaw, pitch, yaw_threshold_deg: yT, pitch_threshold_deg: pT, steps } = liveness;
  const n = Math.max(yaw.length, pitch.length);
  if (n === 0) return <div className="chart-empty muted small">No pose data (no frames with a face).</div>;

  const finite = [...yaw, ...pitch].filter((v): v is number => v !== null && Number.isFinite(v));
  const maxAbs = finite.length ? Math.max(...finite.map(Math.abs)) : 0;
  const R = Math.max(30, Math.ceil((Math.max(maxAbs, yT, pT) + 5) / 10) * 10);
  const x = (i: number) => PAD.l + (n === 1 ? PW / 2 : (i / (n - 1)) * PW);
  const y = (v: number) => PAD.t + ((R - Math.max(-R, Math.min(R, v))) / (2 * R)) * PH;

  // Step windows from the client timestamps: frontal hold, then one window per step.
  const bands: { label: string; from: number; to: number; ok: boolean | null }[] = [];
  if (timestampsMs && timestampsMs.length === n && holdFrontalS !== undefined && stepSeconds !== undefined) {
    const firstAt = (ms: number) => {
      const i = timestampsMs.findIndex((t) => t >= ms);
      return i < 0 ? n : i;
    };
    const hold = holdFrontalS * 1000;
    bands.push({ label: "Front", from: 0, to: firstAt(hold), ok: liveness.started_frontal });
    steps.forEach((s, k) => {
      bands.push({
        label: STEP_SHORT[s.step],
        from: firstAt(hold + k * stepSeconds * 1000),
        to: firstAt(hold + (k + 1) * stepSeconds * 1000),
        ok: s.passed,
      });
    });
  }
  const bandX = (i: number) => (i >= n ? PAD.l + PW : i <= 0 ? PAD.l : (x(i - 1) + x(i)) / 2);

  const ticks = [R, R / 2, 0, -R / 2, -R];

  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Head yaw and pitch per frame">
        {bands.map((b, i) => {
          const x0 = bandX(b.from);
          const x1 = bandX(b.to);
          if (x1 - x0 < 1) return null;
          return (
            <g key={i}>
              <rect className={`chart-band ${i % 2 ? "alt" : ""}`} x={x0} y={PAD.t} width={x1 - x0} height={PH} />
              <text className={`chart-band-label ${b.ok === null ? "" : b.ok ? "ok" : "bad"}`} x={(x0 + x1) / 2} y={PAD.t - 7} textAnchor="middle">
                {b.label} {b.ok === null ? "" : b.ok ? "✓" : "✗"}
              </text>
            </g>
          );
        })}

        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? "chart-zero" : "chart-grid"} x1={PAD.l} x2={PAD.l + PW} y1={y(t)} y2={y(t)} />
            <text className="chart-tick" x={PAD.l - 6} y={y(t) + 3.5} textAnchor="end">
              {t > 0 ? `+${t}` : t}°
            </text>
          </g>
        ))}

        {[yT, -yT].map((t) => (
          <line key={`y${t}`} className="chart-thr chart-thr-yaw" x1={PAD.l} x2={PAD.l + PW} y1={y(t)} y2={y(t)} />
        ))}
        {[pT, -pT].map((t) => (
          <line key={`p${t}`} className="chart-thr chart-thr-pitch" x1={PAD.l} x2={PAD.l + PW} y1={y(t)} y2={y(t)} />
        ))}

        <path className="chart-line chart-yaw" d={linePath(yaw, x, y)} />
        <path className="chart-line chart-pitch" d={linePath(pitch, x, y)} />

        {steps.map((s, k) => {
          if (s.frame_index === null || s.frame_index >= n) return null;
          const series = stepAxis(s.step) === "yaw" ? yaw : pitch;
          const v = series[s.frame_index];
          const cx = x(s.frame_index);
          return (
            <g key={k} className="chart-marker">
              <line x1={cx} x2={cx} y1={PAD.t} y2={PAD.t + PH} />
              {v !== null && <circle cx={cx} cy={y(v)} r={4} />}
              <text x={cx + 4} y={PAD.t + PH - 5}>
                {k + 1}
              </text>
            </g>
          );
        })}

        <text className="chart-tick" x={PAD.l} y={H - 6}>
          frame 0
        </text>
        <text className="chart-tick" x={PAD.l + PW} y={H - 6} textAnchor="end">
          {n - 1}
        </text>
      </svg>
      <figcaption className="chart-legend small">
        <span>
          <i className="swatch swatch-yaw" /> yaw (+ = your left) · ±{yT}°
        </span>
        <span>
          <i className="swatch swatch-pitch" /> pitch (+ = up) · ±{pT}°
        </span>
        <span>
          <i className="swatch swatch-marker" /> step reached
        </span>
      </figcaption>
    </figure>
  );
}
