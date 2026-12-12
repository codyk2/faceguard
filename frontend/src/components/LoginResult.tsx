import type { ChallengeResponse, Decision, LoginResponse } from "../api";
import { formatPercent } from "../lib/images";
import { STEP_PROMPT, stepAxis } from "../lib/liveness";
import LivenessChart from "./LivenessChart";
import { DecisionIcon, OutcomeBadge, ProbeImage, ScoreBar, Timings, type Tone } from "./ResultParts";

interface Props {
  result: LoginResponse;
  /** Object URL of the frame at best_frame_index (the client still has the blob). */
  bestFrameUrl: string | null;
  timestampsMs: number[];
  challenge: ChallengeResponse;
}

function explain(res: LoginResponse): { title: string; detail: string; tone: Tone } {
  const { t_sim, t_fake } = res.thresholds;
  const d: Decision = res.decision;
  switch (d) {
    case "ACCEPT":
      return {
        title: "Logged in",
        detail: `Live head movements, a real face, and every frame matched ${res.name}.`,
        tone: "ok",
      };
    case "REJECT_LIVENESS":
      return {
        title: "Rejected: liveness check failed",
        detail: `${res.liveness.reason ? capitalise(res.liveness.reason) + ". " : ""}The random head-movement challenge was not followed, which is how printed photos and replayed videos are caught.`,
        tone: "bad",
      };
    case "REJECT_FAKE":
      // The fake check runs first, so a real stranger the detector also flags lands here.
      // If the face match failed too, say so: "not this person" is the clearer reason.
      if (res.similarity_min !== null && res.similarity_min < t_sim) {
        return {
          title: `Rejected: not ${res.name}, and flagged as fake`,
          detail: `The face does not match the enrolled template (worst similarity ${fmt3(res.similarity_min)} < ${t_sim.toFixed(2)}), and the deepfake screen also flagged a frame (P(fake) ${fmtPct(res.fake_probability)} ≥ ${formatPercent(t_fake, 0)}).`,
          tone: "bad",
        };
      }
      return {
        title: "Rejected: suspected deepfake",
        detail: `The deepfake screen flagged a frontal frame (P(fake) ${fmtPct(res.fake_probability)} ≥ ${formatPercent(t_fake, 0)}).`,
        tone: "bad",
      };
    case "REJECT_MISMATCH":
      return {
        title: `Rejected: not ${res.name}`,
        detail: `At least one frame does not match the enrolled template (worst similarity ${fmt3(res.similarity_min)} < ${t_sim.toFixed(2)}).`,
        tone: "bad",
      };
    case "NO_FACE":
      return {
        title: "No face detected",
        detail: "No usable face was found in the captured frames. Check the lighting and keep your face inside the oval.",
        tone: "warn",
      };
  }
}

const capitalise = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const fmt3 = (v: number | null) => (v === null ? "n/a" : v.toFixed(3));
const fmtPct = (v: number | null) => (v === null ? "n/a" : formatPercent(v));

export default function LoginResult({ result, bestFrameUrl, timestampsMs, challenge }: Props) {
  const d = explain(result);
  const { t_sim, t_fake } = result.thresholds;
  const lv = result.liveness;
  const sim = result.similarity;
  const simMin = result.similarity_min;

  return (
    <section className={`card result tone-${d.tone}`} aria-live="polite">
      <div className={`decision decision-${d.tone}`}>
        <DecisionIcon tone={d.tone} />
        <div>
          <OutcomeBadge decision={result.decision} />
          <div className="decision-code">
            {result.decision} · attempt #{result.attempt_id}
          </div>
          <div className="decision-title">{d.title}</div>
          <div className="decision-detail">
            {d.detail} Claimed identity: <strong>{result.name}</strong>.
          </div>
        </div>
      </div>

      <div className="result-body">
        <div>
          {bestFrameUrl ? (
            <ProbeImage url={bestFrameUrl} box={result.face_box} tone={d.tone} alt="Most frontal captured frame" />
          ) : (
            <div className="probe-missing muted small">No frame with a face</div>
          )}
          <div className="frame-stats">
            <div>
              <span className="muted small">Best frame</span>
              <strong>{result.best_frame_index ?? "n/a"}</strong>
            </div>
            <div>
              <span className="muted small">Frames sent</span>
              <strong>{result.frames_received}</strong>
            </div>
            <div>
              <span className="muted small">With a face</span>
              <strong>{result.frames_with_face}</strong>
            </div>
          </div>
        </div>

        <div className="metrics">
          <ScoreBar
            label="Similarity (mean)"
            hint="cosine vs. template, all frames"
            value={sim}
            threshold={t_sim}
            thresholdLabel="T_SIM"
            pass={sim !== null && sim >= t_sim}
            format={(v) => v.toFixed(3)}
            rule={`pass if ≥ ${t_sim.toFixed(2)}`}
          />
          <ScoreBar
            label="Similarity (worst frame)"
            hint="every frame must match"
            value={simMin}
            threshold={t_sim}
            thresholdLabel="T_SIM"
            pass={simMin !== null && simMin >= t_sim}
            format={(v) => v.toFixed(3)}
            rule={`pass if ≥ ${t_sim.toFixed(2)}`}
          />
          <ScoreBar
            label="Fake probability"
            hint="max over frontal frames"
            value={result.fake_probability}
            threshold={t_fake}
            thresholdLabel="T_FAKE"
            pass={result.fake_probability !== null && result.fake_probability < t_fake}
            format={(v) => formatPercent(v)}
            rule={`pass if < ${formatPercent(t_fake, 0)}`}
            naText="not computed"
          />
        </div>
      </div>

      <div className="liveness">
        <div className="liveness-head">
          <div className="section-label">Liveness challenge</div>
          <span className={`tag ${lv.passed ? "tag-ok" : "tag-bad"}`}>{lv.passed ? "Passed" : "Failed"}</span>
        </div>
        {lv.reason && <div className="liveness-reason">{capitalise(lv.reason)}</div>}

        <ul className="checklist">
          <li className={lv.started_frontal ? "ok" : "bad"}>
            <Mark ok={lv.started_frontal} />
            <span className="check-name">Started facing the camera</span>
            <span className="check-meta muted small">{challenge.hold_frontal_s}s hold</span>
          </li>
          {lv.steps.map((s, k) => {
            const thr = stepAxis(s.step) === "yaw" ? lv.yaw_threshold_deg : lv.pitch_threshold_deg;
            return (
              <li key={k} className={s.passed ? "ok" : "bad"}>
                <Mark ok={s.passed} />
                <span className="check-name">
                  {k + 1}. {STEP_PROMPT[s.step].name} <span className="check-arrow">{STEP_PROMPT[s.step].arrow}</span>
                </span>
                <span className="check-meta muted small">
                  peak {s.peak_deg === null ? "n/a" : `${s.peak_deg.toFixed(1)}°`} (need {thr}°)
                  {s.frame_index !== null && <> · frame {s.frame_index}</>}
                </span>
              </li>
            );
          })}
          <li className="info">
            <span className="mark mark-info" aria-hidden="true">
              ~
            </span>
            <span className="check-name">Frame motion</span>
            <span className="check-meta muted small">
              {lv.frame_motion === null ? "n/a" : lv.frame_motion.toFixed(2)} mean abs pixel change (near 0 suggests a still image)
            </span>
          </li>
        </ul>

        <LivenessChart
          liveness={lv}
          timestampsMs={timestampsMs}
          holdFrontalS={challenge.hold_frontal_s}
          stepSeconds={challenge.step_seconds}
        />
      </div>

      <div className="result-foot">
        {result.warnings.length > 0 && (
          <div className="warnings">
            <div className="section-label">Warnings</div>
            <ul>
              {result.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}
        <Timings timings={result.timings_ms} />
      </div>
    </section>
  );
}

function Mark({ ok }: { ok: boolean }) {
  return (
    <span className={`mark ${ok ? "mark-ok" : "mark-bad"}`} aria-label={ok ? "passed" : "failed"}>
      {ok ? "✓" : "✗"}
    </span>
  );
}
