import type { Decision, VerifyResponse } from "../api";
import { formatPercent } from "../lib/images";
import { DecisionIcon, OutcomeBadge, ProbeImage, ScoreBar, Timings, type Tone } from "./ResultParts";

interface Props {
  result: VerifyResponse;
  imageUrl: string;
  identityName?: string;
}

const DECISIONS: Record<Decision, { title: string; detail: string; tone: Tone }> = {
  ACCEPT: { title: "Accepted", detail: "Real face that matches the claimed identity.", tone: "ok" },
  REJECT_FAKE: { title: "Rejected: suspected fake", detail: "The deepfake screen flagged this image.", tone: "bad" },
  REJECT_MISMATCH: { title: "Rejected: identity mismatch", detail: "The face does not match the enrolled template.", tone: "bad" },
  NO_FACE: { title: "No face detected", detail: "No usable face was found in the image. Try a clearer, front-facing photo.", tone: "warn" },
  // Only produced by the login flow; listed so the map stays exhaustive over Decision.
  REJECT_LIVENESS: { title: "Rejected: liveness check failed", detail: "The head-movement challenge was not completed.", tone: "bad" },
};

export default function ResultCard({ result, imageUrl, identityName }: Props) {
  const { t_sim, t_fake } = result.thresholds;
  // The fake check runs first; if the face match failed too, show both reasons.
  const alsoMismatch =
    result.decision === "REJECT_FAKE" && result.similarity !== null && result.similarity < t_sim;
  const d = alsoMismatch
    ? {
        title: "Rejected: identity mismatch, and flagged as fake",
        detail: `The face does not match the enrolled template (similarity ${result.similarity!.toFixed(3)} < ${t_sim.toFixed(2)}), and the deepfake screen also flagged this image.`,
        tone: "bad" as Tone,
      }
    : DECISIONS[result.decision];

  return (
    <section className={`card result tone-${d.tone}`} aria-live="polite">
      <div className={`decision decision-${d.tone}`}>
        <DecisionIcon tone={d.tone} />
        <div>
          <OutcomeBadge decision={result.decision} />
          <div className="decision-code">{result.decision}</div>
          <div className="decision-title">{d.title}</div>
          <div className="decision-detail">
            {d.detail}
            {identityName && <> Claimed identity: <strong>{identityName}</strong>.</>}
          </div>
        </div>
      </div>

      <div className="result-body">
        <ProbeImage url={imageUrl} box={result.face_box} tone={d.tone} />

        <div className="metrics">
          <ScoreBar
            label="Similarity"
            hint="cosine vs. enrolled template"
            value={result.similarity}
            threshold={t_sim}
            thresholdLabel="T_SIM"
            pass={result.similarity !== null && result.similarity >= t_sim}
            format={(v) => v.toFixed(3)}
            rule={`pass if ≥ ${t_sim.toFixed(2)}`}
          />
          <ScoreBar
            label="Fake probability"
            hint="ViT deepfake classifier"
            value={result.fake_probability}
            threshold={t_fake}
            thresholdLabel="T_FAKE"
            pass={result.fake_probability !== null && result.fake_probability < t_fake}
            format={(v) => formatPercent(v)}
            rule={`pass if < ${formatPercent(t_fake, 0)}`}
          />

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
      </div>
    </section>
  );
}
