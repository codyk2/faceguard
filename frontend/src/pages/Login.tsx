import { useCallback, useEffect, useRef, useState } from "react";
import type { AttackLabel, AttemptRecord, ChallengeResponse, LoginResponse } from "../api";
import { client } from "../client";
import AdminTokenField from "../components/AdminTokenField";
import ErrorAlert from "../components/ErrorAlert";
import LoginResult from "../components/LoginResult";

import { describeCameraError, useCamera } from "../lib/camera";
import { formatPercent } from "../lib/images";
import { OUTCOMES } from "../lib/outcomes";
import { ATTACK_LABELS, ATTACK_SHORT, STEP_PROMPT } from "../lib/liveness";
import type { SessionState } from "../lib/session";
import type { IdentitiesState } from "../lib/useIdentities";

interface Props {
  identities: IdentitiesState;
  session: SessionState;
  onGoEnroll: () => void;
}

type Phase =
  | { kind: "idle" }
  | { kind: "starting" }
  | { kind: "capturing"; challenge: ChallengeResponse; startedAt: number; interval: number }
  | { kind: "verifying"; frames: number };

interface LoginError {
  title: string;
  error: unknown;
}

interface Outcome {
  res: LoginResponse;
  challenge: ChallengeResponse;
  bestFrameUrl: string | null;
  label: AttackLabel;
}

const TEST_MODE_KEY = "faceguard.test_mode";
const FRAME_QUALITY = 0.85;
const FRAME_MAX_WIDTH = 960;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

function readTestMode(): boolean {
  try {
    return window.sessionStorage.getItem(TEST_MODE_KEY) === "1";
  } catch {
    return false;
  }
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export default function Login({ identities, session, onGoEnroll }: Props) {
  const camera = useCamera();
  const [selected, setSelected] = useState<string>("");
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [error, setError] = useState<LoginError | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [testMode, setTestMode] = useState(readTestMode);
  const [attackLabel, setAttackLabel] = useState<AttackLabel>("unlabeled");
  const [attempts, setAttempts] = useState<{ items: AttemptRecord[]; loading: boolean; error: string | null }>({
    items: [],
    loading: false,
    error: null,
  });
  // Bumped to abandon an in-flight run (cancel, unmount).
  const runId = useRef(0);

  const list = identities.items;
  const current = list.find((i) => String(i.identity_id) === selected) ?? list[0];
  const busy = phase.kind !== "idle";

  const loadAttempts = useCallback(async () => {
    setAttempts((a) => ({ ...a, loading: true }));
    try {
      const items = await client.attempts(20);
      setAttempts({ items, loading: false, error: null });
    } catch (e) {
      setAttempts((a) => ({ ...a, loading: false, error: errMsg(e) }));
    }
  }, []);

  useEffect(() => {
    if (testMode) void loadAttempts();
  }, [testMode, loadAttempts]);

  const toggleTestMode = (on: boolean) => {
    setTestMode(on);
    if (!on) setAttackLabel("unlabeled");
    try {
      if (on) window.sessionStorage.setItem(TEST_MODE_KEY, "1");
      else window.sessionStorage.removeItem(TEST_MODE_KEY);
    } catch {
      /* ignore */
    }
  };

  // Free the thumbnail URL when it is replaced or the page unmounts.
  useEffect(() => {
    const url = outcome?.bestFrameUrl;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [outcome]);

  useEffect(() => {
    const run = runId;
    return () => {
      run.current += 1;
    };
  }, []);

  const { start: startCamera, stop: stopCamera, captureFrame } = camera;

  const cancel = () => {
    runId.current += 1;
    stopCamera();
    setPhase({ kind: "idle" });
  };

  const begin = async () => {
    if (!current) return;
    const my = ++runId.current;
    const alive = () => runId.current === my;
    const label: AttackLabel = testMode ? attackLabel : "unlabeled";
    setError(null);
    setPhase({ kind: "starting" });

    // 1. Challenge + camera in parallel.
    let challenge: ChallengeResponse;
    try {
      const [ch, camErr] = await Promise.all([client.loginChallenge(current.identity_id), startCamera()]);
      if (!alive()) return;
      if (camErr) {
        setError({ title: "Camera unavailable.", error: new Error(describeCameraError(camErr.kind)) });
        stopCamera();
        setPhase({ kind: "idle" });
        return;
      }
      challenge = ch;
    } catch (e) {
      if (!alive()) return;
      stopCamera();
      setError({ title: "Could not start the login.", error: e });
      setPhase({ kind: "idle" });
      return;
    }

    // 2. Film the challenge. Spread frames out if max_frames would not cover every step.
    const hold = challenge.hold_frontal_s * 1000;
    const total = hold + challenge.steps.length * challenge.step_seconds * 1000;
    const interval = Math.max(challenge.capture_interval_ms, Math.ceil(total / Math.max(1, challenge.max_frames)));
    const frames: Blob[] = [];
    // Frames go up one at a time, in order, while filming continues.
    let uploads: Promise<void> = Promise.resolve();
    let uploadFailed = false;
    const t0 = performance.now();
    setPhase({ kind: "capturing", challenge, startedAt: t0, interval });

    let k = 0;
    while (alive() && !uploadFailed && frames.length < challenge.max_frames) {
      const target = t0 + k * interval;
      if (target - t0 >= total) break;
      const wait = target - performance.now();
      if (wait > 0) await sleep(wait);
      if (!alive()) return;
      const blob = await captureFrame({ quality: FRAME_QUALITY, maxWidth: FRAME_MAX_WIDTH });
      if (blob) {
        const index = frames.push(blob) - 1;
        uploads = uploads.then(() => client.loginFrame(challenge.challenge_id, blob, index));
        uploads.catch(() => {
          uploadFailed = true;
        });
      }
      // If capture fell behind, skip missed slots rather than bursting.
      k = Math.max(k + 1, Math.ceil((performance.now() - t0) / interval));
    }
    const remaining = total - (performance.now() - t0);
    if (remaining > 0 && !uploadFailed) await sleep(remaining);
    if (!alive()) return;
    stopCamera();

    // 3. Verify.
    setPhase({ kind: "verifying", frames: frames.length });
    try {
      const res = await uploads.then(() => client.login(challenge.challenge_id, current.identity_id, label));
      if (!alive()) return;
      const best = res.best_frame_index;
      const bestBlob = best !== null && best >= 0 && best < frames.length ? frames[best] : null;
      setOutcome({
        res,
        challenge,
        bestFrameUrl: bestBlob ? URL.createObjectURL(bestBlob) : null,
        label,
      });
      if (res.decision === "ACCEPT" && res.session_token) {
        session.signIn(res.session_token, {
          identity_id: res.identity_id,
          name: res.name,
          logged_in_at: new Date().toISOString(),
          attempt_id: res.attempt_id,
          similarity: res.similarity,
          fake_probability: res.fake_probability,
        });
      }
    } catch (e) {
      if (!alive()) return;
      setError({ title: "Login request failed.", error: e });
    } finally {
      if (alive()) {
        setPhase({ kind: "idle" });
        if (testMode) void loadAttempts();
      }
    }
  };

  const signedIn = session.info;

  return (
    <>
      <div className="page-grid login-grid">
        <section className="card">
          {signedIn ? (
            <SignedIn session={session} />
          ) : session.restoring ? (
            <div className="restoring muted">Restoring your session…</div>
          ) : (
            <>
              <h2>Face login</h2>
              <p className="muted">
                Pick who you are, then follow the on-screen head movements. The random sequence proves a live person is in
                front of the camera, not a photo or a replayed video.
              </p>

              {session.token && !session.info && (
                <div className="alert alert-error" role="alert">
                  <strong>Could not confirm your saved session.</strong> The backend may be offline.{" "}
                  <button type="button" className="link" onClick={() => void session.signOut()}>
                    Forget it
                  </button>
                </div>
              )}

              <label className="field">
                <span className="field-label">I am</span>
                {list.length > 0 ? (
                  <select
                    value={current ? String(current.identity_id) : ""}
                    onChange={(e) => setSelected(e.target.value)}
                    disabled={busy}
                  >
                    {list.map((i) => (
                      <option key={i.identity_id} value={i.identity_id}>
                        {i.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <div className="empty-inline">
                    {identities.loading ? (
                      "Loading identities…"
                    ) : identities.error ? (
                      <>Could not load identities: {identities.error}</>
                    ) : (
                      <>
                        No one is enrolled yet.{" "}
                        <button type="button" className="link" onClick={onGoEnroll}>
                          Enroll someone first
                        </button>
                        .
                      </>
                    )}
                  </div>
                )}
              </label>

              {testMode && (
                <label className="field">
                  <span className="field-label">Attempt type</span>
                  <select value={attackLabel} onChange={(e) => setAttackLabel(e.target.value as AttackLabel)} disabled={busy}>
                    {ATTACK_LABELS.map((a) => (
                      <option key={a.value} value={a.value}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                  <div className="hint">Recorded with the attempt so attack trials can be scored.</div>
                </label>
              )}
            </>
          )}

          <Stage camera={camera} phase={phase} hidden={!!signedIn || session.restoring} />

          {error && (
            <ErrorAlert
              title={error.title}
              error={error.error}
              onRetry={() => void begin()}
              disabled={busy || !current}
            />
          )}

          <div className="login-actions">
            <label className="toggle">
              <input type="checkbox" checked={testMode} onChange={(e) => toggleTestMode(e.target.checked)} disabled={busy} />
              <span>Test mode</span>
            </label>
            {!signedIn && !session.restoring && (
              <div className="actions">
                {phase.kind === "starting" || phase.kind === "capturing" ? (
                  <button type="button" className="btn btn-secondary" onClick={cancel}>
                    Cancel
                  </button>
                ) : null}
                <button type="button" className="btn btn-primary" onClick={() => void begin()} disabled={busy || !current}>
                  {phase.kind === "idle" ? "Start face login" : phase.kind === "verifying" ? "Verifying…" : "Recording…"}
                </button>
              </div>
            )}
          </div>
        </section>

        <div>
          {outcome ? (
            <LoginResult
              result={outcome.res}
              bestFrameUrl={outcome.bestFrameUrl}
              timestampsMs={outcome.res.timestamps_ms}
              challenge={outcome.challenge}
            />
          ) : (
            <div className="card placeholder">
              <div className="placeholder-title">{signedIn ? "Signed in" : "No login attempt yet"}</div>
              <p className="muted">
                {signedIn
                  ? "This session was restored. Log out and log in again to see a fresh breakdown."
                  : "The decision appears here with similarity and fake-probability scores, a step-by-step liveness breakdown and a chart of your head pose."}
              </p>
            </div>
          )}
        </div>
      </div>

      {testMode && <AttemptsTable state={attempts} onRefresh={() => void loadAttempts()} />}
    </>
  );
}

function SignedIn({ session }: { session: SessionState }) {
  const info = session.info;
  const [leaving, setLeaving] = useState(false);
  if (!info) return null;
  return (
    <div className="signed-in">
      <div className="avatar" aria-hidden="true">
        {info.name.charAt(0).toUpperCase()}
      </div>
      <div className="signed-in-body">
        <div className="signed-in-title">Welcome, {info.name}</div>
        <div className="muted small">
          Signed in {formatTime(info.logged_in_at)} · attempt #{info.attempt_id}
        </div>
        <dl className="signed-in-scores">
          <div>
            <dt>Similarity</dt>
            <dd>{info.similarity === null ? "n/a" : info.similarity.toFixed(3)}</dd>
          </div>
          <div>
            <dt>P(fake)</dt>
            <dd>{info.fake_probability === null ? "n/a" : formatPercent(info.fake_probability)}</dd>
          </div>
        </dl>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={leaving}
          onClick={() => {
            setLeaving(true);
            void session.signOut().finally(() => setLeaving(false));
          }}
        >
          {leaving ? "Logging out…" : "Log out"}
        </button>
      </div>
    </div>
  );
}

function Stage({ camera, phase, hidden }: { camera: ReturnType<typeof useCamera>; phase: Phase; hidden: boolean }) {
  // The <video> stays mounted so the camera hook can attach to it at any time.
  return (
    <div className={`stage${hidden ? " stage-hidden" : ""}`}>
      <video ref={camera.videoRef} playsInline muted aria-label="Camera preview" />
      {phase.kind === "idle" && (
        <div className="stage-overlay stage-idle">
          <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
            <path d="M4 8V6a2 2 0 012-2h2M16 4h2a2 2 0 012 2v2M20 16v2a2 2 0 01-2 2h-2M8 20H6a2 2 0 01-2-2v-2" strokeLinecap="round" />
            <circle cx="12" cy="11" r="3.2" />
            <path d="M7.5 17.2c1-1.6 2.6-2.4 4.5-2.4s3.5.8 4.5 2.4" strokeLinecap="round" />
          </svg>
          <div>Camera is off</div>
          <div className="small">Press “Start face login”. Good light, face the camera.</div>
        </div>
      )}
      {phase.kind === "starting" && (
        <div className="stage-overlay">
          <div className="spinner" aria-hidden="true" />
          <div>Starting camera…</div>
        </div>
      )}
      {phase.kind === "capturing" && <Prompter phase={phase} />}
      {phase.kind === "verifying" && (
        <div className="stage-overlay stage-dim">
          <div className="spinner" aria-hidden="true" />
          <div className="prompt-title">Verifying…</div>
          <div className="small">
            Checking {phase.frames} frame{phase.frames === 1 ? "" : "s"}
          </div>
        </div>
      )}
      {camera.synthetic && phase.kind !== "idle" && <div className="stage-badge">synthetic camera (mock)</div>}
    </div>
  );
}

function Prompter({ phase }: { phase: Extract<Phase, { kind: "capturing" }> }) {
  const { challenge, startedAt, interval } = phase;
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(performance.now()), 80);
    return () => window.clearInterval(t);
  }, []);

  const hold = challenge.hold_frontal_s * 1000;
  const stepMs = challenge.step_seconds * 1000;
  const n = challenge.steps.length;
  const total = hold + n * stepMs;
  const elapsed = Math.max(0, now - startedAt);
  const framesSoFar = Math.min(challenge.max_frames, Math.floor(elapsed / interval) + 1);

  let title: string;
  let sub: string;
  let arrow: string | null = null;
  let dir = "";
  let segStart: number;
  let segLen: number;
  let stepLabel: string;
  if (elapsed < hold) {
    title = "Look straight at the camera";
    sub = "Hold still, face inside the oval";
    segStart = 0;
    segLen = hold;
    stepLabel = "Get ready";
  } else if (elapsed < total) {
    const k = Math.min(n - 1, Math.floor((elapsed - hold) / stepMs));
    const step = challenge.steps[k];
    const p = STEP_PROMPT[step];
    title = p.title;
    sub = "then come back to the centre";
    arrow = p.arrow;
    dir = step;
    segStart = hold + k * stepMs;
    segLen = stepMs;
    stepLabel = `Step ${k + 1} of ${n}`;
  } else {
    title = "Done, hold on…";
    sub = "";
    segStart = total;
    segLen = 1;
    stepLabel = "Finishing";
  }
  const segFrac = Math.min(1, (elapsed - segStart) / segLen);
  const secsLeft = Math.max(0, Math.ceil((segStart + segLen - elapsed) / 1000));

  return (
    <>
      <div className={`face-guide ${dir ? `guide-${dir}` : ""}`} aria-hidden="true" />
      {arrow && (
        <div className={`prompt-arrow arrow-${dir}`} aria-hidden="true">
          {arrow}
        </div>
      )}
      <div className="stage-top">
        <span className="rec">
          <span className="rec-dot" /> REC
        </span>
        <span>{stepLabel}</span>
        <span className="muted-light">
          {framesSoFar}/{challenge.max_frames} frames
        </span>
      </div>
      <div className="prompt" role="status" aria-live="assertive">
        <div className="prompt-title">
          {arrow && <span className="prompt-inline-arrow">{arrow}</span>}
          {title}
        </div>
        {sub && <div className="prompt-sub">{sub}</div>}
        <div className="prompt-progress">
          <div className="prompt-progress-fill" style={{ width: `${segFrac * 100}%` }} />
        </div>
        <div className="prompt-meta">
          <span>{elapsed < total ? `${secsLeft}s` : ""}</span>
          <span className="segments">
            {["hold", ...challenge.steps].map((_, i) => {
              const from = i === 0 ? 0 : hold + (i - 1) * stepMs;
              const to = i === 0 ? hold : from + stepMs;
              const state = elapsed >= to ? "done" : elapsed >= from ? "active" : "";
              return <span key={i} className={`seg ${state}`} title={i === 0 ? "Look straight" : STEP_PROMPT[challenge.steps[i - 1]].name} />;
            })}
          </span>
        </div>
      </div>
    </>
  );
}

function AttemptsTable({
  state,
  onRefresh,
}: {
  state: { items: AttemptRecord[]; loading: boolean; error: string | null };
  onRefresh: () => void;
}) {
  return (
    <section className="card attempts">
      <div className="card-head">
        <div>
          <h2>Recent attempts</h2>
          <p className="muted">Last 20 login attempts with their test labels, newest first.</p>
          <AdminTokenField />
        </div>
        <button type="button" className="btn btn-secondary" onClick={onRefresh} disabled={state.loading}>
          {state.loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>
      {state.error && (
        <div className="alert alert-error" role="alert">
          <strong>Could not load attempts.</strong> {state.error}
        </div>
      )}
      {state.items.length === 0 ? (
        !state.loading && !state.error && <div className="empty-inline">No attempts logged yet.</div>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Time</th>
                <th>Name</th>
                <th>Label</th>
                <th>Decision</th>
                <th className="num">Sim min</th>
                <th className="num">P(fake)</th>
                <th>Liveness</th>
              </tr>
            </thead>
            <tbody>
              {state.items.map((a) => (
                <tr key={a.attempt_id}>
                  <td className="num muted">{a.attempt_id}</td>
                  <td className="muted">{formatTime(a.created_at)}</td>
                  <td className="strong">{a.name ?? "—"}</td>
                  <td>{a.attack_label === "unlabeled" ? <span className="muted">—</span> : <span className="label-chip">{ATTACK_SHORT[a.attack_label]}</span>}</td>
                  <td>
                    <span className={`decision-chip decision-chip-${OUTCOMES[a.decision].tone}`} title={OUTCOMES[a.decision].label}>
                      {a.decision}
                    </span>
                  </td>
                  <td className="num">{a.similarity_min === null ? "—" : a.similarity_min.toFixed(3)}</td>
                  <td className="num">{a.fake_probability === null ? "—" : formatPercent(a.fake_probability)}</td>
                  <td className="liveness-cell">
                    <span className={a.liveness_passed ? "pass" : "fail"}>{a.liveness_passed ? "✓ pass" : "✗ fail"}</span>
                    {a.liveness_reason && <span className="muted small"> · {a.liveness_reason}</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
