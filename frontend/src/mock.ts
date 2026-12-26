// Dev-only in-memory stand-in for the backend. Enabled with VITE_MOCK=1 (see client.ts).
//
// Verify outcome is picked from the probe file name when it contains one of
// "accept" | "fake" | "mismatch" | "noface"; otherwise successive calls cycle
// ACCEPT -> REJECT_FAKE -> REJECT_MISMATCH -> NO_FACE so every state is reachable.
// Enroll rejects files whose name contains "fake" or "noface", and with 5+ images
// rejects the last one as too small. Enrolling an existing name fails like a 409.
//
// Login: the outcome follows the attack label so every state is reachable:
//   genuine / unlabeled -> ACCEPT (every 4th attempt instead fails liveness: a step was missed)
//   l1_print / l1_screen -> REJECT_LIVENESS (static face, no head movement)
//   l2_replay           -> REJECT_LIVENESS (movements performed in the wrong order)
//   other               -> alternates REJECT_FAKE / REJECT_MISMATCH
// No frames -> NO_FACE. yaw/pitch traces are synthesised from the frame arrival times so they
// line up with the challenge steps. Challenges are single use and expire like the real API.
//
// Any decision or error state can also be forced with ?mock=<scenario> or the corner picker
// (see lib/mockScenario.ts), e.g. ?mock=reject_fake, ?mock=expired, ?mock=http500.
import { ApiError, UNREACHABLE_MESSAGE } from "./api";
import { getMockScenario } from "./lib/mockScenario";
import type {
  api,
  AttackLabel,
  AttemptRecord,
  ChallengeResponse,
  ChallengeStep,
  Decision,
  LivenessResult,
  LivenessStep,
  LoginResponse,
  SessionInfo,
  DetectResponse,
  EnrollResponse,
  FaceBox,
  HealthResponse,
  Identity,
  RejectedImage,
  VerifyResponse,
} from "./api";

const T_SIM = 0.35;
const T_FAKE = 0.9;

let nextId = 4;
const identities: Identity[] = [
  { identity_id: 1, name: "George W Bush", images_used: 5, created_at: "2026-11-20T15:42:10Z" },
  { identity_id: 2, name: "Serena Williams", images_used: 4, created_at: "2026-11-20T16:03:55Z" },
  { identity_id: 3, name: "Tony Blair", images_used: 3, created_at: "2026-11-21T09:18:31Z" },
];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const fileName = (b: Blob) => ((b as File).name ?? "").toLowerCase();

async function imageSize(b: Blob): Promise<{ w: number; h: number }> {
  try {
    const bmp = await createImageBitmap(b);
    const size = { w: bmp.width, h: bmp.height };
    bmp.close();
    return size;
  } catch {
    return { w: 640, h: 480 };
  }
}

async function centeredBox(b: Blob): Promise<FaceBox> {
  const { w, h } = await imageSize(b);
  const side = Math.min(w, h) * 0.5;
  const cx = w / 2;
  const cy = h * 0.46;
  return {
    x1: Math.round(cx - side / 2),
    y1: Math.round(cy - side * 0.6),
    x2: Math.round(cx + side / 2),
    y2: Math.round(cy + side * 0.6),
    score: 0.87,
  };
}

/** Decisions /verify can produce (liveness only applies to login). */
type VerifyDecision = Exclude<Decision, "REJECT_LIVENESS">;
const ORDER: VerifyDecision[] = ["ACCEPT", "REJECT_FAKE", "REJECT_MISMATCH", "NO_FACE"];
let cycle = 0;

function pickDecision(b: Blob): VerifyDecision {
  const forced = getMockScenario();
  if (forced === "accept") return "ACCEPT";
  if (forced === "reject_fake") return "REJECT_FAKE";
  if (forced === "reject_mismatch") return "REJECT_MISMATCH";
  if (forced === "no_face") return "NO_FACE";
  const n = fileName(b);
  if (n.includes("noface")) return "NO_FACE";
  if (n.includes("mismatch")) return "REJECT_MISMATCH";
  if (n.includes("fake")) return "REJECT_FAKE";
  if (n.includes("accept")) return "ACCEPT";
  return ORDER[cycle++ % ORDER.length];
}

function fail(message: string, status = 400): never {
  throw new ApiError(message, { kind: "http", status });
}

type Op = "health" | "identities" | "delete" | "enroll" | "verify" | "challenge" | "login" | "me" | "logout" | "attempts";
const SUBMITS: Op[] = ["enroll", "verify", "challenge", "login"];
const UPLOADS: Op[] = ["enroll", "verify", "login"];

/** Throws the error the active mock scenario asks for on this operation, if any. */
function scenarioError(op: Op): void {
  const s = getMockScenario();
  if (s === "offline" || (s === "network" && SUBMITS.includes(op))) {
    throw new ApiError(UNREACHABLE_MESSAGE, { kind: "network" });
  }
  if (s === "expired" && op === "login") fail("challenge expired; request a new one", 410);
  if (!UPLOADS.includes(op)) return;
  if (s === "http400") fail("image too large (6000x4000 px, max 4096 px per side)", 400);
  if (s === "http413") fail("file too large (14.2 MB, max 10 MB)", 413);
  if (s === "http415") fail("unsupported image type 'image/gif'; use JPEG or PNG", 415);
  if (s === "http500") throw new ApiError("internal error", { kind: "http", status: 500, requestId: "7f3a9c2e41b8" });
}

// ---------------------------------------------------------------- Login + liveness

const YAW_T = 20;
const PITCH_T = 15;
const MIN_MOTION = 1.5;
const ALL_STEPS: ChallengeStep[] = ["turn_left", "turn_right", "look_up", "look_down"];

interface PendingChallenge {
  res: ChallengeResponse;
  expiresAt: number;
  frames: Blob[];
  arrivedAt: number[];
}
const challenges = new Map<string, PendingChallenge>();
// Sessions survive a page reload (sessionStorage) so session restore via /me can be exercised.
const SESSIONS_KEY = "faceguard.mock_sessions";
const sessions = new Map<string, SessionInfo>(
  (() => {
    try {
      return JSON.parse(window.sessionStorage.getItem(SESSIONS_KEY) ?? "[]") as [string, SessionInfo][];
    } catch {
      return [];
    }
  })(),
);
function saveSessions(): void {
  try {
    window.sessionStorage.setItem(SESSIONS_KEY, JSON.stringify([...sessions]));
  } catch {
    /* ignore */
  }
}
const attemptLog: AttemptRecord[] = [];
let nextAttempt = 1;
let genuineCount = 0;
let otherCount = 0;

const randomId = () => Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join("");

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const noise = (amp: number) => (Math.random() * 2 - 1) * amp;
const round1 = (v: number) => Math.round(v * 10) / 10;

/** Signed angle the step asks for: + yaw = user's left, + pitch = up. */
function stepAxis(step: ChallengeStep): { axis: "yaw" | "pitch"; sign: 1 | -1 } {
  switch (step) {
    case "turn_left":
      return { axis: "yaw", sign: 1 };
    case "turn_right":
      return { axis: "yaw", sign: -1 };
    case "look_up":
      return { axis: "pitch", sign: 1 };
    case "look_down":
      return { axis: "pitch", sign: -1 };
  }
}

/**
 * Head pose per frame. `performed[k]` is the movement actually made during the k-th step
 * window (null = none); `peak` scales how far the head goes.
 */
function synthTrace(
  ts: number[],
  ch: ChallengeResponse,
  performed: (ChallengeStep | null)[],
  peak: number,
): { yaw: number[]; pitch: number[] } {
  const hold = ch.hold_frontal_s * 1000;
  const stepMs = ch.step_seconds * 1000;
  const yaw: number[] = [];
  const pitch: number[] = [];
  for (const t of ts) {
    let y = noise(1.5);
    let p = noise(1.2) - 2; // webcams usually sit a little below eye level
    if (t >= hold) {
      const k = Math.floor((t - hold) / stepMs);
      const move = performed[k] ?? null;
      if (move) {
        const frac = ((t - hold) % stepMs) / stepMs;
        // react after ~15% of the window, peak mid-way, return toward centre by the end
        const shape = frac < 0.15 ? 0 : Math.sin(Math.min(1, (frac - 0.15) / 0.8) * Math.PI);
        const { axis, sign } = stepAxis(move);
        const amp = (axis === "yaw" ? peak : peak * 0.7) * shape * sign;
        if (axis === "yaw") y += amp;
        else p += amp;
      }
    }
    yaw.push(round1(y));
    pitch.push(round1(p));
  }
  return { yaw, pitch };
}

function evaluateSteps(steps: ChallengeStep[], yaw: number[], pitch: number[], ts: number[], ch: ChallengeResponse): LivenessStep[] {
  const hold = ch.hold_frontal_s * 1000;
  const stepMs = ch.step_seconds * 1000;
  let from = 0;
  return steps.map((step, k) => {
    const { axis, sign } = stepAxis(step);
    const series = axis === "yaw" ? yaw : pitch;
    const thr = axis === "yaw" ? YAW_T : PITCH_T;
    let frame_index: number | null = null;
    for (let i = from; i < series.length; i++) {
      if (series[i] * sign >= thr) {
        frame_index = i;
        break;
      }
    }
    let peak: number | null = null;
    series.forEach((v, i) => {
      const inWindow = ts[i] >= hold + k * stepMs && ts[i] < hold + (k + 1) * stepMs;
      if (inWindow && (peak === null || v * sign > peak * sign)) peak = v;
    });
    if (frame_index !== null) from = frame_index + 1;
    return { step, passed: frame_index !== null, frame_index, peak_deg: peak };
  });
}

const STEP_WORD: Record<ChallengeStep, string> = {
  turn_left: "turn left",
  turn_right: "turn right",
  look_up: "look up",
  look_down: "look down",
};

function bestFrame(yaw: number[], pitch: number[]): number {
  let best = 0;
  yaw.forEach((v, i) => {
    if (Math.abs(v) + Math.abs(pitch[i]) < Math.abs(yaw[best]) + Math.abs(pitch[best])) best = i;
  });
  return best;
}

function recordAttempt(res: LoginResponse, label: AttackLabel): void {
  attemptLog.unshift({
    attempt_id: res.attempt_id,
    created_at: new Date().toISOString(),
    identity_id: res.identity_id,
    name: res.name,
    attack_label: label,
    decision: res.decision,
    similarity: res.similarity,
    similarity_min: res.similarity_min,
    fake_probability: res.fake_probability,
    liveness_passed: res.liveness.passed,
    liveness_reason: res.liveness.reason,
    frames_received: res.frames_received,
  });
}

function sessionFor(token: string): SessionInfo {
  const s = sessions.get(token);
  if (!s) fail("invalid or expired session", 401);
  return s;
}

const mockLogin: Pick<typeof api, "loginChallenge" | "loginFrame" | "login" | "me" | "logout" | "attempts"> = {
  async loginChallenge(identityId: number): Promise<ChallengeResponse> {
    await sleep(250);
    scenarioError("challenge");
    const who = identities.find((i) => i.identity_id === identityId);
    if (!who) fail("identity not found", 404);
    const n = Math.random() < 0.5 ? 2 : 3;
    const res: ChallengeResponse = {
      challenge_id: randomId(),
      identity_id: who.identity_id,
      name: who.name,
      steps: shuffle(ALL_STEPS).slice(0, n),
      hold_frontal_s: 1.5,
      step_seconds: 2.5,
      capture_interval_ms: 200,
      max_frames: 48,
      expires_in: 60,
    };
    challenges.set(res.challenge_id, { res, expiresAt: Date.now() + res.expires_in * 1000, frames: [], arrivedAt: [] });
    return res;
  },

  async loginFrame(challengeId, frame): Promise<void> {
    const pending = challenges.get(challengeId);
    if (!pending) fail("unknown or already used challenge");
    pending.frames.push(frame);
    pending.arrivedAt.push(Date.now());
  },

  async login(challengeId, identityId, attackLabel = "unlabeled"): Promise<LoginResponse> {
    await sleep(900);
    scenarioError("login");
    const pending = challenges.get(challengeId);
    if (!pending) fail("unknown or already used challenge");
    challenges.delete(challengeId); // single use
    if (Date.now() > pending.expiresAt) fail("challenge expired; request a new one", 410);
    const ch = pending.res;
    if (ch.identity_id !== identityId) fail("Challenge was issued for a different identity");
    const { frames } = pending;
    const ts = pending.arrivedAt.map((t) => t - pending.arrivedAt[0]);

    const thresholds = { t_sim: T_SIM, t_fake: T_FAKE };
    const attempt_id = nextAttempt++;
    const base = {
      attempt_id,
      identity_id: ch.identity_id,
      name: ch.name,
      thresholds,
      frames_received: ts.length,
      timestamps_ms: ts,
    };

    const forced = getMockScenario();
    if (ts.length === 0 || forced === "no_face") {
      const res: LoginResponse = {
        ...base,
        decision: "NO_FACE",
        similarity: null,
        similarity_min: null,
        fake_probability: null,
        liveness: {
          passed: false,
          reason: "no face found in any frame",
          started_frontal: false,
          steps: ch.steps.map((step) => ({ step, passed: false, frame_index: null, peak_deg: null })),
          yaw: [],
          pitch: [],
          frame_motion: null,
          yaw_threshold_deg: YAW_T,
          pitch_threshold_deg: PITCH_T,
        },
        frames_with_face: 0,
        best_frame_index: null,
        face_box: null,
        session_token: null,
        warnings: ts.length === 0 ? ["no frames received"] : [`no face in ${ts.length} of ${ts.length} frames`],
        timings_ms: { decode: 0, total: 1.2 },
      };
      recordAttempt(res, attackLabel);
      return res;
    }

    // Decide what the "user" physically did, then derive everything from that.
    type Plan = { performed: (ChallengeStep | null)[]; peak: number; motion: number; sim: number; simMin: number; pFake: number };
    let plan: Plan;
    const genuine = attackLabel === "genuine" || attackLabel === "unlabeled";
    if (forced === "accept" || forced === "reject_liveness") {
      const performed: (ChallengeStep | null)[] = [...ch.steps];
      if (forced === "reject_liveness") performed[performed.length - 1] = null;
      plan = { performed, peak: 30, motion: 9.4, sim: 0.68, simMin: 0.55, pFake: 0.07 };
    } else if (forced === "reject_fake") {
      plan = { performed: [...ch.steps], peak: 28, motion: 8.6, sim: 0.57, simMin: 0.44, pFake: 0.95 };
    } else if (forced === "reject_mismatch") {
      plan = { performed: [...ch.steps], peak: 29, motion: 9.1, sim: 0.17, simMin: 0.09, pFake: 0.05 };
    } else if (genuine) {
      genuineCount += 1;
      const missOne = genuineCount % 4 === 0;
      const performed: (ChallengeStep | null)[] = [...ch.steps];
      if (missOne) performed[performed.length - 1] = null;
      plan = { performed, peak: 30, motion: 9.4, sim: 0.68, simMin: 0.55, pFake: 0.07 };
    } else if (attackLabel === "l1_print" || attackLabel === "l1_screen") {
      plan = {
        performed: ch.steps.map(() => null),
        peak: 0,
        motion: attackLabel === "l1_print" ? 0.6 : 1.1,
        sim: 0.61,
        simMin: 0.58,
        pFake: attackLabel === "l1_screen" ? 0.34 : 0.21,
      };
    } else if (attackLabel === "l2_replay") {
      // A recorded video of the user doing a different (fixed) sequence.
      const recorded: ChallengeStep[] = ["turn_right", "turn_left", "look_down"];
      const performed = ch.steps.map((s, k) => {
        const r = recorded[k % recorded.length];
        return r === s ? (recorded[(k + 1) % recorded.length] as ChallengeStep) : r;
      });
      plan = { performed, peak: 27, motion: 7.8, sim: 0.63, simMin: 0.49, pFake: 0.29 };
    } else {
      otherCount += 1;
      plan =
        otherCount % 2 === 1
          ? { performed: [...ch.steps], peak: 28, motion: 8.6, sim: 0.57, simMin: 0.44, pFake: 0.93 }
          : { performed: [...ch.steps], peak: 29, motion: 9.1, sim: 0.17, simMin: 0.09, pFake: 0.05 };
    }

    const { yaw, pitch } = synthTrace(ts, ch, plan.performed, plan.peak);
    const steps = evaluateSteps(ch.steps, yaw, pitch, ts, ch);
    const frontalFrames = ts.filter((t) => t < ch.hold_frontal_s * 1000).length;
    const started_frontal = frontalFrames > 0 && yaw.slice(0, frontalFrames).every((v, i) => Math.abs(v) < 10 && Math.abs(pitch[i]) < 10);
    const firstFail = steps.find((s) => !s.passed);
    const staticFace = plan.motion < MIN_MOTION;
    const outOfOrder = attackLabel === "l2_replay";
    let reason: string | null = null;
    if (!started_frontal) reason = "did not start facing the camera";
    else if (staticFace) reason = `no head movement (frame motion ${plan.motion.toFixed(1)} < ${MIN_MOTION.toFixed(1)}); possible photo`;
    else if (firstFail && outOfOrder) reason = `movements out of order: '${STEP_WORD[firstFail.step]}' not seen when expected`;
    else if (firstFail) {
      const thr = stepAxis(firstFail.step).axis === "yaw" ? YAW_T : PITCH_T;
      reason = `step '${STEP_WORD[firstFail.step]}' not completed (peak ${Math.abs(firstFail.peak_deg ?? 0).toFixed(1)}° < ${thr}°)`;
    }
    const liveness: LivenessResult = {
      passed: reason === null,
      reason,
      started_frontal,
      steps,
      yaw,
      pitch,
      frame_motion: plan.motion,
      yaw_threshold_deg: YAW_T,
      pitch_threshold_deg: PITCH_T,
    };

    const best = bestFrame(yaw, pitch);
    const sim = round1(plan.sim * 1000 + noise(15)) / 1000;
    const simMin = Math.min(sim, round1(plan.simMin * 1000 + noise(15)) / 1000);
    const pFake = Math.min(0.99, Math.max(0.01, plan.pFake + noise(0.02)));
    // Same order as backend/app/ml/login.py: fake -> mismatch -> liveness -> accept.
    let decision: Decision;
    if (pFake >= T_FAKE) decision = "REJECT_FAKE";
    else if (simMin < T_SIM) decision = "REJECT_MISMATCH";
    else if (!liveness.passed) decision = "REJECT_LIVENESS";
    else decision = "ACCEPT";

    const warnings: string[] = [];
    if (ts.length >= ch.max_frames) warnings.push(`frame cap reached (${ch.max_frames})`);
    if (decision === "REJECT_FAKE") warnings.push("fake probability above threshold on a frontal frame");

    const session_token = decision === "ACCEPT" ? randomId() : null;
    const res: LoginResponse = {
      ...base,
      decision,
      similarity: sim,
      similarity_min: simMin,
      fake_probability: pFake,
      liveness,
      frames_with_face: ts.length,
      best_frame_index: best,
      face_box: await centeredBox(frames[best]),
      session_token,
      warnings,
      timings_ms: {
        decode: round1(ts.length * 1.9),
        detect: round1(ts.length * 31.5),
        pose: round1(ts.length * 4.2),
        embed: round1(ts.length * 18.7),
        fake: 192.4,
        total: round1(ts.length * 56.3 + 192.4),
      },
    };
    if (session_token) {
      sessions.set(session_token, {
        identity_id: ch.identity_id,
        name: ch.name,
        logged_in_at: new Date().toISOString(),
        attempt_id,
        similarity: sim,
        fake_probability: pFake,
      });
      saveSessions();
    }
    recordAttempt(res, attackLabel);
    return res;
  },

  async me(token: string): Promise<SessionInfo> {
    await sleep(120);
    scenarioError("me");
    return { ...sessionFor(token) };
  },

  async logout(token: string): Promise<void> {
    await sleep(120);
    sessions.delete(token);
    saveSessions();
  },

  async attempts(limit = 50): Promise<AttemptRecord[]> {
    await sleep(150);
    scenarioError("attempts");
    return attemptLog.slice(0, limit).map((a) => ({ ...a }));
  },
};

export const mockApi: typeof api = {
  async health(): Promise<HealthResponse> {
    await sleep(150);
    scenarioError("health");
    return {
      status: "ok",
      models_loaded: true,
      device: "cpu",
      verifier: "buffalo_l (mock)",
      detector: "Deep-Fake-Detector-v2 (mock)",
    };
  },

  async identities(): Promise<Identity[]> {
    await sleep(200);
    scenarioError("identities");
    return identities.map((i) => ({ ...i }));
  },

  async deleteIdentity(id: number): Promise<void> {
    await sleep(200);
    scenarioError("delete");
    const idx = identities.findIndex((i) => i.identity_id === id);
    if (idx < 0) fail("identity not found", 404);
    identities.splice(idx, 1);
  },

  async enroll(name: string, files: Blob[]): Promise<EnrollResponse> {
    await sleep(700);
    scenarioError("enroll");
    const trimmed = name.trim();
    if (!trimmed) fail("name must not be empty");
    if (files.length === 0) fail("at least one image is required");
    if (identities.some((i) => i.name.toLowerCase() === trimmed.toLowerCase())) {
      fail(`identity '${trimmed}' already exists`, 409);
    }
    const rejected: RejectedImage[] = [];
    const sc = getMockScenario();
    if (sc === "enroll_rejected") {
      const all = files.map((_, index) => ({ index, reason: index % 2 ? "flagged as fake (p=0.94)" : "no face detected" }));
      throw new ApiError("no image accepted", { kind: "http", status: 400, rejected: all });
    }
    if (sc === "enroll_partial" && files.length >= 2) {
      rejected.push({ index: 0, reason: "no face detected" });
      if (files.length >= 3) rejected.push({ index: files.length - 1, reason: "flagged as fake (p=0.94)" });
    }
    files.forEach((f, index) => {
      if (rejected.some((r) => r.index === index)) return;
      const n = fileName(f);
      if (n.includes("noface")) rejected.push({ index, reason: "no face detected" });
      else if (n.includes("fake")) rejected.push({ index, reason: "image judged fake (p_fake=0.93)" });
    });
    if (sc !== "enroll_partial" && files.length >= 5 && !rejected.some((r) => r.index === files.length - 1)) {
      rejected.push({ index: files.length - 1, reason: "face too small (42 px < 60 px)" });
    }
    const used = files.length - rejected.length;
    if (used === 0) throw new ApiError("no image accepted", { kind: "http", status: 400, rejected });
    const identity: Identity = {
      identity_id: nextId++,
      name: trimmed,
      images_used: used,
      created_at: new Date().toISOString(),
    };
    identities.push(identity);
    return { identity_id: identity.identity_id, name: identity.name, images_used: used, rejected };
  },

  async verify(identityId: number, file: Blob): Promise<VerifyResponse> {
    await sleep(600);
    scenarioError("verify");
    if (!identities.some((i) => i.identity_id === identityId)) fail("identity not found", 404);
    const decision = pickDecision(file);
    const thresholds = { t_sim: T_SIM, t_fake: T_FAKE };
    const timings_ms = { decode: 4.1, detect: 38.6, embed: 21.3, fake: 64.9, total: 131.2 };
    if (decision === "NO_FACE") {
      return {
        decision,
        similarity: null,
        fake_probability: null,
        thresholds,
        face_box: null,
        warnings: ["no face detected in probe image"],
        timings_ms: { decode: 4.0, detect: 35.2, total: 39.5 },
      };
    }
    const face_box = await centeredBox(file);
    const values: Record<Exclude<VerifyDecision, "NO_FACE">, [number, number, string[]]> = {
      ACCEPT: [0.71, 0.06, []],
      REJECT_FAKE: [0.64, 0.91, ["fake probability above threshold"]],
      REJECT_MISMATCH: [0.12, 0.08, ["multiple faces detected; using the largest"]],
    };
    const [similarity, fake_probability, warnings] = values[decision];
    return { decision, similarity, fake_probability, thresholds, face_box, warnings, timings_ms };
  },

  async detect(file: Blob): Promise<DetectResponse> {
    await sleep(400);
    scenarioError("verify");
    const fake = fileName(file).includes("fake");
    return {
      fake_probability: fake ? 0.91 : 0.06,
      label: fake ? "fake" : "real",
      face_box: await centeredBox(file),
      warnings: [],
    };
  },
  ...mockLogin,
};
