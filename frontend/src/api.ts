// Typed client. FROZEN: mirrors backend/app/schemas.py exactly.

export type Decision = "ACCEPT" | "REJECT_FAKE" | "REJECT_MISMATCH" | "NO_FACE" | "REJECT_LIVENESS";

export interface FaceBox { x1: number; y1: number; x2: number; y2: number; score: number }
export interface Thresholds { t_sim: number; t_fake: number }
export interface HealthResponse { status: string; models_loaded: boolean; device: string; verifier: string; detector: string }
export interface RejectedImage { index: number; reason: string }
export interface EnrollResponse { identity_id: number; name: string; images_used: number; rejected: RejectedImage[] }
export interface Identity { identity_id: number; name: string; images_used: number; created_at: string }
export interface VerifyResponse {
  decision: Decision;
  similarity: number | null;
  fake_probability: number | null;
  thresholds: Thresholds;
  face_box: FaceBox | null;
  warnings: string[];
  timings_ms: Record<string, number>;
}
export interface DetectResponse { fake_probability: number | null; label: string | null; face_box: FaceBox | null; warnings: string[] }

// ---- Milestone 2: login + liveness (see schemas.py for field docs)
export type ChallengeStep = "turn_left" | "turn_right" | "look_up" | "look_down";
export type AttackLabel = "unlabeled" | "genuine" | "l1_print" | "l1_screen" | "l2_replay" | "other";
export interface ChallengeResponse {
  challenge_id: string; identity_id: number; name: string; steps: ChallengeStep[];
  hold_frontal_s: number; step_seconds: number; capture_interval_ms: number; max_frames: number; expires_in: number;
}
export interface LivenessStep { step: ChallengeStep; passed: boolean; frame_index: number | null; peak_deg: number | null }
export interface LivenessResult {
  passed: boolean; reason: string | null; started_frontal: boolean; steps: LivenessStep[];
  yaw: (number | null)[]; pitch: (number | null)[]; frame_motion: number | null;
  yaw_threshold_deg: number; pitch_threshold_deg: number;
}
export interface LoginResponse {
  decision: Decision; attempt_id: number; identity_id: number; name: string;
  similarity: number | null; similarity_min: number | null; fake_probability: number | null;
  liveness: LivenessResult; thresholds: Thresholds; frames_received: number; frames_with_face: number;
  best_frame_index: number | null; face_box: FaceBox | null; session_token: string | null;
  warnings: string[]; timings_ms: Record<string, number>;
}
export interface SessionInfo { identity_id: number; name: string; logged_in_at: string; attempt_id: number; similarity: number | null; fake_probability: number | null }
export interface AttemptRecord {
  attempt_id: number; created_at: string; identity_id: number | null; name: string | null; attack_label: AttackLabel;
  decision: Decision; similarity: number | null; similarity_min: number | null; fake_probability: number | null;
  liveness_passed: boolean; liveness_reason: string | null; frames_received: number;
}

const BASE = "/api";

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    if (typeof detail === "string") throw new Error(detail);
    const d = detail as { message?: string; rejected?: RejectedImage[] };
    if (d && d.message) {
      const reasons = (d.rejected ?? []).map(r => `image ${r.index + 1}: ${r.reason}`).join("; ");
      throw new Error(reasons ? `${d.message} (${reasons})` : d.message);
    }
    throw new Error(JSON.stringify(detail));
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export const api = {
  health: () => fetch(`${BASE}/health`).then(handle<HealthResponse>),
  identities: () => fetch(`${BASE}/identities`).then(handle<Identity[]>),
  deleteIdentity: (id: number) => fetch(`${BASE}/identities/${id}`, { method: "DELETE" }).then(handle<void>),
  enroll: (name: string, files: Blob[]) => {
    const fd = new FormData();
    fd.append("name", name);
    files.forEach((f, i) => fd.append("files", f, (f as File).name ?? `img${i}.jpg`));
    return fetch(`${BASE}/enroll`, { method: "POST", body: fd }).then(handle<EnrollResponse>);
  },
  verify: (identityId: number, file: Blob) => {
    const fd = new FormData();
    fd.append("identity_id", String(identityId));
    fd.append("file", file, (file as File).name ?? "probe.jpg");
    return fetch(`${BASE}/verify`, { method: "POST", body: fd }).then(handle<VerifyResponse>);
  },
  detect: (file: Blob) => {
    const fd = new FormData();
    fd.append("file", file, (file as File).name ?? "probe.jpg");
    return fetch(`${BASE}/detect`, { method: "POST", body: fd }).then(handle<DetectResponse>);
  },
  loginChallenge: (identityId: number) => {
    const fd = new FormData();
    fd.append("identity_id", String(identityId));
    return fetch(`${BASE}/login/challenge`, { method: "POST", body: fd }).then(handle<ChallengeResponse>);
  },
  login: (challengeId: string, identityId: number, frames: Blob[], timestampsMs: number[], attackLabel: AttackLabel = "unlabeled") => {
    const fd = new FormData();
    fd.append("challenge_id", challengeId);
    fd.append("identity_id", String(identityId));
    frames.forEach((f, i) => fd.append("frames", f, `frame${String(i).padStart(2, "0")}.jpg`));
    fd.append("timestamps_ms", JSON.stringify(timestampsMs));
    fd.append("attack_label", attackLabel);
    return fetch(`${BASE}/login`, { method: "POST", body: fd }).then(handle<LoginResponse>);
  },
  me: (token: string) => fetch(`${BASE}/me`, { headers: { Authorization: `Bearer ${token}` } }).then(handle<SessionInfo>),
  logout: (token: string) => fetch(`${BASE}/logout`, { method: "POST", headers: { Authorization: `Bearer ${token}` } }).then(handle<void>),
  attempts: (limit = 50) => fetch(`${BASE}/attempts?limit=${limit}`).then(handle<AttemptRecord[]>),
};
