// Typed client. FROZEN: mirrors backend/app/schemas.py exactly.

import { readAdminToken } from "./lib/adminToken";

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

// ---- Login + liveness (see schemas.py for field docs)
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
  /** When each frame reached the server, in ms after the first. */
  timestamps_ms: number[];
}
export interface SessionInfo { identity_id: number; name: string; logged_in_at: string; attempt_id: number; similarity: number | null; fake_probability: number | null }
export interface AttemptRecord {
  attempt_id: number; created_at: string; identity_id: number | null; name: string | null; attack_label: AttackLabel;
  decision: Decision; similarity: number | null; similarity_min: number | null; fake_probability: number | null;
  liveness_passed: boolean; liveness_reason: string | null; frames_received: number;
}

const BASE = "/api";

const adminHeaders = (): HeadersInit => ({ "X-Admin-Token": readAdminToken() });

/** Shown whenever the backend cannot be reached at all. */
export const UNREACHABLE_MESSAGE = "Can't reach the FaceGuard server (is the backend running on :8000?)";

/**
 * Every failed call rejects with an ApiError.
 *  - kind "network": the request never got a usable answer (fetch threw, or the Vite dev proxy
 *    answered 5xx with no JSON body because nothing is listening on :8000).
 *  - kind "http": the backend answered with an error status; `message` is its `detail` verbatim
 *    (a string, or `detail.message` when detail is an object).
 */
export class ApiError extends Error {
  readonly kind: "network" | "http";
  readonly status: number | null;
  /** Set on backend 500s ({"detail": "internal error", "request_id": ...}). */
  readonly requestId: string | null;
  /** Per-image reasons when an enrollment was rejected outright. */
  readonly rejected: RejectedImage[];

  constructor(
    message: string,
    opts: { kind: "network" | "http"; status?: number | null; requestId?: string | null; rejected?: RejectedImage[] },
  ) {
    super(message);
    this.name = "ApiError";
    this.kind = opts.kind;
    this.status = opts.status ?? null;
    this.requestId = opts.requestId ?? null;
    this.rejected = opts.rejected ?? [];
  }
}

function detailMessage(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI 422 validation errors: [{loc, msg, type}, ...]
    const msgs = detail
      .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : null))
      .filter((m): m is string => !!m);
    return msgs.length ? msgs.join("; ") : JSON.stringify(detail);
  }
  if (detail && typeof detail === "object") {
    const m = (detail as { message?: unknown }).message;
    return typeof m === "string" ? m : JSON.stringify(detail);
  }
  return null;
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* not json */
    }
    const b = (body && typeof body === "object" ? body : {}) as { detail?: unknown; request_id?: unknown };
    const hasDetail = b.detail !== undefined;
    // The Vite proxy answers 500/502/503/504 with an empty body when the backend is down.
    if (!hasDetail && res.status >= 500) {
      throw new ApiError(UNREACHABLE_MESSAGE, { kind: "network", status: res.status });
    }
    const d = b.detail as { rejected?: RejectedImage[] } | undefined;
    throw new ApiError(detailMessage(b.detail) ?? (res.statusText || `HTTP ${res.status}`), {
      kind: "http",
      status: res.status,
      requestId: typeof b.request_id === "string" || typeof b.request_id === "number" ? String(b.request_id) : null,
      rejected: d && typeof d === "object" && Array.isArray(d.rejected) ? d.rejected : [],
    });
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

/** fetch() that turns "could not connect" into an ApiError instead of a bare TypeError. */
function request(url: string, init?: RequestInit): Promise<Response> {
  return fetch(url, init).catch(() => {
    throw new ApiError(UNREACHABLE_MESSAGE, { kind: "network" });
  });
}

export const api = {
  health: () => request(`${BASE}/health`).then(handle<HealthResponse>),
  identities: () => request(`${BASE}/identities`).then(handle<Identity[]>),
  deleteIdentity: (id: number) => request(`${BASE}/identities/${id}`, { method: "DELETE", headers: adminHeaders() }).then(handle<void>),
  enroll: (name: string, files: Blob[]) => {
    const fd = new FormData();
    fd.append("name", name);
    files.forEach((f, i) => fd.append("files", f, (f as File).name ?? `img${i}.jpg`));
    return request(`${BASE}/enroll`, { method: "POST", body: fd, headers: adminHeaders() }).then(handle<EnrollResponse>);
  },
  verify: (identityId: number, file: Blob) => {
    const fd = new FormData();
    fd.append("identity_id", String(identityId));
    fd.append("file", file, (file as File).name ?? "probe.jpg");
    return request(`${BASE}/verify`, { method: "POST", body: fd }).then(handle<VerifyResponse>);
  },
  detect: (file: Blob) => {
    const fd = new FormData();
    fd.append("file", file, (file as File).name ?? "probe.jpg");
    return request(`${BASE}/detect`, { method: "POST", body: fd }).then(handle<DetectResponse>);
  },
  loginChallenge: (identityId: number) => {
    const fd = new FormData();
    fd.append("identity_id", String(identityId));
    return request(`${BASE}/login/challenge`, { method: "POST", body: fd }).then(handle<ChallengeResponse>);
  },
  /** Send one frame as soon as it is captured: the server times it by when it arrives. */
  loginFrame: (challengeId: string, frame: Blob, index: number) => {
    const fd = new FormData();
    fd.append("challenge_id", challengeId);
    fd.append("file", frame, `frame${String(index).padStart(2, "0")}.jpg`);
    return request(`${BASE}/login/frame`, { method: "POST", body: fd }).then(handle<void>);
  },
  login: (challengeId: string, identityId: number, attackLabel: AttackLabel = "unlabeled") => {
    const fd = new FormData();
    fd.append("challenge_id", challengeId);
    fd.append("identity_id", String(identityId));
    fd.append("attack_label", attackLabel);
    return request(`${BASE}/login`, { method: "POST", body: fd }).then(handle<LoginResponse>);
  },
  me: (token: string) => request(`${BASE}/me`, { headers: { Authorization: `Bearer ${token}` } }).then(handle<SessionInfo>),
  logout: (token: string) => request(`${BASE}/logout`, { method: "POST", headers: { Authorization: `Bearer ${token}` } }).then(handle<void>),
  attempts: (limit = 50) => request(`${BASE}/attempts?limit=${limit}`, { headers: adminHeaders() }).then(handle<AttemptRecord[]>),
};
