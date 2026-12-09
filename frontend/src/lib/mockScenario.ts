// Dev-only (VITE_MOCK=1): force a decision or an error state so every screen can be shown
// without a backend. Pick one with `?mock=<scenario>` in the URL (persisted for the tab) or the
// "Mock scenario" picker in the corner of the mock UI. `?mock=auto` clears it.
//
// Never consulted outside mock mode: the real API client (api.ts) does not import this file.

export const MOCK_SCENARIOS = [
  { value: "auto", label: "Auto (default mock behaviour)" },
  { value: "accept", label: "Decision: ACCEPT" },
  { value: "reject_mismatch", label: "Decision: REJECT_MISMATCH" },
  { value: "reject_fake", label: "Decision: REJECT_FAKE" },
  { value: "reject_liveness", label: "Decision: REJECT_LIVENESS" },
  { value: "no_face", label: "Decision: NO_FACE" },
  { value: "offline", label: "Error: backend unreachable (all calls)" },
  { value: "network", label: "Error: network failure on submit" },
  { value: "expired", label: "Error: 410 challenge expired" },
  { value: "http400", label: "Error: 400 image too large" },
  { value: "http413", label: "Error: 413 file too large" },
  { value: "http415", label: "Error: 415 unsupported type" },
  { value: "http500", label: "Error: 500 internal error + request_id" },
  { value: "enroll_rejected", label: "Enroll: every image rejected" },
  { value: "enroll_partial", label: "Enroll: some images rejected" },
  { value: "camera_denied", label: "Camera: permission denied" },
  { value: "camera_notfound", label: "Camera: no camera" },
] as const;

export type MockScenario = (typeof MOCK_SCENARIOS)[number]["value"];

const KEY = "faceguard.mock_scenario";
const isScenario = (v: string | null): v is MockScenario => MOCK_SCENARIOS.some((s) => s.value === v);

/** Reads ?mock= once at startup and remembers it for the tab. */
function initial(): MockScenario {
  try {
    const q = new URLSearchParams(window.location.search).get("mock");
    if (isScenario(q)) {
      window.sessionStorage.setItem(KEY, q);
      return q;
    }
    const saved = window.sessionStorage.getItem(KEY);
    return isScenario(saved) ? saved : "auto";
  } catch {
    return "auto";
  }
}

let current: MockScenario = initial();

export function getMockScenario(): MockScenario {
  return current;
}

export function setMockScenario(s: MockScenario): void {
  current = s;
  try {
    window.sessionStorage.setItem(KEY, s);
  } catch {
    /* ignore */
  }
}
