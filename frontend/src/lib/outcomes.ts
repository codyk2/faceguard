import type { Decision } from "../api";

export type Tone = "ok" | "bad" | "warn" | "neutral";

/**
 * The assignment's three required outcomes. Every backend decision maps onto one of them,
 * except NO_FACE, which is "try again" rather than a verdict.
 */
export const OUTCOMES: Record<Decision, { label: string; tone: Tone }> = {
  ACCEPT: { label: "Accept", tone: "ok" },
  REJECT_MISMATCH: { label: "Reject: wrong person", tone: "bad" },
  REJECT_FAKE: { label: "Reject: suspected fake or spoof", tone: "bad" },
  REJECT_LIVENESS: { label: "Reject: suspected fake or spoof", tone: "bad" },
  NO_FACE: { label: "No usable face, try again", tone: "warn" },
};

