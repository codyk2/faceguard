// Labels and helpers for the login liveness challenge.
import type { AttackLabel, ChallengeStep } from "../api";

export const STEP_SHORT: Record<ChallengeStep, string> = {
  turn_left: "Left",
  turn_right: "Right",
  look_up: "Up",
  look_down: "Down",
};

/** On-screen prompts. The preview is mirrored, so "your left" is also the screen's left. */
export const STEP_PROMPT: Record<ChallengeStep, { title: string; arrow: string; name: string }> = {
  turn_left: { title: "Turn your head to YOUR left", arrow: "←", name: "Turn left" },
  turn_right: { title: "Turn your head to YOUR right", arrow: "→", name: "Turn right" },
  look_up: { title: "Tilt your head UP", arrow: "↑", name: "Look up" },
  look_down: { title: "Tilt your head DOWN", arrow: "↓", name: "Look down" },
};

export function stepAxis(step: ChallengeStep): "yaw" | "pitch" {
  return step === "turn_left" || step === "turn_right" ? "yaw" : "pitch";
}

export const ATTACK_LABELS: { value: AttackLabel; label: string }[] = [
  { value: "unlabeled", label: "Unlabeled (default)" },
  { value: "genuine", label: "Genuine: live person" },
  { value: "l1_print", label: "L1: printed photo" },
  { value: "l1_screen", label: "L1: photo on a screen" },
  { value: "l2_replay", label: "L2: replayed video" },
  { value: "other", label: "Other" },
];

export const ATTACK_SHORT: Record<AttackLabel, string> = {
  unlabeled: "—",
  genuine: "genuine",
  l1_print: "L1 print",
  l1_screen: "L1 screen",
  l2_replay: "L2 replay",
  other: "other",
};
