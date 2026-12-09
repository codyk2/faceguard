// Reusable webcam access: getUserMedia -> <video>, and canvas -> JPEG Blob capture.
//
// Captured frames are NOT mirrored (raw camera pixels). The preview may be mirrored with CSS
// (`.camera video { transform: scaleX(-1) }`) so it feels like a mirror; prompts shown over a
// mirrored preview should then speak in the user's frame ("turn to YOUR left" with a ← arrow,
// which is where their face moves on a mirrored screen).
//
// Dev-only: when VITE_MOCK=1 and the camera is unavailable or denied, a synthetic animated
// canvas is used as the video source so the capture loop can be exercised headlessly.
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { IS_MOCK } from "../client";
import { getMockScenario } from "./mockScenario";

export type CameraStatus = "idle" | "starting" | "ready" | "error";
export type CameraErrorKind = "unsupported" | "denied" | "notfound" | "other";

export interface CameraError {
  kind: CameraErrorKind;
  message: string;
}

export interface CaptureOptions {
  /** JPEG quality, 0-1. */
  quality?: number;
  /** Downscale so the frame is at most this wide (keeps aspect ratio). */
  maxWidth?: number;
}

export interface Camera {
  videoRef: RefObject<HTMLVideoElement | null>;
  status: CameraStatus;
  error: CameraError | null;
  /** True when the dev-only synthetic source is in use instead of a real camera. */
  synthetic: boolean;
  /**
   * Starts the camera; resolves null once frames are available, or the error. Safe to call
   * repeatedly. A start superseded by stop() resolves with kind "other" ("cancelled").
   */
  start: () => Promise<CameraError | null>;
  stop: () => void;
  /** Grabs the current frame as an unmirrored JPEG. Null if the camera is not ready. */
  captureFrame: (opts?: CaptureOptions) => Promise<Blob | null>;
}

export function describeCameraError(kind: CameraErrorKind, alternative?: string): string {
  const alt = alternative ? `, or ${alternative}` : "";
  switch (kind) {
    case "unsupported":
      return "Camera is not available in this browser (a secure context such as localhost is required).";
    case "denied":
      return `Camera permission was denied. Allow access in the browser${alt}.`;
    case "notfound":
      return "No camera was found on this device.";
    case "other":
      return "Could not start the camera.";
  }
}

function classify(e: unknown): CameraErrorKind {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "denied";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "notfound";
  return "other";
}

const CANCELLED: CameraError = { kind: "other", message: "Camera start was cancelled." };

const CONSTRAINTS: MediaStreamConstraints = {
  video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
  audio: false,
};

/** In mock mode, give up on a permission prompt nobody answers (headless checks). */
const MOCK_PERMISSION_TIMEOUT_MS = 4000;

function getStream(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    return Promise.reject(new DOMException("getUserMedia unavailable", "NotSupportedError"));
  }
  const p = navigator.mediaDevices.getUserMedia(CONSTRAINTS);
  if (!IS_MOCK) return p;
  return Promise.race([
    p,
    new Promise<MediaStream>((_, reject) =>
      setTimeout(() => reject(new DOMException("permission prompt timed out", "TimeoutError")), MOCK_PERMISSION_TIMEOUT_MS),
    ),
  ]);
}

/** Dev-only synthetic camera: an animated "face" drawn on a canvas, streamed via captureStream. */
function syntheticStream(): { stream: MediaStream; dispose: () => void } | null {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 480;
  const ctx = canvas.getContext("2d");
  if (!ctx || !("captureStream" in canvas)) return null;
  const t0 = performance.now();
  let raf = 0;
  const draw = () => {
    const t = (performance.now() - t0) / 1000;
    const g = ctx.createLinearGradient(0, 0, 0, 480);
    g.addColorStop(0, "#2b3240");
    g.addColorStop(1, "#151820");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 640, 480);
    const dx = Math.sin(t * 1.3) * 40;
    const dy = Math.sin(t * 0.9) * 18;
    ctx.fillStyle = "#c99a7b";
    ctx.beginPath();
    ctx.ellipse(320 + dx, 230 + dy, 95, 125, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#2a1d17";
    for (const ex of [-35, 35]) {
      ctx.beginPath();
      ctx.ellipse(320 + dx * 1.2 + ex, 205 + dy * 1.2, 11, 7, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.strokeStyle = "#7a4a3a";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(320 + dx * 1.2, 270 + dy * 1.2, 30, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
    ctx.fillStyle = "rgba(255,255,255,0.55)";
    ctx.font = "14px monospace";
    ctx.fillText(`synthetic camera (mock) t=${t.toFixed(1)}s`, 12, 466);
    raf = requestAnimationFrame(draw);
  };
  draw();
  const stream = canvas.captureStream(30);
  return {
    stream,
    dispose: () => {
      cancelAnimationFrame(raf);
      stream.getTracks().forEach((tr) => tr.stop());
    },
  };
}

function waitForFrames(video: HTMLVideoElement): Promise<void> {
  if (video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => {
      video.removeEventListener("loadedmetadata", done);
      video.removeEventListener("resize", done);
      resolve();
    };
    video.addEventListener("loadedmetadata", done);
    video.addEventListener("resize", done);
  });
}

export function useCamera(): Camera {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [status, setStatus] = useState<CameraStatus>("idle");
  const [error, setError] = useState<CameraError | null>(null);
  const [synthetic, setSynthetic] = useState(false);
  const streamRef = useRef<MediaStream | null>(null);
  const disposeRef = useRef<(() => void) | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  // Bumped by stop(); a start() that finishes after a newer stop()/start() discards its stream.
  const generation = useRef(0);

  const release = useCallback(() => {
    disposeRef.current?.();
    disposeRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    const video = videoRef.current;
    if (video) video.srcObject = null;
  }, []);

  const stop = useCallback(() => {
    generation.current += 1;
    release();
    setStatus("idle");
    setSynthetic(false);
  }, [release]);

  const start = useCallback(async (): Promise<CameraError | null> => {
    if (streamRef.current && videoRef.current?.videoWidth) return null;
    const gen = ++generation.current;
    release();
    setStatus("starting");
    setError(null);
    setSynthetic(false);

    let stream: MediaStream;
    let dispose: (() => void) | null = null;
    let isSynthetic = false;
    // Dev-only: ?mock=camera_denied / camera_notfound simulate a refused or missing camera.
    const forced = IS_MOCK ? getMockScenario() : null;
    if (forced === "camera_denied" || forced === "camera_notfound") {
      await new Promise((r) => setTimeout(r, 300));
      if (gen !== generation.current) return CANCELLED;
      const kind: CameraErrorKind = forced === "camera_denied" ? "denied" : "notfound";
      const err = { kind, message: describeCameraError(kind) };
      setError(err);
      setStatus("error");
      return err;
    }
    try {
      stream = await getStream();
    } catch (e) {
      const synth = IS_MOCK ? syntheticStream() : null;
      if (!synth) {
        if (gen !== generation.current) return CANCELLED;
        const kind = typeof navigator.mediaDevices?.getUserMedia === "function" ? classify(e) : "unsupported";
        const err = { kind, message: describeCameraError(kind) };
        setError(err);
        setStatus("error");
        return err;
      }
      stream = synth.stream;
      dispose = synth.dispose;
      isSynthetic = true;
    }

    if (gen !== generation.current) {
      dispose?.();
      stream.getTracks().forEach((t) => t.stop());
      return CANCELLED;
    }
    streamRef.current = stream;
    disposeRef.current = dispose;
    const video = videoRef.current;
    if (!video) {
      release();
      const err: CameraError = { kind: "other", message: "Camera preview is not mounted." };
      setError(err);
      setStatus("error");
      return err;
    }
    video.srcObject = stream;
    video.play().catch(() => undefined);
    await waitForFrames(video);
    if (gen !== generation.current) return CANCELLED;
    setSynthetic(isSynthetic);
    setStatus("ready");
    return null;
  }, [release]);

  const captureFrame = useCallback(async (opts: CaptureOptions = {}): Promise<Blob | null> => {
    const { quality = 0.92, maxWidth } = opts;
    const video = videoRef.current;
    if (!video || !video.videoWidth) return null;
    const scale = maxWidth && video.videoWidth > maxWidth ? maxWidth / video.videoWidth : 1;
    const canvas = canvasRef.current ?? (canvasRef.current = document.createElement("canvas"));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    // Drawn as-is: the CSS mirror on the preview does not affect the captured pixels.
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob((b) => resolve(b), "image/jpeg", quality));
  }, []);

  // Release the camera when the owning component unmounts.
  useEffect(() => {
    const gen = generation;
    return () => {
      gen.current += 1;
      release();
    };
  }, [release]);

  return { videoRef, status, error, synthetic, start, stop, captureFrame };
}
