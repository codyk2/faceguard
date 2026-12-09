// One place that turns any thrown error into a readable alert. Never shows a stack trace.
import { ApiError, UNREACHABLE_MESSAGE } from "../api";

interface Props {
  /** Short context, e.g. "Enrollment failed." */
  title: string;
  error: unknown;
  /** Re-runs the failed action (shown as "Retry" / "Try again"). */
  onRetry?: () => void;
  /** For an expired challenge: starts a fresh one. Falls back to onRetry. */
  onRestart?: () => void;
  disabled?: boolean;
}

export default function ErrorAlert({ title, error, onRetry, onRestart, disabled }: Props) {
  const api = error instanceof ApiError ? error : null;
  const network = api?.kind === "network";
  const expired = api?.kind === "http" && api.status === 410;
  const message = error instanceof Error ? error.message : String(error);

  let head = title;
  let body: string = message;
  if (network) {
    head = "Server unreachable.";
    body = UNREACHABLE_MESSAGE;
  } else if (expired) {
    head = "Challenge timed out.";
    body = "The head-movement challenge expired before the frames arrived. Start a new one to try again.";
  }

  const restart = onRestart ?? onRetry;
  const action = expired && restart ? { label: "Start a new challenge", fn: restart } : onRetry ? { label: network ? "Retry" : "Try again", fn: onRetry } : null;

  return (
    <div className={`alert alert-error alert-rich${network ? " alert-network" : ""}`} role="alert" data-testid="error-alert">
      <div className="alert-text">
        <div>
          <strong>{head}</strong> {body}
          {api?.kind === "http" && api.status !== null && !expired && <span className="alert-status"> HTTP {api.status}</span>}
        </div>
        {api?.requestId && (
          <div className="alert-meta">
            Request ID <code>{api.requestId}</code> (quote it when checking the backend log)
          </div>
        )}
        {api && api.rejected.length > 0 && (
          <ul className="alert-list">
            {api.rejected.map((r) => (
              <li key={r.index}>
                Image {r.index + 1}: {r.reason}
              </li>
            ))}
          </ul>
        )}
      </div>
      {action && (
        <button type="button" className="btn btn-secondary btn-sm" onClick={action.fn} disabled={disabled}>
          {action.label}
        </button>
      )}
    </div>
  );
}
