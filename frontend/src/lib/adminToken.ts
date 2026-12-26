// The backend's admin token, needed to enroll, delete and read the attempt log.
// Kept in sessionStorage: per tab, cleared when the tab closes.
const KEY = "faceguard.admin_token";

export function readAdminToken(): string {
  try {
    return window.sessionStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
}

export function writeAdminToken(token: string): void {
  try {
    if (token) window.sessionStorage.setItem(KEY, token);
    else window.sessionStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: admin actions will be refused */
  }
}
