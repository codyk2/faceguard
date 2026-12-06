// Login session: the bearer token from an ACCEPTed face login, kept in sessionStorage
// (per tab, cleared when the tab closes) and validated with GET /api/me on load.
import { useCallback, useEffect, useState } from "react";
import type { SessionInfo } from "../api";
import { client } from "../client";

const KEY = "faceguard.session_token";

function readToken(): string | null {
  try {
    return window.sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

function writeToken(token: string | null): void {
  try {
    if (token) window.sessionStorage.setItem(KEY, token);
    else window.sessionStorage.removeItem(KEY);
  } catch {
    /* storage unavailable (private mode, disabled): the session just won't survive a reload */
  }
}

export interface SessionState {
  token: string | null;
  info: SessionInfo | null;
  /** True while a stored token is being checked with /me. */
  restoring: boolean;
  signIn: (token: string, info: SessionInfo) => void;
  signOut: () => Promise<void>;
}

export function useSession(): SessionState {
  const [token, setToken] = useState<string | null>(readToken);
  const [info, setInfo] = useState<SessionInfo | null>(null);
  const [restoring, setRestoring] = useState<boolean>(() => readToken() !== null);

  useEffect(() => {
    const stored = readToken();
    if (!stored) return;
    let alive = true;
    client
      .me(stored)
      .then((s) => {
        if (alive) setInfo(s);
      })
      .catch((e: unknown) => {
        if (!alive) return;
        // fetch() rejects with a TypeError only when the request never got a response
        // (network down). Any HTTP error (401 expired/unknown token, ...) drops the token.
        if (!(e instanceof TypeError)) {
          writeToken(null);
          setToken(null);
        }
      })
      .finally(() => {
        if (alive) setRestoring(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  const signIn = useCallback((t: string, s: SessionInfo) => {
    writeToken(t);
    setToken(t);
    setInfo(s);
    setRestoring(false);
    // Refresh from the server (authoritative logged_in_at); keep the local copy on failure.
    client
      .me(t)
      .then(setInfo)
      .catch(() => undefined);
  }, []);

  const signOut = useCallback(async () => {
    const t = token;
    writeToken(null);
    setToken(null);
    setInfo(null);
    if (t) {
      try {
        await client.logout(t);
      } catch {
        /* the token is gone locally either way */
      }
    }
  }, [token]);

  return { token, info: token ? info : null, restoring: token !== null && restoring, signIn, signOut };
}
