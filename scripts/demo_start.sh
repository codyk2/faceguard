#!/usr/bin/env bash
# One-command demo startup:  make demo      (stop with: make demo-stop)
#
#  1. Warns about apps that grab the webcam (Zoom, FaceTime, Photo Booth, Teams).
#  2. Starts the backend WITHOUT --reload (so saving a file mid-demo can't restart it)
#     and the frontend, in the background, logging to data/demo_*.log.
#     If they are already running, it reuses them.
#  3. Waits until the models are loaded, then runs `make preflight` (checks + warm-up).
#  4. Checks the face-swap model, leftover rehearsal volunteers and volunteer_fake files.
#  5. Opens Chrome at http://localhost:5173.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG="$ROOT/data"
if [ -t 1 ]; then G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; N=$'\033[0m'; else G=; Y=; R=; N=; fi
ok()   { printf '  %s✓%s %s\n' "$G" "$N" "$*"; }
warn() { printf '  %s!%s %s\n' "$Y" "$N" "$*"; }
fail() { printf '  %s✗%s %s\n' "$R" "$N" "$*"; }
up()   { curl -s -o /dev/null -m 2 -w '%{http_code}' "$1" | grep -q 200; }

echo "== FaceGuard demo startup =="

echo "1. Camera"
for app in "zoom.us" "FaceTime" "Photo Booth" "Microsoft Teams" "Teams"; do
  if pgrep -xq "$app"; then warn "$app is running: quit it so the browser can use the camera"; fi
done
ok "camera check done"

echo "2. Servers"
if up http://localhost:8000/api/health; then
  ok "backend already running on :8000 (reusing it)"
else
  (cd backend && nohup uv run uvicorn app.main:app --port 8000 >"$LOG/demo_backend.log" 2>&1 </dev/null &) >/dev/null 2>&1 </dev/null
  ok "backend starting (no auto-reload), log: data/demo_backend.log"
fi
if up http://localhost:5173; then
  ok "frontend already running on :5173 (reusing it)"
else
  (cd frontend && nohup npm run dev -- --port 5173 --strictPort >"$LOG/demo_frontend.log" 2>&1 </dev/null &) >/dev/null 2>&1 </dev/null
  ok "frontend starting, log: data/demo_frontend.log"
fi

printf '  waiting for models to load'
for _ in $(seq 1 120); do
  if curl -s -m 2 http://localhost:8000/api/health | grep -q '"models_loaded":true' && up http://localhost:5173; then
    break
  fi
  printf '.'; sleep 2
done
echo
if ! curl -s -m 2 http://localhost:8000/api/health | grep -q '"models_loaded":true'; then
  fail "backend not ready after 4 minutes; see data/demo_backend.log"; exit 1
fi
if curl -s -m 2 http://localhost:8000/api/health | grep -q 'swap head'; then
  ok "backend ready, swap detector ON"
else
  warn "backend ready, but the swap detector is OFF (unset FACEGUARD_SWAP_DETECTOR and restart)"
fi
up http://localhost:5173 && ok "frontend ready" || { fail "frontend not up; see data/demo_frontend.log"; exit 1; }

echo "3. Preflight (checks + warm-up)"
make -s preflight || { fail "preflight reported a FAIL (see above)"; exit 1; }

echo "4. Demo files"
[ -f data/models/inswapper_128.onnx ] && ok "face-swap model present (make volunteer-fake will work)" \
  || fail "data/models/inswapper_128.onnx missing: make volunteer-fake will not work"
for f in insight_36_3176236_1955-11-27_2007.jpg insight_89_39196689_1995-02-09_2015.jpg text2img_78_37791678_1961-01-08_1988.jpg; do
  [ -f "data/fakes/fake/$f" ] || warn "backup fake missing: $f"
done
ok "backup fakes checked"
EXTRA=$(sqlite3 data/faceguard.db "select name from identities where name not in ('George W Bush','Colin Powell','Tony Blair','Donald Rumsfeld','Gerhard Schroeder','Ariel Sharon','Hugo Chavez','Junichiro Koizumi','Jean Chretien','John Ashcroft','Cody Kandarian')" 2>/dev/null)
if [ -n "$EXTRA" ]; then
  warn "leftover enrolled people (delete them in the Identities tab before the demo):"
  echo "$EXTRA" | sed 's/^/      - /'
else
  ok "only the 10 LFW people and Cody are enrolled"
fi
LEFT=$(ls data/volunteer_fake 2>/dev/null | grep -v '^Cody_Kandarian$')
[ -n "$LEFT" ] && warn "old volunteer fakes in data/volunteer_fake/: $(echo $LEFT)" || ok "no old volunteer fakes"

echo "5. Browser"
open -a "Google Chrome" http://localhost:5173 2>/dev/null || open http://localhost:5173
ok "opened http://localhost:5173"

cat <<'EOF'

Ready. In Chrome: tick Test mode, do one practice login as Cody, then log out.
Face lit from the front, phone at full brightness, laptop on power.
Stop the servers afterwards with:  make demo-stop
EOF
