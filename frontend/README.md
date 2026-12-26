# FaceGuard frontend

React + TypeScript + Vite. See the [main README](../README.md) for the full project.

```bash
npm install
npm run dev        # http://localhost:5173, proxies /api to the backend on :8000
npm run dev:mock   # no backend needed: src/mock.ts returns canned results
npm run build      # type-check and build to dist/
npm run lint
```

- `src/pages/`: Log in (challenge-response face login), Enroll, Verify, Identities
- `src/api.ts`: types that mirror the backend contract in `../DESIGN.md`
- `src/lib/camera.ts`: webcam capture; `src/lib/liveness.ts`: challenge prompts and labels
