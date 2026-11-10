# Parallax web app (frontend)

React, TypeScript and Vite single page app for the Parallax operator, annotator and admin screens. It talks
to the FastAPI backend described in `docs/CONTRACTS.md`, section 5, and to its WebSocket at `/ws`.

## Commands

```bash
npm install          # once
npm run dev          # dev server on http://localhost:5173, proxies /api, /ws and /metrics to localhost:8000
npm run build        # type-checks, then writes the production build to frontend/dist
npm run typecheck    # TypeScript only (tsc --noEmit)
npm test             # Vitest: keyboard-only run of the review screen, ten items per view
npm run preview      # serves the built dist on port 4173 with the same proxy
npm run mock         # mock backend on port 8000, for frontend work without the real backend
```

FastAPI serves `frontend/dist` at `/` in production. The build uses `base: "/"`, and every
client route (for example `/people/P3`) must fall back to `index.html`.

## Mock backend

`mock/server.mjs` uses only Node built-ins. It is for frontend development and screenshots only.

- Every endpoint in the contract table, with fixture data for four cameras, twelve identities
  across three days, six events, four cases with claims and hash-chained log records, activity
  summaries, a registry in the `Registry.list()` shape, and three evaluation runs.
- `POST /api/ask` returns a new answer case after a short delay; `POST /api/search` matches
  colour and garment words; acknowledge, correct and replay all respond.
- `GET /api/stream/{camera_id}` is a real MJPEG stream (`multipart/x-mixed-replace`) cycling
  six annotated frames. `GET /api/evidence/{ref}` serves crops (`crop_<n>`) and frames
  (`frame_<camera>_<k>`).
- `/ws` pushes `tracks` twice a second per camera, `metrics` every two seconds, and a new
  `event` every twenty seconds, with an `alert` for high severity ones.
- When `dist` exists it also serves the built app at `/`, so `npm run build && npm run mock`
  gives the full console on http://localhost:8000.

The placeholder images in `mock/fixtures` come from `python3 mock/make_fixtures.py` (Pillow).

## Layout

- `src/theme/themes.css`: the only place colours are written, three themes of semantic tokens;
  `src/theme/tokens.ts` names them and switches theme. See `docs/UI.md`. Fonts (Source Serif 4,
  IBM Plex Sans and Mono) are self hosted from `@fontsource` packages.
- `src/api.ts`: typed client and record types mirroring the contract, with the session token
  added to every request after sign in.
- `src/session.tsx`: sign in state and roles.
- `src/pages/Review.tsx`: the keyboard-driven annotation review screen; `Review.test.tsx` tests it.
- `src/useLive.ts`: one shared WebSocket with automatic reconnect; `useLive()` exposes the
  connection state, the latest message per topic and the latest tracks per camera, and
  `useLiveTopic()` subscribes to a topic.
- `src/cameras.tsx`: camera list and health, polled, shared by every screen.
- `src/components`: shared UI, the case explanation view, and the error boundary.
- `src/pages`: one file per screen; `src/pages/admin` holds the admin screens.

## What the frontend expects from the backend

These points are not fixed by the contract table; the client relies on them.

- Explanation sentences in `Case.explanation` are objects with `text` and `cites`, a list of
  `claim_id` values. `claims` and `citations` are accepted as aliases for `cites`.
- Acknowledging an event records the operator in `event.payload.acked_by`. The queue treats an
  event as acknowledged when that key is set.
- When an event opens a case, the case id is stored in `event.payload.case_id`.
- `GET /api/cases/{id}` returns `log` as records from `EventLog.records(case_id=...)`, with
  `seq, ts, kind, actor, case_id, payload, prev, hash`.
- Evidence and thumbnail refs are passed URL encoded in one path segment. If a ref can contain
  `/`, declare the route as `/api/evidence/{ref:path}`.
- `GET /api/registry` may return `Registry.list()` as is. A flat list of versions with
  `module`, `component` and `version` keys also works.
- An evaluation run has `run_id`, a time in `ts` (unix seconds) or `created_at`, and `suites`
  as a list or a dict by suite name. Each suite has `name`, `metrics`, `pass_marks` (strings
  such as `">=0.80"`), optional `passed`, `gate`, `regression` (metric deltas against the
  pinned version) and `pinned_version`.
- `GET /api/metrics/live` returns `fps` and `latency_ms` as objects keyed by camera id and by
  stage name, `tier_counts` keyed by tier name (for example `tier1`), and `queue` as a number
  or an object of counts.
- Identity `days` may be a count or a list of day strings; `outfits` may be a count or a list.
- The WebSocket `case` topic carries a full `Case`; `event` and `event_update` carry a full
  `Event`; `identity` carries an identity summary; `activity` carries an `ActivitySummary`.
