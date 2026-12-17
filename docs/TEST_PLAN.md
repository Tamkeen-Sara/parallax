# Parallax test plan

Version 1.0 draft, 17 December 2026, written for the FYDP G2 Mid Defense on 18 December 2026.
Commit `9938f92` on branch `fix/campus-multicam-pipeline`.

This file is a scaffold, not the final submitted text. The SRS (section 1.5) already lists
"Parallax Test Plan, version 1.0, December 2026" as a reference, so this document is what that
reference points to. Per the project's own writing rule, the text that goes into the FYP
report must be written by the team in their own words from the tables here, not pasted in,
because FYP documents must stay under 10 percent on the similarity and AI checks. Anything
below marked "planned, not yet implemented" is aspirational and must be presented that way, not
as a finished result.

## 1. Scope and test items

Parallax is tested on two lanes, because it answers two different questions.

**Lane A, software health.** Does the code work. Unit, integration and end-to-end tests,
interface and security checks, and (from today) a real code coverage number. Runs on every
push and nightly.

**Lane B, model and platform accuracy.** Does each component do its job well enough to trust.
One YAML suite per component in `configs/suites/`, scored against a pass mark and a pinned
baseline, feeding the release gate and the Model quality Grafana dashboard.

The test items are the twelve features of the SRS (section 4): footage ingestion and shared
perception (PER), anomaly detection and the cascade (M1), long-term re-identification (M2),
person search and reports (M3), the reasoning agent (AG), alerts (AL), the activity log and
analytics (AN), the annotation pipeline (ANN), training and the model registry (TR), evaluation
and monitoring (EV), users and access (USR), and scene normality with V-JEPA (JP). Every one of
their 96 numbered requirements is tested in [docs/TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md).

## 2. Test levels and tools

| Level | Tool | Exit criterion |
|---|---|---|
| Unit | pytest (backend), vitest (frontend) | Every test green on every push |
| Integration | pytest against SQLite and against PostgreSQL with pgvector (`test-postgres` CI job) | Both pass; the store interface behaves the same on either |
| End to end | the synthetic demo (`parallax demo run`), deterministic replay | Two runs give the same fingerprint (`tests/test_deterministic_replay.py`) |
| Coverage | pytest-cov (backend, line and branch), `@vitest/coverage-v8` (frontend) | See section 3 below: a floor is set from the first real measurement, never lowered |
| Interface | `scripts/ui_audit.py` (every page, every role), `scripts/frontend_perf.py` | No audit finding on any site; `tests/test_ui_audit.py`, `tests/test_frontend_perf.py` |
| Security | role and route tests, egress tests, secret handling tests | `tests/test_accounts.py`, `tests/test_campus_egress.py`, `tests/test_web_files.py`, `tests/test_groq_keys.py`. Injection test cases beyond role checks are planned, not yet written. |
| Performance and load | planned `perf-live` suite (`configs/suites/`, not yet created) | Not yet implemented. See section 9, Risks. |
| Recovery | restart tests, snapshot and restore | `tests/test_persistent_identities.py` (restart), `tests/test_ops.py::test_snapshot_and_restore_round_trip`. A 72-hour soak test is planned, not yet run. |

## 3. Coverage

Before 17 December 2026 no coverage figure existed: `pytest-cov` was not installed, and no
`.coverage` or `coverage.xml` file existed anywhere in the repository. That date's session
installed `pytest-cov` and ran the full suite with coverage instrumentation, first without
branch coverage, then (once the figures below were cross-checked) with it:

```
pytest -q --cov=parallax --cov-branch --cov-report=term --cov-report=xml:coverage.xml
```

Final, verified result on 17 December 2026: **889 passed, 3 skipped, 0 failed**, run once,
cleanly, with no test excluded by a deselect or ignore flag. 83.84 percent line coverage
(18,960 of 22,615 statements) and 73.4 percent branch coverage. Full run time 9 minutes 7
seconds. `coverage.xml` is written on every run and kept out of git as a generated artifact.

Two earlier readings from the same day were wrong and are recorded here, not quietly dropped,
because the project rule is that only checked results are reported. An early run excluded
`tests/test_alerts.py` and deselected one `tests/test_pipeline_routes.py` test with flags
carried over, unexamined, from an earlier stage of the same session; that run read 81.6 percent
and listed `admin_routes.py` and `alert_routes.py` as 30 and 36 percent. Re-running without
those flags showed both files were already at 86 percent; the exclusions had hidden real,
passing tests, not covered gaps. The actual weak files were `pipeline_routes.py` and
`annotate_cmd.py`, and work went there instead:

| File | Before | After | What changed |
|---|---|---|---|
| `parallax/api/admin_routes.py` | 86% (always; 30% was a measurement error) | 86% | no change needed |
| `parallax/api/alert_routes.py` | 86% (always; 36% was a measurement error) | 86% | no change needed |
| `parallax/api/pipeline_routes.py` | 51% | 81% | 9 new tests: a 409 on a second concurrent job, a failed job recorded with its error, an unknown job id as 404, a bad numeric option as 400, CVAT not-configured, reachable, unreachable and 5xx-as-bad-gateway, CVAT push/pull input validation, CVAT clip listing by origin |
| `parallax/cli/annotate_cmd.py` | 32% | 50% | 7 new tests, all on the CLI wrapper's own error paths: an unknown task name, a bad flag combination, a missing `--answers` for a model-backed step, nothing decided yet at release, a weak password, an unknown annotation queue |

Two files stay near 0 percent by design, not by gap: `parallax/demo/synthetic.py` (the synthetic
footage renderer, which real-model tests correctly never call) and
`parallax/pipelines/data/grounded_sam2_kaggle.py` (a Kaggle-only notebook helper that only runs
inside a Kaggle kernel).

While investigating the full-suite run, one further, real defect surfaced and was fixed; both
are in [docs/DEFECT_LOG.md](DEFECT_LOG.md) as D-21 and D-22. D-21: a pipeline job's status could
read "done" before its `pipeline.job_finished` log entry existed, because the background thread
that runs the job flipped its status before writing the log entry; fixed by writing the log
entry first. D-22: `tests/test_alerts.py`'s push-notification test depended, without knowing it,
on no other test having already loaded this machine's real `.env` file (which can set
`PARALLAX__ALERTS__FCM_PROJECT_ID` for actual deployment); fixed by having that test's fixture
clear the two relevant environment variables around its own `Context.load`, rather than by
assuming an empty environment.

**Frontend.** `@vitest/coverage-v8` is now installed and wired into `frontend/vitest.config.ts`
and a `npm run coverage` script. Measured baseline, 14 test files, all passing: 35.23 percent
statements, 69.32 percent branches, 50.32 percent functions, 35.23 percent lines. `.github/workflows/ci.yml`'s
`web` job runs `npm run coverage` in place of `npm test`.

Per the guide this project wrote for itself on 15 December 2026: the right order is to measure
first, then set the floor at the measured value, and only raise it afterwards, never to invent
a target first. Following that rule exactly: **the backend coverage floor is set at 80 percent**,
a few points below the measured 83.84, so routine variance does not fail a push, while a real
drop still would; **the frontend floors** are set a few points below its own measured baseline
(30/65/45/30 percent for statements/branches/functions/lines; see the comment in
`vitest.config.ts`). `.github/workflows/ci.yml`'s `test` job now runs pytest with
`--cov=parallax --cov-fail-under=80`, so a future push that drops coverage below the floor
fails the build. The run also writes `coverage.xml`, and `scripts/push_coverage.py` (with its
own test in `tests/test_eval_metrics.py`) pushes the real percentage to the Pushgateway as
`parallax_test_coverage_percent`, read by a new panel on the Model quality Grafana dashboard
(`configs/monitoring/grafana/dashboards/parallax_model_quality.json`). The CI step that pushes
it only runs when a `PARALLAX_PUSHGATEWAY_URL` repository secret is set, which it is not yet on
this repository, so the push itself is wired and tested but has not yet run against a real,
reachable Pushgateway outside this machine; running it locally against the lab workstation's own
instance is the next concrete step once that instance is started.

### 3.1 Coverage is not the same question as quality

A line coverage number answers one question only: did this line run at least once during the
suite. It says nothing about whether the right values were asserted, whether a wrong result
would have been caught, or whether the failure paths work, not only the success path. Three
things in this project's suite answer the harder question, and none of them is invented for this
document; each is something that was actually done.

**Branch coverage, not only line coverage.** `--cov-branch` is now part of every coverage run
(backend) and the frontend's v8 provider measures branches natively. A line can run while only
one of its branches ever does (an `if`/`else` where the `else` never executes), and that is
exactly the gap line coverage alone hides. The backend's branch rate, 73.4 percent, is lower than
its line rate, 83.84 percent, which is itself informative: it says a meaningful share of
conditional logic has an untested side.

**Tests that target the failure paths, not only the success path.** Every test added in this
session on `pipeline_routes.py` and `annotate_cmd.py` was chosen because it was a branch the
existing suite did not reach, not because it was easy to write. Concretely: a second job of the
same kind started while one is already running (409, not a crash or a silent queue), a job whose
function raises being recorded as `failed` with its error message rather than losing the
exception, an unknown job id and a non-numeric query option, CVAT reported as not configured,
reachable, unreachable and returning a server error (four different `cvat state` answers, not
one), a CLI command given no `--answers` for a step that needs them, a release command asked to
publish nothing, a weak password rejected before any account is created, and an annotation queue
name that does not exist. Each test asserts not just an exit code but the specific message the
operator or CLI user would see, and, where it matters, that no file or record was written on the
failure path (`test_run_reports_a_backend_error_building_a_model_step_with_no_answers` checks
this explicitly).

**Fixing defects coverage work surfaces, not just reporting the number.** D-21 and D-22 above
were found by taking a reproducible test failure seriously instead of retrying it or excluding
it, which is the same instinct this project's own defect log already follows. A flaky test is
itself a quality signal: the two flaky tests fixed today were masking a real ordering bug in
production code (D-21) and a real test-isolation gap (D-22), not just test noise.

**Recommended next step, not yet done: mutation testing.** Line and branch coverage both answer
"did this code run," never "would a bug here be caught." Mutation testing answers that: a tool
(`mutmut` for this backend, `stryker-mutator` for the frontend) changes the code in small ways
(flips a comparison, deletes a line, changes a constant) and checks whether any test fails; a
mutant that survives means no test would catch that specific bug. This is expensive to run on
every push, so the honest recommendation is a periodic job (nightly or weekly), not a merge
gate, read by the team the way the Model quality dashboard already is, rather than a number
reported as part of this coverage section before it has actually been run.

## 4. Entry and exit criteria

Entry: the code builds, `pip install -e '.[serve,dev]'` and `cd frontend && npm install`
succeed, and the lab GPU workstation has not restarted since its drivers were last known good
(hard constraint on this machine; see CLAUDE.md).

Exit, per suite: the pass marks and `pass_mark_reasons` already written into 9 of the 11 files
in `configs/suites/` (all but `live_monitors.yaml` and `mtmc_demo.yaml`, which have none yet).
Exit for a release: every High-priority requirement in the traceability matrix is Tested, every
Lane A suite is green, and the release gate (`tests/test_eval_runner.py::test_gate_refuses_without_evidence`)
has not been bypassed.

## 5. Environment

| Environment | Used for |
|---|---|
| Lab GPU workstation (Windows, NVIDIA GPU, CUDA 12) | The real platform, real RF-DETR/RTMPose/CLIP-ReID, campus batch jobs, performance baselines |
| Laptop (CPU only) | Development, reduced frame rate, no pose, development-only performance figures |
| Kaggle | Public-data training and evaluation only. Campus batch jobs run only on the lab GPU workstation (18 December 2026 decision, which withdraws the 15 December 2026 decision that had allowed campus batch jobs on Kaggle) |
| GitHub Actions CI | `test` job (SQLite), `test-postgres` job (PostgreSQL with pgvector), `web` job (frontend build and test) |

CI today cannot fail a push on an evaluation regression: `.github/workflows/ci.yml` runs
`parallax eval run --all || true`. This is a real, named gap (defect-log style), not hidden;
fixing it (drop the `|| true`, or route it through a dedicated `change` mode) is next work, not
done yet.

## 6. Test data

Public datasets (Market-1501, Celeb-reID, CHIRLA, MEVID, Avenue, Le2i, PA-100K, RSTPReid, MEVA)
for Lane B gate suites, scored on their own official protocols. Site A (MEVA, public) and site B
(CHIRLA, public) for full-pipeline reproductions. Campus footage (site `campus_gpu`) for the
pilot: only 2 to 3 campus videos (D001, D006, and the partially covered CR2 18 September
recording) are annotated as of 17 December 2026, so campus accuracy is reported as a pilot with
counts, never pooled with public-data numbers, and D004 (room CR5) stays held out: it is used
only for schema and display checks, never to tune a threshold.

## 7. Traceability

[docs/TRACEABILITY_MATRIX.md](TRACEABILITY_MATRIX.md): all 96 SRS requirement ids
(`FR-<feature>-<n>`, `NFR-<area>-<n>`), each mapped to the real test file or suite that verifies
it, with a status of Tested, Partial or Planned and the reason for any gap. Summary: 79 Tested
(82.3 percent), 9 Partial (9.4 percent), 8 Planned (8.3 percent).

## 8. Evidence

- [results/README.md](../results/README.md): every results file in `results/`, what it holds,
  and the exact run id, Kaggle kernel or commit that produced it.
- `results/agent_meva_a.json`: the reasoning agent's real runs on the local Qwen3-8B model,
  including the replay-rate fix described in the defect log.
- `coverage.xml` and the terminal report from section 3 (83.84 percent line, 73.4 percent branch,
  regenerated on every CI run from today onward).
- [docs/DEFECT_LOG.md](DEFECT_LOG.md): 22 real, dated, fixed defects with their commits.
- Grafana dashboard JSON and alert rules exist in `configs/monitoring/`, built and unit-tested
  (`4dfb247`, `dcc9516`, `1ffce6e`), but have never been started as running containers on this
  machine: Docker is not installed here, so there are no live dashboard screenshots to show yet.
  This is stated plainly rather than implied to exist.

## 9. Risks

- Campus ground truth is thin (2 to 3 annotated videos); campus accuracy numbers are a pilot,
  not a result, and must be presented that way.
- The shared lab GPU means perception throughput and the planned performance suite cannot run
  undisturbed whenever a training or batch job is also using it.
- The agent's evidential-soundness sample is small (11 and 13 sentences across two site-A
  runs); more real agent runs are needed before the number is trustworthy at scale.
- Several suites (`live_monitors`, `mtmc_demo`) have no `pass_mark_reasons` written yet, and
  `anomaly-avenue` and `anomaly-fall-le2i` depend entirely on public data, since campus has no
  labelled falls yet.
- CI cannot fail on an evaluation regression today (section 5): the `parallax eval run --all`
  step still ends in `|| true`, so a real accuracy regression could merge unnoticed until
  someone reads the dashboard by hand. Coverage no longer has this gap (it now has its own
  `--cov-fail-under=80` gate), but evaluation still does.
- The monitoring stack (Prometheus, Pushgateway, Grafana) is fully built and tested in isolation
  but has never been run end to end on this machine, so the live dashboards are unverified in
  practice, only in their component tests.

## 10. Schedule

1. Done today (17 December 2026): install `pytest-cov`, measure real coverage (section 3);
   build the traceability matrix and the defect log; write this scaffold; set and enforce an
   80 percent coverage floor in CI; add `parallax_test_coverage_percent` to the Pushgateway
   publisher and a panel for it on the Model quality dashboard, both with their own tests;
   add branch coverage (`--cov-branch`); install frontend coverage tooling and measure its
   baseline; write 16 new edge-case tests on `pipeline_routes.py` and `annotate_cmd.py`; find
   and fix two real defects (D-21, D-22) surfaced by taking a flaky test seriously instead of
   excluding it.
2. Before 18 December 2026 (mid defense): present this document's tables, not invented ones;
   be explicit about every Planned and Partial row rather than rounding up.
3. After the mid defense: drop `|| true` from the CI evaluation step; add a
   `PARALLAX_PUSHGATEWAY_URL` repository secret so the coverage push actually runs in CI, not
   only locally; write `pass_mark_reasons` for `live_monitors` and
   `mtmc_demo`; build the `perf-live` suite; start the monitoring stack once Docker (or a
   native alternative) is available on the lab workstation; close the FR-M1-5 (unknown-kind
   clustering) and FR-JP-3 through FR-JP-5 gaps named in the matrix.

## Mapping to the GA-4 rubric band

The rubric's top band (6) asks for: test cases linked to requirement ids (already true, see
section 7); test cases for nonfunctional requirements with some already executed and recorded
(true: NFR-PERF, NFR-SAFE, NFR-SEC rows in the matrix all cite real, passing tests); pass and
fail criteria (section 4); a requirement-to-test coverage matrix
(`docs/TRACEABILITY_MATRIX.md`); and defects tracked and fixed (`docs/DEFECT_LOG.md`, 22 real
entries). The coverage floor is now a real, enforced CI gate (section 3); the two honest gaps
left against a perfect score are that CI still cannot fail on an evaluation regression
(section 9) and that seven requirements in the matrix are still Planned, both stated above
rather than hidden.
