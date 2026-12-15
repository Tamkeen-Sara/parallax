# Evaluation pipeline

One command runs every evaluation suite:

```bash
parallax eval run --all
```

The pipeline lives in `parallax/pipelines/evaluation/`. Offline evaluation gates model releases
and runs the research experiments; live evaluation monitors quality without labels.

## Suites

A suite is a YAML file in `configs/suites/` (format in `docs/CONTRACTS.md` section 4). It names
the module and component, the evaluator function, its data, the metrics to report, the pass
marks, whether it is a gate suite and the regression tolerance.

| Suite | Module | Gate | Pass marks | What it measures |
|---|---|---|---|---|
| `reid-retrieval-market1501` | reid/appearance | yes | rank1 >= 0.85, mAP >= 0.70 | Short-term retrieval on the full Market-1501 protocol |
| `reid-retrieval-celebreid` | reid/appearance | yes | rank1 >= 0.55, mAP >= 0.20 | Clothing-change retrieval |
| `reid-chirla-longterm` | reid/appearance | no | none (research) | Cross-session retrieval over seven months |
| `mtmc-identity-demo` | reid (store) | no | idf1 >= 0.70, wrong_id_rate <= 0.15, unknown_new_id_rate >= 0.90 | Multi-person, multi-camera, cross-day identity on the demo run |
| `anomaly-avenue` | anomaly/unusual_motion | yes | frame_auc >= 0.80 | Frame AUC and false alarms per hour |
| `search-rstpreid` | search/text_image | yes | recall_at_1 >= 0.45, recall_at_10 >= 0.80 | Text-to-person retrieval |
| `orchestrator-soundness` | orchestrator | no | evidential_soundness >= 0.95, replay_success_rate == 1.0 | Cited claims verified, exact replay |
| `live-monitors` | platform | no | optional limits | Label-free monitoring |

The Market-1501 marks sit below the recorded Module 2 result (rank-1 0.89, mAP 0.79 with a
fine-tuned CLIP ViT-B/16) because that result was measured on a reduced gallery of 2,025 crops,
and the full gallery of 19,732 images is harder. The Celeb-reID marks are provisional; replace
them with the first full-protocol result minus a small margin so the gate guards against
regressions.

## Commands

```bash
parallax eval list                                   # every suite with its marks
parallax eval run --all                              # every suite
parallax eval run --suite reid_market1501            # by name or file stem, repeatable
parallax eval run --module reid --tag cross_clothes  # by module or tag
parallax eval run --suite reid_market1501 --bundle reid/appearance=artifacts/reid/appearance/2026.10.05-101500
parallax eval run --all --strict --trigger ci        # exit code 1 on failure, error or regression
parallax eval gate reid appearance 2026.10.05-101500 # gate a staged bundle
parallax eval report latest                          # or a run id; --json for the raw report
```

Each run writes `runs/eval/<run_id>/report.json` and `report.md`, stores an `eval_run` document
(the API serves these at `/api/eval/runs`) and appends an `eval.run` record to the event log.

## How a suite is judged

* `pass`: every pass mark is met. A mark on a metric the evaluator did not report fails, with
  the reason "metric not reported by the evaluator".
* `fail`: at least one pass mark is not met.
* `skipped`: data or model is missing. The reason says how to get it. A missing dataset never
  stops the run.
* `error`: the evaluator crashed. The traceback is in the report.

Pass marks are strings: `">=0.85"`, `"<=0.15"`, `"==1.0"` (a bare number means `>=`).

Regression: each metric is compared with the last recorded pass or fail of the same suite on
the current production version. A metric that got worse by more than `regression_tolerance`
is a regression, whether or not it still meets its pass mark. The direction comes from the pass
mark operator, then from the suite's `lower_is_better` list, then from a built-in list of
lower-is-better metrics (FAR, FRR, FNIR, false alarms per hour, ID switches, splits, merges and
similar).

## The release gate

`parallax eval gate <module> <component> <version>` runs every gate suite for that key against
the candidate and decides:

| Status | Meaning | Registry change |
|---|---|---|
| `promoted` | Every gate suite ran the candidate and passed, with no regression | Candidate becomes production; the previous version is archived |
| `rejected` | A gate suite failed or regressed | Candidate marked rejected, with reasons |
| `no_evidence` | No gate suite exists, or every one was skipped | None; the candidate stays staged |
| `insufficient_evidence` | Some gate suites passed, others were skipped | None |
| `error` | An evaluator crashed | None |
| `production_failing` | The live version itself now fails | None; a person decides what replaces it |

A model is never promoted because nothing could test it. A pass also only counts if the
evaluator actually ran the candidate: an evaluator that scores a precomputed file sets
`details.uses_bundle: false`, and the gate treats that suite as skipped. This is why
`anomaly-avenue` counts only `data.features` scored by the bundle, and why `search-rstpreid`
needs a `data.search_fn` that accepts `bundle_dir` before it can promote a search model.

## Evaluators

Each evaluator is `fn(ctx, suite, bundle_dir) -> {"metrics": {...}, "details": {...}}` and raises
`SkipSuite(reason)` when it cannot run. To add one, write the function anywhere importable and
name it in a suite's `evaluator` field.

* `reid_retrieval` loads an ONNX `reid/appearance` bundle exactly as the runtime does (resize to
  `input_size`, RGB, mean and std, L2 normalisation), embeds the query and gallery folders of a
  Market-1501 style dataset and reports rank-1, rank-5, rank-10 and mAP under the standard
  protocol (junk images removed, same identity on the same camera excluded), plus FAR and FRR at
  the bundle's calibrated `tau_accept`. `format: celebreid` treats every image as its own camera.
* `anomaly_frame_auc` scores `data.features` with the bundle, or reads a CSV with columns
  `video,frame,score,label`. It reports micro AUC (all frames pooled), macro AUC (mean per
  video), precision, recall and F1 at the calibrated threshold, and false alarms per hour,
  where an alarm is a run of consecutive flagged frames.
* `search_recall` reads queries as JSONL `{"query", "positives": [tracklet ids]}` and ranks with a
  results file, a `search_fn`, or per-query vectors searched in the `search_tracklet` collection.
* `orchestrator_soundness` reads every `case` document and reports evidential soundness (the
  share of explanation sentences whose cited claims are all verified; a sentence with no
  citation counts as unsound), the insufficient rate, and the replay success rate using
  `parallax.orchestrator.replay.replay_case(ctx, case_id)`.
* `mtmc_identity` reads `tracklet` documents carrying both `global_id` and `gt_identity`, weights
  each by `n_frames`, and reports MTMC IDF1 (global one-to-one matching over every camera and
  day), IDP, IDR, ID switches, identity splits and merges, the wrong-ID rate, unknown-person
  handling (newcomers whose first appearance received a new id rather than an existing one) and
  cross-day consistency.
* `live_monitors` reports the escalation rate, insufficient rate, corrections per case, score
  drift between the two halves of the window, and dropped feeds (log records whose kind mentions
  a dropped, lost or offline feed or camera).

## Metrics

`parallax/pipelines/evaluation/metrics.py` holds pure NumPy implementations with unit tests
against hand-computed values: `rank_k`, `mAP`, `cmc_curve`, `far_frr_at`, `fnir_at_fpir`,
`identity_metrics` (IDF1, IDP, IDR, splits, merges, wrong-ID rate, majority accuracy), `id_switches`,
`frame_auc` (Mann-Whitney with average ranks for ties), `precision_recall_at`,
`false_alarms_per_hour`, `recall_at_k`, `mean_reciprocal_rank`, `evidential_soundness`,
`abstention_effect` and `replay_success_rate`. The Hungarian solver used by IDF1 is implemented
in NumPy and tested against SciPy.

Why IDF1 and not frame accuracy: if one person keeps id 1 for half the time and id 2 for the
other half, mapping each predicted id to its most frequent person gives 100 percent frame
accuracy, but IDF1 is 0.5, because one-to-one matching can only credit one of the two ids. The
tests include exactly this case.

## Live metrics

`compute_live_monitors(ctx, since_ts)` in `evaluators.py` returns the label-free monitors, and
`prometheus_text(metrics)` in `prometheus.py` renders any dict of numbers in the Prometheus text
format, without the prometheus_client dependency. `GET /metrics` itself is written by
`parallax/api/metrics.py`, with site, camera and stage labels and a model version info metric.

Monitoring stack: `python scripts/monitoring_token.py`, start the server with
`PARALLAX_METRICS_TOKEN_FILE=runs/monitoring/metrics_token`, then
`docker compose --profile monitoring up -d`. Prometheus (http://localhost:9090) scrapes each site
every 15 seconds and keeps 15 days; Grafana (http://localhost:3001) opens on the dashboard
"Parallax live pipeline": frame rate per camera, latency per stage and per frame, events per tier,
escalation rate, alerts and agent cases, Module 2 thresholds, live monitors and a table of model
versions. Both listen on this machine only. Grafana is AGPL and runs as a separate program
(`docs/LICENCES.md`).

## Running on a schedule or in GitHub Actions

A workflow file is not part of this package. A minimal job looks like this:

```yaml
name: evaluation
on:
  schedule: [{cron: "17 2 * * *"}]
  workflow_dispatch: {}
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.11"}
      - run: pip install -e ".[dev]"
      - run: parallax eval run --all --trigger ci --strict
      - uses: actions/upload-artifact@v4
        with: {name: eval-report, path: runs/eval}
```

Suites whose datasets are absent on the runner are skipped, so the job stays meaningful even
before the large datasets are cached.
