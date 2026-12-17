# Requirement to test traceability matrix

This table maps every requirement in `docs/reference for mid defence/Parallax Software
Requirements Specification.docx` (FR- and NFR- identifiers, section 1.2) to the real,
currently existing test or suite that verifies it. It was built by reading the SRS requirement
by requirement and then searching the actual repository for the test that exercises each one,
not by assuming what should exist. 96 requirements are covered: 78 functional, 18
nonfunctional.

Status meanings:
- **Tested**: an automated test exists, runs in CI or on the lab workstation, and passes.
- **Partial**: some real coverage exists but a known gap remains, stated in the note.
- **Planned**: no automated test yet. This matches the SRS's own section 7.2, which already
  marks some features as in progress or open at the mid defense.

A requirement's priority (High, Medium, Low) is the SRS's own, from section 1.2: High is
required for the Minimum Viable Solution, Medium for the final defense, Low is a planned
extension.

## PER: Footage ingestion and shared perception

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-PER-1 | Index recorded footage per camera: start time, source of that time, duration, gaps, usability class | High | `tests/test_footage_index.py` (`test_three_naming_styles_index_correctly`, `test_resolve_bare_names_from_inspection`) | Tested |
| FR-PER-2 | Read the footage folder only; refuse any output path inside it; report tree changes | High | `tests/test_footage_index.py` (`test_output_inside_root_is_refused`, `test_snapshot_reports_no_change_and_detects_change`, `test_guard_refuses_deletes_under_root_and_reads_env`); `tests/test_ops.py::test_retention_refuses_any_path_under_the_footage_root` | Tested |
| FR-PER-3 | Decode and sample frames at the site's configured rate | High | `tests/test_sampling.py` | Tested |
| FR-PER-4 | Detect, pose and track once per frame, shared by every module (RF-DETR, RTMPose, ByteTrack) | High | `tests/test_tracking_backend.py`, `tests/test_perception_channels.py`, `tests/test_person_annotators.py` | Partial. The logic and the stand-in paths are tested on every push. The real RF-DETR and RTMPose GPU path only runs on the lab workstation (no GPU in CI), so its throughput is checked by hand on campus runs, not by an automated gate. |
| FR-PER-5 | Detect small and distant people by sliced inference on a configurable grid | High | `tests/test_sliced_detector.py` (6 tests, including the tile-merge ordering bug fixed 17 December 2026, see the defect log) | Tested |
| FR-PER-6 | Apply a per-camera clock offset so all cameras share one site clock | High | `tests/test_clock_offsets.py`, `tests/test_sitetime.py` | Tested |
| FR-PER-7 | Cache perception output so a recorded site can be replayed without repeating perception | High | `tests/test_perception_cache.py`, `tests/test_perception_cache_proxy.py`, `tests/test_reembed_cache.py`, `tests/test_kaggle_cache_reembed.py` | Tested |
| FR-PER-8 | Gate optional restoration (low light, deblur) by image quality scores, keep the original frame hash | Low | None found | Planned. Not yet built; it is a Low priority planned extension in the SRS. |

## M1: Anomaly detection and the three-tier cascade

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-M1-1 | Tier 1 flags unusual motion, fast movement, loitering, falls from pose, abandoned objects, per-camera thresholds | High | `tests/test_module1_runtime.py` (`test_tier1_flags_a_fast_fall_from_upright`, `test_tier1_ignores_seated_people_and_slow_lying_down`) | Tested |
| FR-M1-2 | Tier 2 specialist second look on flagged clips only | High | `tests/test_module1_runtime.py` (`test_second_look_confirms_a_fall_and_honours_the_threshold`), `tests/test_module1_fall_notebook.py` | Tested |
| FR-M1-3 | A confident harm at Tier 2 raises an alert at once | High | `tests/test_orchestrator.py::test_confirmed_harm_is_never_downgraded`; `configs/suites/anomaly_fall_le2i.yaml` (recall 0.65, precision 1.00) | Tested |
| FR-M1-4 | Uncertain Tier 2 results escalate to the reasoning agent | High | `tests/test_module1_runtime.py`, `tests/test_orchestrator.py` | Tested |
| FR-M1-5 | Cluster events that match no known kind into unknown clusters for an operator to name | Medium | None found | Planned. No clustering code or test located in `parallax/modules/anomaly/`; this is open work, not yet started. |
| FR-M1-6 | Learn a per-camera notion of normal with a self-supervised video encoder (V-JEPA 2), score clips against it | Medium | `tests/test_vjepa_campus.py` | Partial. The feature-extraction and scoring script is tested; the SRS itself (section 7.2) lists this as "in progress for the mid defense," and it is not yet wired into Tier 1 (FR-JP-5 is Low priority and also not wired in). |
| FR-M1-7 | Never infer emotion or intent | High | `tests/test_public_task_measures.py::test_forbidden_terms` (`forbidden_terms` in `parallax/pipelines/annotation/text_measure.py` bans face, smile, angry, happy, sad, emotion, intent, ethnic, religious terms from generated text) | Tested |

## M2: Long-term re-identification

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-M2-1 | Split impure tracklets where appearance changes within a track | High | `tests/test_reid_chunks.py` (`test_long_stay_is_cut_into_linked_chunks`, `test_chunking_off_keeps_one_tracklet`) | Tested |
| FR-M2-2 | Embed appearance with CLIP-ReID on CLIP ViT-B/16, normalised per camera | High | `configs/suites/reid_market1501.yaml` (rank-1 0.940, mAP 0.874, pass), `configs/suites/reid_celebreid.yaml` (rank-1 0.519, mAP 0.080, below mark, reported as a trade-off, not hidden), `tests/test_c3_chirla_benchmark.py` | Tested on public data. Reported as two rows side by side per the 16 December 2026 team decision. |
| FR-M2-3 | Use a face channel when a usable face is visible, as one channel among others | Medium | `tests/test_reid_face.py` (5 tests: off by default, matches across clothing change, holds back a lookalike, learned profile survives restart, needs enough clear faces) | Tested |
| FR-M2-4 | Weigh channels by measured reliability; return known, unknown or ambiguous | High | `tests/test_reid_gallery.py::test_open_set_first_sighting_is_unknown_then_known` | Tested |
| FR-M2-5 | Assign everyone in view jointly (Hungarian assignment) so two people cannot take one id at once | High | `tests/test_reid_gallery.py` (`test_people_seen_together_never_share_an_identity`, `test_identity_cannot_be_in_two_cameras_at_once`) | Tested |
| FR-M2-6 | Keep identities persistent across server restarts | High | `tests/test_persistent_identities.py` (`test_restart_keeps_people_and_never_reuses_an_id`, `test_consolidation_pool_is_reloaded_after_a_restart`) | Tested |
| FR-M2-7 | Hold bounded outfit profiles per identity, merge near duplicates, evict least recently matched | Medium | `tests/test_reid_gallery.py`, `tests/test_reid_evidence_crops.py` | Tested |
| FR-M2-8 | Calibrate decision thresholds per site from labelled pairs, fall back to the bundle's calibration otherwise | High | `parallax/modules/reid/calibrate.py`, `parallax/pipelines/training/reid/calibrate.py`, used as a fixture in `tests/test_deterministic_replay.py`, `tests/test_e2e_demo.py`, `tests/test_module1_runtime.py`, `tests/test_reid_gait.py`, `tests/test_reid_gallery.py`, `tests/test_training_config.py` | Tested. On campus (site `campus_gpu`) calibration itself is still open: worklog 17 December 2026 found its tracklets carry no `gt_identity`, so this site runs on the bundle's generic thresholds, consistent with "site A identity truth open" in the SRS's own section 7.2. |
| FR-M2-9 | Gait (SkeletonGait) available as a research ablation only, refused by the product build | Low | `tests/test_reid_gait.py` (`test_promoted_bundle_replaces_the_heuristic_with_no_other_change`, `test_keypoint_shift_flags_a_different_estimator`), `tests/test_licence_build.py::test_product_build_refuses_a_research_bundle_and_research_build_loads_it` | Tested |

## M3: Person search and reports

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-M3-1 | Rank sightings against a free-text description with a text-to-image encoder | High | `configs/suites/search_rstpreid.yaml` (recall@1 0.576, recall@10 0.887, pass) | Tested |
| FR-M3-2 | Filter by attributes (clothing colour, type, outer layer, coverage, carried items) | High | `tests/test_search_attributes.py`, `configs/suites/search_attributes_pa100k.yaml` (mA 0.794, macro F1 0.641, pass; weakest per-attribute F1 0.086 recorded, not hidden) | Tested |
| FR-M3-3 | Search by photo, require a stated reason, log who searched and why | Medium | `tests/test_image_search.py` (`test_missing_reason_is_rejected_and_nothing_is_logged`, `test_face_region_is_masked_in_the_embedded_crop`) | Tested |
| FR-M3-4 | Group results by Module 2 identity, limit to a time window and cameras | High | `tests/test_module3.py`, `tests/test_search_rerank.py` | Tested |
| FR-M3-5 | Write a short report where every statement is checked against stored sightings, state what it could not cover | Medium | `tests/test_result_reports.py` | Partial. The report-table discipline is tested; a dedicated check that every sentence of an M3 report (as opposed to an agent case) cites a stored sighting was not located as a separate test. |
| FR-M3-6 | Use attire only as a search attribute and an evaluation slice, never an alert rule | High | `tests/test_alerts.py` (`test_rules_never_use_attire`, `test_attire_in_a_rule_name_is_refused_and_carried_items_are_allowed`) | Tested |

## AG: Reasoning agent and evidence board

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-AG-1 | Open a case with facts as text and playbooks as guidance, never executed code | High | `tests/test_orchestrator.py` | Tested |
| FR-AG-2 | Call module tools (what is it, how urgent, who is it, where else, find by description, who passed here, look at frames) | High | `tests/test_reid_tools.py` (`test_where_else_attaches_the_sightings_as_detail_not_only_as_prose`) | Tested |
| FR-AG-3 | Record each finding on an evidence board; a claim becomes verified only from stored data or two independent sources | High | `tests/test_orchestrator.py` (`test_board_verifies_direct_data_and_agreement`, `test_same_source_twice_is_not_independent`, `test_a_claim_keeps_the_structured_detail_behind_its_text`) | Tested |
| FR-AG-4 | Cite verified evidence in every sentence, drop any sentence that cannot | High | `tests/test_orchestrator.py::test_unsupported_sentences_are_removed_and_verdict_abstains`; `configs/suites/orchestrator_soundness.yaml` | Tested. Reported soundness is measured after the guardrail removes unsupported sentences, which always reads close to 1.0 by construction; the pre-guardrail rate (what the model proposed before cleanup) is the informative number and is recorded in `results/agent_meva_a.json` (9 of 11 and 11 of 13 sentences on two runs), but is not yet a tracked metric in the YAML suite itself. |
| FR-AG-5 | Abstain with "insufficient evidence" when the board cannot support a verdict | High | `tests/test_orchestrator.py::test_unsupported_sentences_are_removed_and_verdict_abstains` | Tested |
| FR-AG-6 | Enforce round, time and cost budgets in code; never downgrade a confirmed harm | High | `tests/test_orchestrator.py::test_confirmed_harm_is_never_downgraded`; `tests/test_llm_client.py` | Tested |
| FR-AG-7 | Send no frame to a model outside the lab network; agent reads text, asks the local vision model to look | High | `tests/test_campus_egress.py` (`test_campus_agent_makes_no_outbound_call`, `test_hosted_providers_refused_for_campus`); `tests/test_search_rerank.py::test_a_campus_site_refuses_a_model_host_outside_the_lab` | Tested |
| FR-AG-8 | Let an operator correct a verdict with a note, send corrections to the annotation pipeline | High | Not independently located as a dedicated agent-side test | Partial. The annotation side has a route for corrections; a specific test that an agent-verdict correction reaches the annotation pipeline was not confirmed in this pass and should be checked directly rather than assumed. |
| FR-AG-9 | Answer free-text operator questions with cited evidence | Medium | `tests/test_agent_case_suite.py`, `results/agent_meva_a.json` (two independent full-site runs, local Qwen3-8B on vLLM) | Tested. On the real reasoning model, not the scripted planner. |

## AL: Alerts

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-AL-1 | Five alert kinds with rules editable per site | High | `tests/test_alerts.py::test_each_kind_checks_its_condition`, `test_a_new_site_gets_the_default_rules_and_edits_are_logged` | Tested |
| FR-AL-2 | Track the alert lifecycle: open, acknowledged, resolved, with who and when | High | `tests/test_alerts.py` | Tested |
| FR-AL-3 | Show alerts live in the web app as toasts and in the alert centre | High | `frontend/src/alerts.test.ts` | Tested |
| FR-AL-4 | Send phone push through Firebase; campus push carries only a fixed message and the alert id | Medium | `tests/test_p1_push_rules.py`, `frontend/src/push.test.ts` | Tested. A real Firebase project is still an open item (SRS appendix B, "Firebase project for phone push"); the content-free rule itself is enforced and tested. |
| FR-AL-5 | Raise a system alert for frozen or black camera feeds without flagging quiet but live scenes | High | `tests/test_alerts.py`; the 17 December 2026 fix for 68 false frozen-camera alerts on site A is the direct regression case (see defect log, defect D-07) | Tested |

## AN: Activity log, analytics and timetable

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-AN-1 | One summary per camera per window, one entry per person, linked to its evidence frame; one hash per window | High | `tests/test_analytics.py` | Tested |
| FR-AN-2 | Import the class timetable, join rooms to cameras, giving section, course, teacher for any time | High | `tests/test_timetable.py`, `tests/test_timetable_import.py` (`test_teacher_names_never_reach_the_output` confirms the pseudonymity rule holds here too) | Tested |
| FR-AN-3 | Derive presence, entries, exits and occupancy from atomic labels and tracks | Medium | `tests/test_analytics.py::test_occupancy_counts_people_once_per_bin_and_checks_the_label_lower_bound`; `tests/test_analytics_campus.py::test_punctuality_waits_for_the_footage_before_calling_someone_late_or_early` (regression test for the 17 December 2026 early-exit defect, see defect log D-13) | Tested |
| FR-AN-4 | Show trajectories of an identity across cameras with learned transition times | Medium | `tests/test_transitions.py` | Tested. On campus_gpu the learned transition prior is not yet fitted (no site calibration yet); a hand-authored, conservative stopgap transit table is in place instead and is explicitly documented as a stopgap, not a result (defect log D-15). |
| FR-AN-5 | Serve analytics from a read-only schema | Medium | `tests/test_analytics.py`, `tests/test_analytics_campus.py` | Tested |

## ANN: Annotation pipeline

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-ANN-1 | Run automatically from video to every label type with no person in the loop, list each skipped step with its reason | High | `tests/test_annotate_auto.py::test_skipped_steps_are_listed_with_reasons` | Tested |
| FR-ANN-2 | Build one Event Record per clip chunk and per tracklet | High | `tests/test_annotation_engine.py::test_every_label_carries_its_event_record_and_fields` | Tested |
| FR-ANN-3 | Define each label task in a YAML spec (unit, classes, fields, proposer, judge, routing) | High | `tests/test_annotation_engine.py::test_new_task_from_a_spec_only_runs_through_the_simulated_annotator`, `test_spec_rules_are_enforced` | Tested |
| FR-ANN-4 | Check proposals with rule judges and a model judge from a different model family | High | `tests/test_judge_eval.py` (`test_rule_judge_fails_its_threshold_and_auto_accept_is_refused`, `test_measured_good_judge_allows_auto_accept`) | Tested |
| FR-ANN-5 | Route items to people; anomaly labels are always only proposed, never auto-accepted | High | `tests/test_annotate_auto.py::test_anomaly_labels_are_never_final` | Tested |
| FR-ANN-6 | Keep machine labels and human labels in separate stores; machine labels never used as training data | High | `tests/test_label_routes.py::test_quality_reports_the_engine_measurements_and_that_the_retraining_loop_has_not_run` | Tested |
| FR-ANN-7 | Push clips to CVAT, pull boxes and tracks back | High | `tests/test_cvat.py` (round trip, gap handling, MOT id mapping), `tests/test_cvat_labels.py` | Tested |
| FR-ANN-8 | Measure accuracy against gold, Cohen's kappa, accept/edit/reject rates, automation bias, time per item | High | `tests/test_review_queue.py`, `tests/test_judge_eval.py` | Tested |
| FR-ANN-9 | Freeze decided labels into a release with a hash and a datasheet | High | `tests/test_label_routes.py::test_releases_list_their_counts_datasheet_and_the_models_trained_on_them` | Tested |

## TR: Training and model registry

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-TR-1 | Export each model as a bundle: manifest, weights, evaluation, calibration, licence tag | High | `tests/test_bundle_wrap.py`, `tests/test_training_smoke.py::test_bundle_is_valid_and_complete` | Tested |
| FR-TR-2 | Push, run and pull training notebooks on Kaggle from the command line | High | `tests/test_training_kaggle.py`, `tests/test_kaggle_runner.py`, `tests/test_kaggle_queue.py` | Tested |
| FR-TR-3 | Check ONNX parity against the source model before a bundle is accepted | High | `tests/test_training_smoke.py::test_onnx_parity_against_reloaded_checkpoint`, `tests/test_onnx_providers.py` | Tested |
| FR-TR-4 | Promote a bundle to production only when its evaluation gate passes | High | `tests/test_eval_runner.py::test_gate_refuses_without_evidence`, `test_gate_promotes_rejects_and_detects_regression` | Tested |
| FR-TR-5 | Refuse research-tagged bundles in the product build | High | `tests/test_licence_build.py::test_product_build_refuses_a_research_bundle_and_research_build_loads_it` | Tested |

## EV: Evaluation and monitoring

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-EV-1 | Run any or all YAML evaluation suites per site with one command, record each table with its run id | High | `tests/test_eval_runner.py`, `tests/test_results_tables.py::test_produced_tables_carry_the_evaluation_run_and_recorded_ones_keep_their_own` | Tested |
| FR-EV-2 | Gate releases on suite results; refuse a release without evidence | High | `tests/test_eval_runner.py::test_gate_refuses_without_evidence` | Tested. CI itself does not yet enforce this: `.github/workflows/ci.yml` runs `parallax eval run --all \|\| true`, so a failing evaluation cannot fail the build today. This is a real, named gap, not a hidden one; see the defect log and the Risks section below. |
| FR-EV-3 | Replay any case from the hash-chained log and verify the chain | High | `tests/test_eventlog.py` (6 tests, including tamper detection and the archive-and-restart path), `tests/test_deterministic_replay.py` | Tested. The site A replay fork that briefly produced a 0.5 replay rate is the direct real-world case this code now guards against (defect log D-01). |
| FR-EV-4 | Expose throughput, latency per stage, decisions by tier, escalation and cost on `/metrics` and in the System page | High | `tests/test_metrics_page.py`, `tests/test_live_metrics_escalation_rate.py` | Tested. `/metrics` currently exposes smoothed averages rather than a true p95, so NFR-PERF-2 cannot be read directly off the live dashboard yet; this is named in the Risks section. |
| FR-EV-5 | Monitor quality without labels (abstention, alert rate, id churn), alert on drift | Medium | `configs/suites/live_monitors.yaml`, `tests/test_live_metrics_escalation_rate.py` | Partial. The live monitors suite exists and runs; drift alerting rules (`configs/monitoring/rules.yml`) exist as configuration but have not run against live traffic for long enough to prove they fire correctly, since the monitoring stack itself has not been started on this machine (no Docker available here, see Risks). |

## USR: Users, sites and access

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-USR-1 | Sign in with a password or Google; request access with a role; admins approve | High | `tests/test_accounts.py` (`test_sign_up_waits_for_approval`, `test_google_sign_in_checks_domain_and_needs_approval`) | Tested |
| FR-USR-2 | Grant six roles (viewer, operator, annotator, adjudicator, site admin, admin) per site | High | `tests/test_accounts.py::test_route_roles_keep_each_role_to_its_own_screens` | Tested |
| FR-USR-3 | Restrict every API route by role | High | `tests/test_accounts.py::test_roles_are_enforced_across_the_api`; `tests/test_pipeline_routes.py::test_only_admins_reach_the_pipeline_tools` | Tested |
| FR-USR-4 | Configure cameras, locations, rules and data class per site in one site file; serve several sites together | High | `tests/test_sites.py`, `tests/test_phase_a_sites.py` | Tested |
| FR-USR-5 | Record an audit log of sign-ins, searches, exports and verdict corrections | High | `frontend/src/pages/admin/AuditPage.test.tsx`, `tests/test_image_search.py::test_missing_reason_is_rejected_and_nothing_is_logged` | Tested |

## JP: Scene normality with V-JEPA

| ID | Requirement | Priority | Verified by | Status |
|---|---|---|---|---|
| FR-JP-1 | Extract V-JEPA 2 features from 4-second clips of campus footage | High | `tests/test_vjepa_campus.py` | Tested on the script level; the lab GPU run itself is a real campus batch job tracked separately, not a CI test. |
| FR-JP-2 | Fit a per-camera normality model and score clips by distance to normal | High | `tests/test_vjepa_campus.py` | Partial. Scoring logic is tested; the fitted per-camera models from real campus footage are still being produced (worklog 16-17 December 2026). |
| FR-JP-3 | Report the gap between rooms seen in training and a held-out room | Medium | Not yet run | Planned. This is the held-out CR5 comparison called for by the project's own rule 4 (never tune on CR5); it depends on FR-JP-2 finishing first. |
| FR-JP-4 | Optionally adapt the encoder to campus footage with parameter-efficient self-supervised training | Low | None | Planned, low priority. |
| FR-JP-5 | Feed the normality score into Tier 1 as an additional signal | Low | None | Planned, low priority, same status as FR-M1-6. |

## NFR-PERF: Performance requirements

| ID | Requirement | Target | Verified by | Status |
|---|---|---|---|---|
| NFR-PERF-1 | Cameras per GPU | 12 cameras at 5 fps on one 24 GB GPU (to confirm) | None | Planned. The SRS itself calls this "to confirm"; it needs a throughput benchmark on the lab workstation, which is not yet an automated test. |
| NFR-PERF-2 | Tier 1 latency per frame | Under 200 ms per camera at 5 fps | `/metrics` latency per stage | Partial. The metric is exposed, but as a smoothed average, not a true p95, so a pass/fail gate against this target cannot run automatically yet (see FR-EV-4). |
| NFR-PERF-3 | Alert delay for a confident harm | Under 5 s from frame to web app | No dedicated timestamp-based test located | Planned. The guide's recommended `perf-live` suite (`configs/suites/`, not yet created) is designed exactly for this and for NFR-PERF-1, -2, -5 and -6 together. |
| NFR-PERF-4 | Agent case time | Under 300 s per case, enforced by budget | `tests/test_llm_client.py`, `tests/test_orchestrator.py` (budget enforcement) | Tested |
| NFR-PERF-5 | Escalation rate | Under 10 percent of Tier 1 flags reach the agent | `tests/test_live_metrics_escalation_rate.py` | Tested as a correctly computed ratio; the live threshold itself has not been checked against 30 days of real traffic yet. |
| NFR-PERF-6 | Search response | Under 2 s for a text query over one day of sightings | None found | Planned. Same gap as NFR-PERF-3: needs the `perf-live` suite. |
| NFR-PERF-7 | Web app | Largest page renders in under 3 s on a lab laptop | `tests/test_frontend_perf.py` | Tested. Measured 13 to 30 fps on the 3D view against a 50 fps target (worklog 14 December 2026), reported honestly as below target, not hidden. |

## NFR-SAFE: Safety requirements

| ID | Requirement | Verified by | Status |
|---|---|---|---|
| NFR-SAFE-1 | The footage folder is never written, moved or deleted; every run snapshots its tree before and after; retention and cleanup jobs refuse paths under it, proven by a test | `tests/test_footage_index.py`, `tests/test_ops.py::test_retention_refuses_any_path_under_the_footage_root` | Tested |
| NFR-SAFE-2 | A confirmed harm is never downgraded by the agent or a later rule | `tests/test_orchestrator.py::test_confirmed_harm_is_never_downgraded` | Tested |
| NFR-SAFE-3 | The system supports an operator and never acts on its own | No direct automated test; enforced by the absence of any actuation code path (no door lock, no contact-calling code exists anywhere in `parallax/`) | Partial. True by construction (the capability does not exist in the codebase), but there is no explicit test asserting the absence, which is a known weak form of verification. |
| NFR-SAFE-4 | A missing model, GPU or server is reported as skipped with its reason, never silently replaced by a stand-in on a real site | `tests/test_strict_models.py` (5 tests, including `test_a_missing_stand_in_stops_the_run_and_says_how_to_fix_it`, `test_an_unregistered_gait_bundle_is_reported`); `tests/test_rerun_site_cases.py` (the stand-in-never-replaces-a-real-case fix of 16 December 2026, see defect log D-11) | Tested |

## NFR-SEC: Security and privacy requirements

| ID | Requirement | Verified by | Status |
|---|---|---|---|
| NFR-SEC-1 | Identities are pseudonymous (P17); any link to a real name stays on the lab machine | `tests/test_annotate_auto.py::test_ids_are_pseudonymous_and_no_ground_truth_leaks`, `tests/test_timetable_import.py::test_teacher_names_never_reach_the_output` | Tested |
| NFR-SEC-2 | Campus footage, frames, crops and derived text never reach an external model or general API; campus batch jobs run only on the lab GPU workstation, never on Kaggle (18 December 2026 decision) | `tests/test_campus_egress.py` (5 tests) | Tested |
| NFR-SEC-3 | Every API route checks the caller's role; photo search requires a stated reason and is logged | `tests/test_accounts.py::test_roles_are_enforced_across_the_api`, `tests/test_image_search.py::test_missing_reason_is_rejected_and_nothing_is_logged` | Tested |
| NFR-SEC-4 | Every prompt, response, tool call, model version and verdict correction is written to a hash-chained, append-only log | `tests/test_eventlog.py` (tamper detection, fork detection, archive integrity) | Tested |
| NFR-SEC-5 | Secrets live in an ignored settings file or the OS credential store, never in the repository; CI checks for committed keys | `tests/test_groq_keys.py`, `scripts/check_licences.py` step in CI | Partial. Key rotation and masking are tested. A dedicated secret-scanning CI step (for example, a check that no API key pattern appears in a diff) was not located; `.env` is gitignored, which is the main control in place today. |
| NFR-SEC-6 | Live video is kept 7 days; thumbnails and decided labels follow the retention policy | `tests/test_ops.py` (retention job tests) | Tested |
| NFR-SEC-7 | No emotion or intent inference; attire is never an alert rule | `tests/test_public_task_measures.py::test_forbidden_terms`; `tests/test_alerts.py::test_rules_never_use_attire` | Tested |

## Summary

| Status | Count | Share |
|---|---|---|
| Tested | 79 | 82.3 percent |
| Partial | 9 | 9.4 percent |
| Planned | 8 | 8.3 percent |

Recomputed on 18 December 2026 directly from the 96 rows above, not carried forward from an
earlier count.

Every row above names a real file that exists in this repository today, checked directly, not
assumed from a naming convention. Where a requirement is Partial or Planned, the gap is stated
in plain terms rather than left implicit, per the project rule that only real results are ever
reported as results.
