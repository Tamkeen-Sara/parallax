# Label schema

The label schema is fixed before any labelling, so that every dataset, public or campus, maps
into the same classes. The code is `parallax/core/labels.py` and the current version is `0.1`.
Every label record and every mapping file states the schema version it was written for.

## Fields every label carries

| Field | Meaning |
| --- | --- |
| `type` | One of the label types below. |
| `schema_version` | The schema the label was written for. |
| `source` | What the label was taken from. It names at least one of `video_id`, `clip_id`, `tracklet_id` (written `camera:local_track:start_frame`) or `dataset_item`, plus a `frame`, a frame range (`start_frame`, `end_frame`) or a time range (`start_s`, `end_s`) where that applies. A label that cannot be traced to its pixels can be neither audited nor trained on. |
| `produced_by` | Optional for most types: `kind` is `human`, `model`, `rule` or `dataset`, with a `name`. |
| `event_record_id` | Optional now. Once the annotation engine exists (plan Task 1.7), every label it produces carries the Event Record it was derived from. |

`identity_pair` and `search_query` refer to two or more things, so they carry their references
in their own fields instead of `source`.

## Label types by module

| Type | Module | Fields | Finalised by |
| --- | --- | --- | --- |
| `person_box` | Shared | `bbox` as `[x1, y1, x2, y2]` in pixels | Automated, audited |
| `track` | Shared | a person box plus `track_id` within one clip | Automated, audited |
| `pose` | Shared, Modules 1 and 2 | `bbox` plus 17 COCO keypoints, each `[x, y, confidence]` | Automated, audited |
| `object` | Module 1 | `bbox`, `object_class` (bag, backpack, suitcase, box, laptop, bicycle, other), optional `owner_tracklet` | Automated, audited |
| `anomaly` | Module 1 | `class`, `severity`, a range in `source`, optional `actor_tracklets`, `object` reference, `cluster_id` and `operator_name` | Person only |
| `identity` | Module 2 | pseudonymous `identity` such as `P17` or `CH12`, never a name; optional `outfit_id` | Person |
| `identity_pair` | Module 2 | two references `a` and `b`, `judgement` same, different, cannot_tell, bad_tracklet or not_a_person | Person |
| `tracklet_purity` | Module 2 | `source.tracklet_id`, `pure` true or false, `switch_frames` when impure | Person |
| `attributes` | Modules 2 and 3 | clothing attributes from the table below | Person |
| `description` | Module 3 | an image-text pair: `text` anchored to a tracklet, a dataset image, or a frame with a `bbox`; `produced_by` is required | Person |
| `search_query` | Module 3 | operator style `text`, a `window` (time range or cameras), and `positive_identities` or `positive_sources`, or `no_match: true` | Person |

### Why each Module 1 field exists

- A reviewed range may have class `normal` (with no severity). These negatives are what Tier 2
  false alarm rates are measured on and what the per-camera model of normal is fitted on.
- `object` boxes and `owner_tracklet` let the abandoned object rule be scored on the object and
  on whether the owner really left.
- `actor_tracklets` link an event to the people involved, so a fight or fall can be joined to
  Module 2 identities.
- An `unknown` event may carry the `cluster_id` from open-set clustering and the
  `operator_name` a person gave that cluster, which is how new classes are proposed for the next
  schema version.
- Severity: labels use `low`, `medium` and `high`, because people agree poorly on finer grades.
  The live platform uses five levels. They are compared through `RUNTIME_SEVERITY_TO_LABEL`:
  `critical` counts as `high`, and `info` is not a labelled event.

### Why each Module 2 field exists

- `identity_pair` is what the identity pair review view produces (plan Task 2.3). `cannot_tell`
  is a legitimate answer, so the abstention rate of people can be compared with the model's.
  `bad_tracklet` flags a track that holds two people. `not_a_person` flags a detector mistake, where
  a side is an object; such pairs are counted but never train or score the matching.
- `tracklet_purity` scores the purity split. It records the frames where the person changes.
- `outfit_id` marks a change of clothes for the same identity. The outfit cap and season split
  experiments need it, because identity consistency is measured per outfit.

### Why each Module 3 field exists

- A `description` is an image-text pair, which is what trains and tests the text to person
  matcher. Several descriptions may point at the same image (RSTPReid has two per image). The
  text may use local clothing words such as shalwar kameez, dupatta or abaya.
- A `search_query` tests search the way operators use it: short queries limited by time and
  place. Every sighting of a positive identity counts as a correct hit, so rank-1 and mAP can be
  scored. `no_match: true` marks a query that should abstain, so abstention is measured too.

## Anomaly classes in version 0.1

This list is a candidate set built from public anomaly datasets and the plan. It will be
revised after the first pre-screen review of real campus footage. A scene dependent class is an
action that is normal in one place and abnormal in another, so it is judged against the camera's
own idea of normal.

| Class | Scene dependent | Meaning |
| --- | --- | --- |
| `fall` | no | A person falls to the ground and stays low. |
| `fight` | no | Two or more people strike, push or grapple each other. |
| `abandoned_object` | yes | An object is left behind after its owner walks away. |
| `loitering` | yes | A person stays in one place much longer than is usual for that camera. |
| `climbing_or_trespass` | yes | A person climbs a wall, fence or railing, or enters a closed area. |
| `running` | yes | A person runs where walking is usual. |
| `crowd_gathering_or_surge` | yes | A group forms quickly, or a crowd moves suddenly in one direction. |
| `unknown` | yes | Something unusual that fits no class; it is clustered for an operator to name. |

Anomaly labels are never accepted automatically.

## Clothing attributes

| Attribute | Allowed values |
| --- | --- |
| `upper_colour`, `lower_colour` | free text colour word |
| `upper_type` | shirt, t_shirt, kameez, kurta, jacket, sweater, coat, abaya, other |
| `lower_type` | trousers, jeans, shalwar, skirt, shorts, covered_by_outer, other |
| `outer_layer` | none, jacket, coat, shawl, dupatta, chador, abaya, other |
| `head_covering` | none, cap, hijab, scarf, turban, other |
| `carried_item` | none, backpack, handbag, bag, laptop, other |
| `coverage_level` | open, partial, full |

## The concealing attire stratum

`concealing_attire` is derived from `coverage_level` (it is true for `full`). It is an
evaluation stratum only: it exists so that error rates can be reported per group. Code that
makes a decision, such as detection, matching, routing, alerting or search ranking, must never
read it. The test `tests/test_labels.py` scans the decision code for the name and fails if it
appears there. The rule that the flag may change how much each evidence channel is trusted, but
never whether a person is searched, alerted on or excluded, still needs supervisor agreement.

### Where the tag lives and how it is used (Task 2.12)

The stratum is never stored on a tracklet. Each tracklet may have one `attire_tag` document with
`concealing` (true, false or null for unknown), the `coverage_level` it came from, a `source`
(`annotator` for a human label, which is gold, or `proposal` for the local vision model, which counts
only at or above `analysis.proposal_min_confidence` and never replaces a human label), a confidence and
a time. `parallax/pipelines/evaluation/attire.py` reads the tags every `analysis.interval_minutes`
of site time (default 30), writes an `analysis_report` document and a log event, and the administrator
page Attire analysis shows the trend. `tests/test_attire_analysis.py` scans every decision folder for the
word `concealing` and for these document kinds, in addition to the scan in `tests/test_labels.py`.

Every report repeats one limit: no public dataset has full face and body concealment, so public strata are
small, a proposed tag is weaker than a label, and the controlled stress test (face and hair masked on open
attire images) simulates concealment without measuring real garments.

## Dataset mappings

Each public dataset has one mapping file in `configs/data/mappings/` that states which label
types it provides, how its source classes map to schema classes (`normal` and `ignore` are also
allowed targets), how its attribute values map, the prefix that keeps its person ids apart from
other datasets, and, for descriptions, which image each text is anchored to. Labels derived
rather than shipped (such as CHIRLA identity pairs from its ground-truth ids) say how they are
derived. Check every mapping with:

```bash
parallax data validate-mapping
parallax data validate-labels path/to/labels.jsonl
```

A label file with an unknown type, class, attribute or value, or a label with no source, is
rejected with a message that names the record and the field.

## Changing the schema

Bump `SCHEMA_VERSION`, add an entry to `MIGRATIONS` in `parallax/core/labels.py` that says what
changed and how older label files are read, update this page, and update every mapping in the
same commit.

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 9 November 2026 | First version. |
