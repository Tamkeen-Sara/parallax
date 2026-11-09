# Label schema

The label schema is fixed before any labelling, so that every dataset, public or campus, maps
into the same classes. The code is `parallax/core/labels.py` and the current version is `0.1`.
Every label record and every mapping file states the schema version it was written for.

## Label types

| Type | Fields | Finalised by |
| --- | --- | --- |
| `person_box` | `bbox` as `[x1, y1, x2, y2]` in pixels, frame | Automated, audited |
| `track` | a person box plus `track_id` within one clip | Automated, audited |
| `pose` | `bbox` plus 17 COCO keypoints, each `[x, y, confidence]` | Automated, audited |
| `identity` | a pseudonymous id such as `P17` or `CH12`, never a name | Person |
| `attributes` | clothing attributes from the table below | Person |
| `anomaly` | `class`, `severity`, and a frame or time range | Person only |
| `description` | free text describing a person for search | Person |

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

Severity is `low`, `medium` or `high`. Anomaly labels are never accepted automatically.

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

## Dataset mappings

Each public dataset has one mapping file in `configs/data/mappings/` that states which label
types it provides, how its source classes map to schema classes (`normal` and `ignore` are also
allowed targets), how its attribute values map, and the prefix that keeps its person ids apart
from other datasets. Check every mapping with:

```bash
parallax data validate-mapping
parallax data validate-labels path/to/labels.jsonl
```

A label file with an unknown type, class, attribute or value is rejected with a message that
names the record and the field.

## Changing the schema

Bump `SCHEMA_VERSION`, add an entry to `MIGRATIONS` in `parallax/core/labels.py` that says what
changed and how older label files are read, update this page, and update every mapping in the
same commit.

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 9 November 2026 | First version. |
