"""Platform configuration.

One YAML file describes a deployment (a site): its cameras, which perception backends to use,
the Re-ID and cascade thresholds, the reasoning model and where the store lives. Values can be
overridden with environment variables of the form ``PARALLAX__SECTION__KEY``.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from parallax.core.schemas import Camera, Severity


class PerceptionConfig(BaseModel):
    detector: str = Field(default="motion", description="rfdetr | motion | sidecar")
    cache: Optional[str] = Field(
        default=None,
        description="Perception cache built with `parallax perception cache` (on a GPU); when set, the live pipeline reads each frame's detections, tracks, poses and appearance embeddings from it",
    )
    fallback_detector: Optional[str] = Field(
        default=None, description="With detector sidecar: the detector for frames that ship no ground-truth boxes (motion | rfdetr)"
    )
    detector_threshold: float = 0.45
    rfdetr_size: str = "base"
    tracker: str = Field(default="bytetrack", description="bytetrack | iou")
    pose: str = Field(default="none", description="rtmpose | heatmap_onnx | sidecar | none")
    pose_model: Optional[str] = Field(default=None, description="With pose heatmap_onnx: path of the ONNX top-down heatmap model, such as HRNet")
    device: str = Field(default="cuda", description="cuda | cpu, where ONNX perception models such as RTMPose run")
    sample_fps: float = 5.0
    min_person_height: int = 40
    track_lost_seconds: float = 1.5
    slice_grid: str = Field(
        default="",
        description="Run the detector on overlapping crops as well as the whole frame, for example 2x2 (columns x rows). Finds small people in the back rows and at the sides, and separates people sitting close together. Costs one detector run per crop",
    )
    slice_overlap: float = Field(default=0.2, description="Share of each crop shared with its neighbour, so a person on a crop edge is whole in one of them")
    track_match_threshold: float = Field(
        default=0.8,
        description=("ByteTrack's matching distance, one minus the overlap needed to continue a track. 0.8 lets a track jump to a box "
                     "that overlaps by only 20 percent, which swaps ids between neighbours in a crowded room. 0.5 needs half the overlap"),
    )


class ReIDConfig(BaseModel):
    embedder: str = Field(default="auto", description="auto | bundle | histogram")
    adaptive_tau: float = Field(default=0.93, description="Keep a crop only if its similarity to every kept crop is below this")
    min_crops: int = 2
    max_crops: int = 12
    clean_max_occlusion: float = Field(default=0.25, description=("Largest share of a person's box that another person's box may cover for "
        "the frame to count as clean. Only clean frames give kept crops and the appearance mean, so a lower value keeps a "
        "second person out of an enrolment picture at the cost of fewer usable frames in a crowd"))
    evidence_crop_height: int = Field(default=256, description=("Height in pixels of the person pictures saved for review. A crop keeps "
        "its own shape and is only ever shrunk to this height, never enlarged, so a small person is stored at full detail"))
    purity_split_threshold: float = 0.35
    chunk_inherit_min_similarity: float = Field(
        default=0.0,
        description=("A later chunk of a long stay inherits the first chunk's id only if its appearance is at least this similar to that "
                     "identity. Otherwise it is matched again like a new sighting. 0 keeps the old behaviour of inheriting without a check. "
                     "This catches a tracker that jumped from one seated person to the next"),
    )
    camera_norm_lambda: float = 0.4
    tau_accept: float = 0.72
    tau_reject: float = 0.55
    min_known_frames: int = Field(
        default=0,
        description=("Fewest sampled frames a tracklet needs before it may be declared a known person; a shorter one that would "
                     "match is left ambiguous. A one or two second glimpse matched people who only shared a colour of top. 0 turns "
                     "the check off"),
    )
    min_known_reliability: float = Field(
        default=0.0,
        ge=0.0, le=1.0,
        description=("The better channel's reliability (visibility and kept crops for appearance, walking frames and keypoint "
                     "confidence for gait) a tracklet needs before it may be declared a known person, even if its score clears "
                     "tau_accept with a clean margin: a near-empty sighting, barely visible and built from only the bare minimum "
                     "number of kept crops, can still score a false match by chance against the wrong identity. A tracklet below "
                     "this floor is left ambiguous instead. 0 turns the check off (D-27's P279 case: 0.55 visibility, 2 kept "
                     "crops, the minimum, which the reliability formula alone treats as full confidence)"),
    )
    margin_ambiguous: float = 0.04
    calibration_wrong_cost: float = Field(default=4.0, ge=1.0, description=("How many correctly identified seconds one wrongly "
        "identified second costs when site calibration chooses the accept threshold. A higher value makes the site leave more people "
        "without an id rather than give someone a stranger's id. 4 was best of 2, 4 and 8 on the CHIRLA site "
        "(results/reid_wrong_id_sweep_chirla.json)"))
    max_outfits: int = 4
    outfit_merge_sim: float = 0.88
    routing_half_life_hours: float = 12.0
    gait_min_walking_frames: int = 12
    gait_min_keypoint_conf: float = 0.35
    gait_weight_max: float = 0.7
    face_weight_max: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Largest weight the face channel takes in a match, beside appearance (weight up to 1) and gait. A face does not "
            "change with clothes, so its weight does not fade with the time since the person was last seen. 0 turns the "
            "channel off; it stays off until a site measurement shows it helps (M1)"
        ),
    )
    face_min_count: int = Field(default=2, ge=1, description="Usable faces a tracklet needs before it carries a face vector")
    face_min_score: float = Field(default=0.8, ge=0.0, le=1.0, description="Face detector score below which a face is not used")
    gait_memo: Optional[str] = Field(
        default=None,
        description=(
            "File of gait vectors computed earlier on a GPU (GaitMemo), read so a CPU replay of the same site skips the "
            "gait model for every sequence it holds. Ignored when it was made with another gait model"
        ),
    )
    gait_memo_record: bool = Field(default=False, description="Add every gait vector this run computes to the gait_memo file")
    assignment_window_seconds: float = 4.0
    max_tracklet_seconds: float = Field(
        default=0.0,
        description=(
            "A stay in one camera longer than this is cut into chunks, so a person who sits in view still gets an id. "
            "0 turns chunking off. Chunks are decided on less evidence than a whole stay, which cost identity precision on the "
            "walking-only synthetic demo, so enable it per site where people stay in view for minutes"
        ),
    )
    provisional_merge_sim: float = 0.86
    live_label_interval_seconds: float = 1.0
    embed_every_n_frames: int = Field(
        default=1, description="Embed each track's appearance on every n-th sampled frame only; 1 embeds every frame"
    )
    live_reserve_min_clean: int = Field(
        default=5,
        description=(
            "Clean frames after which a person who matches nobody in the gallery is shown with a reserved new id at once, "
            "instead of 'new?' until they leave; 0 turns reservation off"
        ),
    )
    site_calibration: Optional[str] = Field(
        default=None, description="JSON written by 'parallax reid calibrate'; overrides bundle calibration for this site"
    )
    consolidate_every_seconds: float = Field(
        default=0.0,
        description="Revisit past decisions this often (seconds of footage): assign ambiguous tracklets and merge split identities. 0 turns it off",
    )
    restore_seen_hours: float = Field(
        default=24.0,
        description=(
            "On a restart, the decided tracklets of this many hours before the last stored one are reloaded for consolidation, "
            "so it can still compare against them. 0 reloads all of them (memory grows with the store)"
        ),
    )
    recognise_replays: bool = Field(
        default=True,
        description=(
            "Treat a tracklet whose boxes repeat a stored tracklet of the same camera at the same recorder times as that "
            "observation seen again (the recording was played again): it takes the stored id and teaches the gallery nothing"
        ),
    )
    seat_prior_bonus: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Score added to a candidate identity that was last seen on the same camera in the same place in the picture (a seated "
            "person whose track broke), within seat_prior_gap_seconds. 0 turns the seat prior off. A site calibration file may set "
            "it too (seat_prior_bonus and the other seat_prior keys), which wins over this value"
        ),
    )
    seat_prior_iou: float = Field(default=0.5, ge=0.0, le=1.0, description="Overlap of the two boxes at which two sightings count as the same seat")
    seat_prior_gap_seconds: float = Field(default=600.0, ge=0.0, description="Longest gap after which the seat prior still applies")
    seat_prior_min_score: float = Field(
        default=0.7, description="Raw score a candidate needs before the seat prior may add to it, so a seat never matches a stranger alone"
    )
    seat_prior_cameras: list[str] = Field(
        default_factory=list, description="Cameras where people sit (classrooms); the seat prior applies only there. Empty means every camera"
    )
    enrol_min_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "A tracklet shorter than this that matches nobody is left ambiguous instead of enrolling a new id, on the cameras in "
            "enrol_min_cameras (all cameras when that list is empty). In a classroom most such glimpses are a seated student seen "
            "for a moment between two neighbours, who already has an id. 0 turns the rule off; a site calibration file may set it"
        ),
    )
    enrol_min_cameras: list[str] = Field(default_factory=list, description="Cameras where enrol_min_seconds applies; empty means every camera")
    topology_links: list[list[Any]] = Field(
        default_factory=list,
        description=(
            "Direct links between cameras as [camera_a, camera_b, shortest_s, longest_s] (parallax/modules/reid/topology.py). A "
            "match that needs a faster move than the shortest path through the links is ruled out, and a match across a direct link "
            "inside its transit window gets topology_bonus. Empty turns the topology off; a site calibration file may set it too"
        ),
    )
    topology_indirect_min_seconds: float = Field(
        default=0.0, ge=0.0, description="Least time between two topology cameras that are not directly linked, whatever the path sum says"
    )
    topology_bonus: float = Field(default=0.0, ge=0.0, description="Score added to a candidate last seen on a directly linked camera within the link's window")
    topology_min_score: float = Field(default=0.7, description="Raw score a candidate needs before the topology bonus may add to it")
    same_camera_overlap_tolerance_seconds: float = Field(
        default=0.5,
        ge=0.0,
        description=(
            "Overlap in time on the same camera that does not count as being seen twice at once. Two ids of one person whose "
            "tracks flicker overlap by a second or two, which ruled out their merge for the rest of the hour. 0.5 is the old "
            "behaviour; a site calibration file may set it too (same_camera_overlap_tolerance_seconds)"
        ),
    )
    consolidate_margin: float = Field(default=0.05,description="Lead over the runner-up an ambiguous tracklet needs to join an identity")
    consolidate_merge: Optional[float] = Field(
        default=None, description="Linkage at which two identities are merged; defaults to the calibrated accept threshold"
    )
    zones: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Cameras grouped by place (building, walkway). Moving between places takes at least zone_transit_seconds",
    )
    zone_transit_seconds: float = Field(
        default=300.0,
        description="Least time a person needs to get from one zone to another; a match that implies a faster move is ruled out",
    )
    companion_prior: bool = Field(
        default=False,
        description=(
            "Use who a person usually walks with as weak evidence for an ambiguous tracklet (Task 2.11). It is an inferred "
            "association between pseudonyms, so it stays off until the team and supervisor agree to run it on campus data"
        ),
    )
    companion_min_seconds: float = Field(default=3.0, description="Least time two tracklets must walk together for one sighting of a companion edge")
    companion_max_distance: float = Field(default=1.5, description="Largest distance between two walkers, in mean box heights")
    companion_min_days: int = Field(default=2, description="Distinct days an edge needs before it counts, so a queue or a lift does not create companions")
    companion_half_life_days: float = Field(default=45.0, description="An edge's evidence halves every this many days")
    companion_full_strength_seconds: float = Field(default=20.0, description="Decayed shared seconds at which the bonus reaches its cap")
    companion_bonus_steps: float = Field(default=1.0, description="Cap of the bonus in calibrated steps, one step being margin_ambiguous")
    companion_reliability_factor: float = Field(default=0.6, description="A companion supported verdict keeps this share of its reliability")
    companion_buffer_seconds: float = Field(default=180.0, description="How long a decided tracklet stays available as a possible anchor")
    overlap_groups: list[list[str]] = Field(
        default_factory=list,
        description=(
            "Groups of cameras whose views overlap, so one person can be seen on two of them at the same time. "
            "Without this, being seen elsewhere at the same time rules a match out"
        ),
    )


class CascadeConfig(BaseModel):
    tier2_confident_harm: float = 0.80
    tier2_confident_normal: float = 0.25
    abandoned_seconds: float = 8.0
    abandoned_owner_distance: float = 2.5
    fall_aspect_ratio: float = 1.15
    fall_drop_fraction: float = 0.25
    protected_harms: list[str] = Field(default_factory=lambda: ["fall", "fight", "assault", "abandoned_object", "weapon"])
    abandoned_recheck_seconds: float = Field(default=5.0, description="Seconds after the Tier 1 flag at which Tier 2 checks the object is still there")
    # Crowding: more people in view than a camera's capacity, or than a multiple of its usual count.
    crowding: bool = Field(default=True, description="Flag crowding on every camera")
    crowding_capacity: dict[str, int] = Field(default_factory=dict, description="Camera id to the most people it should show at once; a camera without one uses its running median")
    crowding_median_multiple: float = Field(default=1.8, description="Flag when the people in view reach this multiple of the camera's running median count")
    crowding_min_people: int = Field(default=10, description="Never flag fewer people than this on the median rule")
    crowding_baseline_seconds: float = Field(default=1800.0, description="Footage seconds of occupied frames the running median covers")
    crowding_warmup_seconds: float = Field(default=300.0, description="Occupied footage seconds a camera needs before its median rule is used")
    crowding_sustain_seconds: float = Field(default=20.0, description="Seconds the count must stay above the limit before Tier 1 flags")
    crowding_min_score: float = Field(default=0.5, description="Detector score a box needs to count in the Tier 2 recount")
    crowding_cooldown_seconds: float = Field(default=600.0, description="Seconds before the same camera is flagged for crowding again")
    crowding_severity: Severity = Severity.medium
    # Phone use in class: a pose cue at Tier 1, the local vision model on the person's crop at Tier 2.
    phone_use: bool = Field(default=True, description="Flag phone use during a timetabled class")
    phone_class_only: bool = Field(default=True, description="Flag phone use only while the timetable has a class in the camera's room")
    phone_tier1: Literal["vlm", "pose"] = Field(default="vlm", description="What raises a phone event: the local vision model looking at each person in a class on a crop of that person alone, or the older pose rule (used anyway when no vision model is configured)")
    phone_scan_seconds: float = Field(default=60.0, description="Seconds between the vision model's looks at one person in a class")
    phone_recheck_seconds: float = Field(default=3.0, description="Seconds after a first yes before the second look, on a later frame of the same person")
    phone_max_inflight: int = Field(default=6, description="Most Tier 1 phone looks waiting for the model at once; more are put off to a later frame")
    phone_sustain_seconds: float = Field(default=5.0, description="Seconds of the person's history the phone pose must cover")
    phone_hand_at_face: bool = Field(default=False, description="Also treat a wrist at the face as a phone cue. Off: in 40 sampled campus phone events this cue raised 30 and none was a phone, because students rest a chin or cheek on a hand")
    phone_min_share: float = Field(default=0.7, description="Share of those samples that must show the phone pose")
    phone_cooldown_seconds: float = Field(default=300.0, description="Seconds before the same person is flagged for phone use again")
    phone_severity: Severity = Severity.low
    tier2_vlm: bool = Field(default=True, description="Use the local vision model (agent.vlm_base_url) for Tier 2 second looks that need one")
    tier2_vlm_wait_seconds: float = Field(default=20.0, description="Footage seconds a second look waits for the vision model before deciding without it")


class AgentConfig(BaseModel):
    provider: str = Field(
        default="scripted",
        description=(
            "openai_compatible (the settled choice: a local Qwen3 server) | scripted | replay. "
            "anthropic and groq are hosted APIs, allowed only when the site's data_class is public"
        ),
    )
    model: str = "qwen3:8b"
    base_url: Optional[str] = "http://localhost:11434/v1"
    api_key_env: Optional[str] = None
    fallback_provider: Optional[str] = Field(default="openai_compatible")
    fallback_model: Optional[str] = "qwen3:8b"
    fallback_base_url: Optional[str] = "http://localhost:11434/v1"
    lab_hosts: list[str] = Field(
        default_factory=list,
        description="Host names inside the lab network that are not private addresses, for example a workstation's DNS name",
    )
    vlm_base_url: Optional[str] = Field(default=None, description="OpenAI-compatible endpoint serving Qwen3-VL-2B")
    vlm_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    llm_timeout_s: float = Field(default=90.0, description="Seconds to wait for one answer from the reasoning model. A 4B model on a CPU needs several minutes for a long prompt")
    ablation: str = Field(
        default="none",
        description=(
            "none | no_abstention | no_board. An evaluation switch for the agent case suite, never for a live site: "
            "no_abstention removes 'insufficient' from the verdicts and keeps an unsupported verdict; no_board hides the "
            "evidence board from the model, which then sees raw tool output, and the citation guardrail cannot apply"
        ),
    )
    max_rounds: int = 8
    max_seconds: float = 60.0
    max_cost_usd: float = 0.05
    # US dollars per million tokens. A local model costs nothing per token, so the default is 0 and the
    # cost budget never stops it; rounds and time bound it instead. A site on a hosted API sets its prices.
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0


class ActivityConfig(BaseModel):
    window_seconds: float = 300.0


class SpatialConfig(BaseModel):
    """Where each camera looks on the ground (Phase A P3). Empty on a site without camera models."""

    camera_models: dict[str, str] = Field(
        default_factory=dict,
        description="Camera id to its KRTD camera model file (intrinsics K, rotation R, translation T, distortion D)",
    )
    origin_lat: Optional[float] = Field(default=None, description="Latitude of the origin of the models' east, north, up frame")
    origin_lon: Optional[float] = Field(default=None, description="Longitude of that origin")
    ground_z_m: float = Field(default=0.0, description="Height of the ground plane in the models' frame, in metres")
    frame_rotation_deg: float = Field(
        default=0.0,
        description=(
            "Counterclockwise rotation, about the origin, that turns the models' frame into true east and north. MEVA "
            "site A needs 180: with it, ground paths meet the public GPS tracks; without it, almost none do"
        ),
    )
    max_range_m: float = Field(
        default=250.0, description="A foot point that lands farther than this from its camera is dropped as a projection near the horizon"
    )
    path_step_s: float = Field(default=0.5, description="Seconds between the points of a ground path")
    truth_gps: Optional[str] = Field(
        default=None, description="Public GPS truth of the actors, one JSON object per line (gzip allowed), with utc, lat, lon and logger"
    )
    transitions_file: Optional[str] = Field(
        default=None, description="Learned camera to camera transition times, written by parallax spatial transitions"
    )
    transition_slack_s: float = Field(
        default=2.0, description="A move faster than the fastest learned transit by more than this is treated as impossible"
    )
    layout_file: Optional[str] = Field(
        default=None,
        description=(
            "A floor plan of the site for the 3D view (JSON: floors, walls, rooms, labels and where each camera stands), used "
            "where the cameras have no KRTD model, such as the campus until its scans arrive"
        ),
    )
    site_mesh: Optional[str] = Field(
        default=None,
        description=(
            "GLB of the site's buildings in the 3D view's frame (x east, y up, z south, metres), made from a public site "
            "model by scripts/meva/site_mesh.py. It lives in the data folder, never in git"
        ),
    )
    layout_ids: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Site camera id to the camera id the floor plan uses, for a site whose ids differ from the plan's (a local "
            "campus site with id cr01 for the plan's F01). Ids that match the plan need no entry"
        ),
    )


class AnalyticsConfig(BaseModel):
    truth_dir: Optional[str] = Field(
        default=None,
        description=(
            "Folder of public ground truth the analytics are checked against, such as configs/meva/site_a with its "
            "activities.jsonl. Empty on a site without public truth; the analytics then say so"
        ),
    )
    truth_fps: float = Field(default=30.0, description="Frame rate of the original recordings the truth frame numbers count in")
    bin_seconds: float = Field(default=300.0, description="Default time bin of the occupancy series")
    visit_gap_seconds: float = Field(
        default=60.0, description="Two sightings of one person in one zone closer than this are one visit when measuring dwell time"
    )
    synthetic: bool = Field(
        default=False,
        description="The site's records are invented (parallax demo classes); every analytic and the web app say so, and none is a result",
    )
    scene_hold_seconds: float = Field(
        default=1800.0, description="Longest a room state record speaks for when the next one is later, so a night without records is not counted as empty"
    )
    class_bin_seconds: float = Field(default=120.0, description="Time bin of the class analytics, the two minute head count of the ground truth sheets")
    late_after_seconds: float = Field(default=600.0, description="A person first seen this long after a class starts counts as a late arrival")
    early_exit_seconds: float = Field(default=600.0, description="A person last seen this long before a class ends counts as an early exit")


class AnalysisConfig(BaseModel):
    interval_minutes: float = Field(default=30.0, description="Site time between two attire analysis reports (Task 2.12); 0 turns the job off")
    min_stratum_size: int = Field(default=5, description="Fewest tracklets in a stratum before rates are reported without a small sample warning")
    proposal_min_confidence: float = Field(default=0.8, description="A model proposed tag counts in the analysis only at or above this confidence")


class StoreConfig(BaseModel):
    url: str = "sqlite:///runs/parallax.db"
    evidence_dir: str = "runs/evidence"
    eventlog_path: str = "runs/eventlog.jsonl"
    artifacts_dir: str = "artifacts"


class LiveConfig(BaseModel):
    mode: Literal["replay", "realtime"] = Field(
        default="replay",
        description=(
            "replay: every sampled frame is processed in order, however slow, and agent cases run in footage order, so the "
            "same footage, bundles and config always give the same identities and events. realtime: for live cameras; frames "
            "are dropped when processing falls behind the clock and cases run on a worker thread, so runs can differ"
        ),
    )
    seed: int = Field(default=0, description="Seed of every random number generator in a run, recorded in the event log")
    session_gap_s: float = Field(
        default=120.0,
        description=(
            "A stretch longer than this without footage ends a playback session: the next recordings start a new one and "
            "the clock jumps over the gap. Sites recorded in short clips spread over a day (MEVA) play clip group by clip group"
        ),
    )
    realtime: bool = Field(default=True, description="Pace recorded footage to the wall clock (times speed). Pacing alone never changes results")
    speed: float = 1.0
    loop: bool = False
    stream_jpeg_quality: int = 70
    stream_max_width: int = 640
    # The wall's small tiles stay at stream_max_width, where a 34-person classroom leaves each
    # box too small to read. A single camera opened for its own detail gets this larger frame
    # instead, with no box or label drawn in, since that view draws its own from live track data.
    raw_jpeg_quality: int = 85
    raw_max_width: int = 1600
    window_s: Optional[list[float]] = Field(
        default=None,
        description="Play only this window of each recording, as [start, end] seconds. Set it to the window a perception cache covers, so the replay does not run on past the detections",
    )
    descriptions_file: Optional[str] = Field(
        default=None,
        description="description.jsonl written by parallax annotate auto. Its text is drawn under each person on the wall when the tracklet ids match",
    )


class AuthConfig(BaseModel):
    required: bool = Field(
        default=False,
        description="Require sign in and enforce roles on the whole API. Site files for real use set it to true",
    )
    allow_signup: bool = Field(default=True, description="People may request an account, which an admin approves")
    session_hours: float = 12.0
    google_client_id: Optional[str] = Field(
        default=None, description="OAuth client id for Google sign in; Google sign in is off when this is empty"
    )
    allowed_email_domains: list[str] = Field(
        default_factory=list, description="Only emails at these domains may sign up or use Google sign in, for example seecs.edu.pk"
    )
    public_url: str = Field(default="", description="Address people use to reach this site, for links in reset emails")


class SearchConfig(BaseModel):
    image_queries_per_hour: int = Field(default=20, description="Search by photo calls one user (or the agent) may make per hour")
    image_min_reason_chars: int = Field(default=15, description="Shortest reason an operator must give for a search by photo")
    image_max_window_hours: float = Field(default=72.0, description="Longest time window one search by photo may cover")
    image_max_upload_mb: float = Field(default=8.0, description="Largest photo accepted for a search by photo")
    image_max_results: int = Field(default=30, description="Most tracklets one search by photo returns")
    mask_faces: bool = Field(default=True, description="Hide faces in a search photo before it is embedded. Masked is the default because it keeps the search about clothing and build")
    vlm_rerank: bool = Field(default=False, description="Show the best results to the local vision model (agent.vlm_base_url) and re-order them by whether the person fits the query")
    vlm_rerank_top: int = Field(default=8, description="How many of the best results the vision model looks at, one call each")
    vlm_rerank_weight: float = Field(default=0.5, description="Share of the final score that comes from the vision model's answer, 0 to 1")
    allow_unmasked: bool = Field(default=True, description="Let an operator turn the mask off for one search. The choice is written to the event log with the search")
    understand_query: bool = Field(default=False, description="Have the local reasoning model (agent.base_url) read each query for the sex it asks for and the things the person holds or carries, instead of fixed word lists; the word rules remain the fallback")
    understand_timeout_s: float = Field(default=20.0, description="Seconds to wait for the reasoning model's reading of a query before the word rules are used")
    captions: bool = Field(default=True, description="Match the things a query names against the vision model's stored description of each tracklet (scripts/campus/caption_tracklets.py)")
    caption_weight: float = Field(default=0.5, description="Share of the score that comes from the description match when a query names things a person holds or carries")
    group_window_s: float = Field(default=120.0, description="An unidentified result joins a person's row when seen on the same camera within this many seconds of one of its tracklets")
    group_min_similarity: Optional[float] = Field(default=None, description="Appearance cosine an unidentified result needs to join a row; None uses Module 2's accept threshold")
    sex_margin: float = Field(default=0.3, description="A query naming a sex drops a person only when the Female probability is this far beyond its threshold on the wrong side (0.3 measured on the annotated campus clips)")
    sex_vlm_check: bool = Field(default=True, description="When a query names a sex, ask the local vision model (agent.vlm_base_url) about the best results and drop the other sex")
    sex_vlm_top: int = Field(default=40, description="At most this many of the best results are checked for sex by the vision model, one call each, stopping once a full page survives")


class CvatConfig(BaseModel):
    base_url: str = Field(
        default="http://localhost:8080",
        description="Address of the self hosted CVAT. On a campus site it must be on the lab network. Credentials are read from the CVAT_USERNAME and CVAT_PASSWORD environment variables, never from a file",
    )
    proxy_width: int = Field(default=640, description="Proxy clips are downscaled to this width before upload, and boxes are scaled back on import")
    label: str = "person"


class AnnotationConfig(BaseModel):
    camera_profiles: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=("What is usual for each camera, by camera id: location and a baseline such as loiter_seconds and fast_speed_px_s. "
                     "A classroom sets loiter_seconds to 0, because everyone is meant to stay seated there"),
    )
    cvat: CvatConfig = Field(default_factory=CvatConfig)
    blur_faces: bool = Field(
        default=False,
        description="Blur heads in the evidence an annotator sees. Off by default: annotators are vetted lab members and need to see people to judge a pair",
    )


class SemesterConfig(BaseModel):
    """One semester's timetable. Each class is read from the semester whose dates cover it."""

    name: str = Field(description="Semester name shown with its classes, such as Fall 2026")
    start: date = Field(description="First day of the semester's timetable")
    end: date = Field(description="Last day of the semester's timetable")
    timetable_file: str = Field(description="CSV of room, weekday, start, end, section, course_code, course_title and optionally teacher")


class TimetableConfig(BaseModel):
    semesters: list[SemesterConfig] = Field(default_factory=list, description="One timetable per semester; takes the place of timetable_file")
    timetable_file: Optional[str] = Field(default=None, description="CSV of room, weekday, start, end, section, course_code, course_title")
    rooms_file: Optional[str] = Field(default=None, description="CSV of camera_id, room, kind that says which room each camera watches")
    timezone: str = Field(default="Asia/Karachi", description="Time zone the timetable's wall-clock times are in")

    @property
    def configured(self) -> bool:
        return bool(self.semesters or self.timetable_file)


class AlertsConfig(BaseModel):
    """The alert engine (``parallax.alerts``). Rules live in the store and are edited in the web app;
    ``rules`` only seeds a site that has none yet (otherwise the defaults are used)."""

    rules: list[dict[str, Any]] = Field(default_factory=list, description="Rules that seed a new site, as AlertRule documents")
    push: bool = Field(default=False, description="Send phone notifications through Firebase Cloud Messaging")
    push_on_campus: bool = Field(
        default=True,
        description=(
            "Push on a campus site (allowed by the team decision DEC-04, v0.4). The notification carries no text from "
            "footage, only a fixed message and the alert id. Set false to keep a campus site's alerts in the web app only"
        ),
    )
    fcm_project_id: str = Field(default="", description="Firebase project id; empty disables push")
    fcm_credentials_file: Optional[str] = Field(default=None, description="Firebase service account JSON. Never committed")
    web_base_url: str = Field(
        default="",
        description="Public HTTPS address of the web app, such as the tunnel; a push opens the alert there. FCM accepts only an HTTPS link, so with none the push has no link",
    )
    movement_track_ttl_s: float = 10.0
    health_check_every_s: float = 1.0
    watchlist_max_days: int = Field(default=90, ge=1, le=365, description="Longest an operator may put an identity on the watchlist before it must be renewed")


class Settings(BaseModel):
    site: str = "demo"
    timezone: str = Field(
        default="Asia/Karachi",
        description=(
            "IANA time zone the site's recordings are named and timed in, such as Asia/Karachi, or Etc/GMT+4 for a fixed "
            "UTC-4. Naive start times are read in it, so a recording gets the same Unix time on every machine"
        ),
    )
    strict_models: Optional[bool] = Field(
        default=None,
        description="Stop at start up when a stand-in model would run. Unset means on for every site except the synthetic demo",
    )
    allow_standins: list[str] = Field(
        default_factory=list,
        description="Stand-ins this site may use on purpose, by key, for example detector:sidecar. Each one is reported with every output",
    )
    build: Literal["research", "product"] = Field(
        default="research",
        description=(
            "research loads any bundle whose terms allow research use (the Final Year Project build). product loads "
            "bundles tagged product only, and refuses any other at load time"
        ),
    )
    data_class: Literal["campus", "public"] = Field(
        default="campus",
        description=(
            "campus: the site holds campus footage, so nothing derived from it may leave the lab network and hosted "
            "model APIs are refused. public: only public datasets, where a hosted API may be used as an experiment. "
            "The default is campus so that a site file which forgets the field fails safe"
        ),
    )
    eval_pushgateway_url: Optional[str] = Field(
        default=None,
        description="Base URL of a Prometheus Pushgateway. When set, a web-triggered evaluation run pushes its numbers "
        "there under job parallax_eval, for the Model quality Grafana dashboard; unset, nothing is pushed automatically",
    )
    cameras: list[Camera] = Field(default_factory=list)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    reid: ReIDConfig = Field(default_factory=ReIDConfig)
    cascade: CascadeConfig = Field(default_factory=CascadeConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    activity: ActivityConfig = Field(default_factory=ActivityConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    annotation: AnnotationConfig = Field(default_factory=AnnotationConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    spatial: SpatialConfig = Field(default_factory=SpatialConfig)

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, v: str) -> str:
        from parallax.core.sitetime import zone_of

        zone_of(v)
        return v

    @model_validator(mode="after")
    def _start_times_on_the_site_clock(self) -> "Settings":
        """A start time without a zone is a wall-clock reading on the site's clock."""
        from parallax.core.sitetime import zone_of

        z = zone_of(self.timezone)
        for cam in self.cameras:
            if cam.start_time is not None and cam.start_time.tzinfo is None:
                cam.start_time = cam.start_time.replace(tzinfo=z)
        return self
    timetable: TimetableConfig = Field(default_factory=TimetableConfig)
    clock_offsets_file: Optional[str] = Field(
        default=None,
        description="YAML with an 'offsets' mapping of camera id to seconds; fills clock_offset_s of cameras that do not set it",
    )
    modules: dict[str, str] = Field(
        default_factory=lambda: {"reid": "production", "anomaly": "production", "search": "production"},
        description="Which registry version each module loads: production, latest, or an explicit version",
    )

    @property
    def site_id(self) -> str:
        """The site's id, which every stored document carries (``site`` in older site files)."""
        return self.site


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    for key, value in os.environ.items():
        if not key.startswith("PARALLAX__"):
            continue
        parts = [p.lower() for p in key.split("__")[1:]]
        node = data
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return data


def load_settings(path: Optional[str | Path] = None) -> Settings:
    data: dict[str, Any] = {}
    if path:
        p = Path(path)
        data = yaml.safe_load(p.read_text()) or {}
        base_dir = p.parent.parent if p.parent.name in {"sites", "configs"} else p.parent
        for cam in data.get("cameras", []):
            src = cam.get("source", "")
            if src and "://" not in src and not Path(src).is_absolute():
                candidate = (Path.cwd() / src)
                cam["source"] = str(candidate if candidate.exists() else (base_dir / src))
    data = _apply_env_overrides(data)
    # "site_id" is the name used by newer site files; "site" by older ones. They name the same thing.
    if "site_id" in data:
        sid = data.pop("site_id")
        if data.get("site") not in (None, sid):
            raise ValueError(f"site file sets both site ({data['site']}) and site_id ({sid}); keep one")
        data["site"] = sid
    offsets_file = data.get("clock_offsets_file")
    if offsets_file:
        apply_clock_offsets(data.get("cameras", []), read_clock_offsets(_resolve_relative(offsets_file, path)))
    settings = Settings(**data)
    # Every camera belongs to the site whose file lists it.
    for cam in settings.cameras:
        cam.site = settings.site
    return settings


def _resolve_relative(target: str, site_path: Optional[str | Path]) -> Path:
    p = Path(target)
    if p.is_absolute() or (Path.cwd() / p).exists() or not site_path:
        return p
    sp = Path(site_path)
    base = sp.parent.parent if sp.parent.name in {"sites", "configs"} else sp.parent
    return base / p


def read_clock_offsets(path: str | Path) -> dict[str, float]:
    """Camera id to clock offset in seconds, from a YAML file with an ``offsets`` mapping."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"clock offsets file {p} not found")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {str(k): float(v) for k, v in (data.get("offsets", data) or {}).items()}


def apply_clock_offsets(cameras: list[dict[str, Any]], offsets: dict[str, float]) -> None:
    """Fill clock_offset_s on each camera entry that does not set it explicitly."""
    for cam in cameras:
        if "clock_offset_s" not in cam and str(cam.get("camera_id")) in offsets:
            cam["clock_offset_s"] = offsets[str(cam["camera_id"])]
