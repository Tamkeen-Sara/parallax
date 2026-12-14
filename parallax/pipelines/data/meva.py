"""MEVA site A for Phase A: choose the cameras and clips, download them, and record what was fetched.

The selection rules are explained in ``scripts/meva/select_subset.py``, the command that prints a
selection before anything is downloaded. The same functions run inside the Kaggle notebook
``notebooks/kaggle/meva_site_a.py``, which repeats the selection with the same seed, downloads only
those clips from the public MEVA bucket, and writes ``manifest.json``. MEVA and MEVID are public data
under CC BY 4.0; nothing here touches campus data.
"""

from __future__ import annotations

import collections
import io
import json
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

BUCKET = "https://mevadata-public-01.s3.amazonaws.com"
REPO = "https://gitlab.kitware.com/meva/meva-data-repo/-/raw/master"
SOURCES = {
    "clip_table": f"{REPO}/metadata/meva-clip-camera-and-time-table.txt",
    "daily_status": f"{REPO}/metadata/meva-camera-daily-status.txt",
    "annotated": f"{REPO}/annotation/DIVA-phase-2/MEVA/kitware/list-of-annotated-meva-clips.txt",
    "gps_zip": f"{REPO}/metadata/gps/gps-for-released-meva-data.zip",
    "mevid_urls": "https://raw.githubusercontent.com/Kitware/MEVID/main/mevid-v1-video-URLS.txt",
    "mevid_annotations": f"{BUCKET}/mevid-annotations/mevid-v1-annotation-data.zip",
}
LICENCE = ('"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and IARPA, CC BY 4.0 '
           "(http://creativecommons.org/licenses/by/4.0/). MEVID annotations are derived from MEVA under the same licence.")
CLIP_RE = re.compile(r"^(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.([a-z]+)\.(G\d+)$")


def fetch(name: str, cache: Path) -> bytes:
    """A metadata file, downloaded once into the cache."""
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / Path(SOURCES[name]).name
    if not p.exists():
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "parallax-meva-subset"})
        with urllib.request.urlopen(req, timeout=120) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def list_sizes(prefix: str, cache: Path) -> dict[str, int]:
    """Sizes in bytes of every object under a bucket prefix, by key (cached)."""
    out_file = cache / f"sizes_{prefix.strip('/').replace('/', '_')}.json"
    if out_file.exists():
        return json.loads(out_file.read_text())
    sizes: dict[str, int] = {}
    token = None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        with urllib.request.urlopen(url, timeout=120) as r:
            text = r.read().decode()
        for key, size in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", text):
            sizes[key] = int(size)
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", text)
        if not m:
            break
        token = m.group(1)
    out_file.write_text(json.dumps(sizes))
    return sizes


@dataclass
class Clip:
    name: str  # date.start.end.site.camera
    date: str
    start: str
    camera: str
    site: str
    slot: str = ""  # reference five-minute slot, date.HH-MM-00
    camera_set: str = ""  # MEVA camera set (overlapping views), "" when none
    krtd: Optional[str] = None
    url: str = ""
    key: str = ""
    size: int = 0


@dataclass
class Metadata:
    clips: dict[str, Clip] = field(default_factory=dict)  # MEVID March clips with labels and GPS
    int_ext: dict[tuple[str, str], str] = field(default_factory=dict)  # (camera, date) -> int or ext
    gps_slots: set[str] = field(default_factory=set)
    tracklets_per_camera: collections.Counter = field(default_factory=collections.Counter)


def load(cache: Path) -> Metadata:
    md = Metadata()
    table = {}
    for line in fetch("clip_table", cache).decode().splitlines():
        f = line.split()
        if len(f) >= 4:
            table[f[0]] = f
    for line in fetch("daily_status", cache).decode().splitlines()[1:]:
        cam, date, ie = (line.split("|") + ["", "", ""])[:3]
        if cam:
            md.int_ext[(cam, date)] = ie.strip()
    annotated = {line.strip() for line in fetch("annotated", cache).decode().splitlines() if CLIP_RE.match(line.strip())}
    with zipfile.ZipFile(io.BytesIO(fetch("gps_zip", cache))) as z:
        md.gps_slots = {m.group(1) for n in z.namelist() if (m := re.search(r"(\d{4}-\d\d-\d\d\.\d\d-\d\d-\d\d)\.gpx$", n))}
    with zipfile.ZipFile(io.BytesIO(fetch("mevid_annotations", cache))) as z:
        for split in ("train", "test"):
            for row in z.read(f"mevid-v1-annotation-data/track_{split}_info.txt").decode().split("\n"):
                cols = row.split()
                if len(cols) == 5:
                    md.tracklets_per_camera[f"G{int(float(cols[4]))}"] += 1
    urls = [u.strip() for u in fetch("mevid_urls", cache).decode().splitlines() if u.strip()]
    for url in urls:
        name = url.rsplit("/", 1)[1].replace(".r13.avi", "")
        m = CLIP_RE.match(name)
        if not m or not name.startswith("2018-03") or name not in annotated:
            continue
        row = table.get(name)
        if row is None or row[1] not in md.gps_slots:
            continue
        cset = row[3] if re.match(r"^\d-\d+$", row[3]) else ""
        md.clips[name] = Clip(name, m.group(1), m.group(2), m.group(5), m.group(4), slot=row[1], camera_set=cset,
                              krtd=None if row[2] == "no-camera-model" else row[2], url=url, key=url.split(".com/", 1)[1])
    return md


def _non_overlapping_chain(cameras: Iterable[str], sets: dict[str, str]) -> int:
    """Number of views that see different places: one per camera set, plus every camera in none."""
    seen, alone = set(), 0
    for c in cameras:
        if sets.get(c):
            seen.add(sets[c])
        else:
            alone += 1
    return len(seen) + alone


def windows(md: Metadata, window_slots: int, min_coverage: float, min_cameras: int, max_cameras: int, rng: random.Random) -> list[dict]:
    by_day: dict[str, list[Clip]] = collections.defaultdict(list)
    for c in md.clips.values():
        by_day[c.date].append(c)
    found = []
    for date, clips in sorted(by_day.items()):
        slots = sorted({c.slot for c in clips})
        for i in range(0, max(1, len(slots) - window_slots + 1)):
            win = slots[i : i + window_slots]
            have: dict[str, list[Clip]] = collections.defaultdict(list)
            for c in clips:
                if c.slot in win:
                    have[c.camera].append(c)
            cams = [cam for cam, cs in have.items() if len({x.slot for x in cs}) >= min_coverage * len(win)]
            if len(cams) < min_cameras:
                continue
            sets = {cam: next((x.camera_set for x in have[cam] if x.camera_set), "") for cam in cams}
            krtd = {cam for cam in cams if any(x.krtd for x in have[cam])}
            # Keep the cameras with the most MEVID tracklets, camera models first among equals.
            ranked = sorted(cams, key=lambda c: (-md.tracklets_per_camera[c], c not in krtd, rng.random()))[:max_cameras]
            ie = {md.int_ext.get((cam, date), "") for cam in ranked}
            overl = [s for s, n in collections.Counter(sets[c] for c in ranked if sets[c]).items() if n >= 2]
            ok = {"int", "ext"} <= ie and overl and _non_overlapping_chain(ranked, sets) >= 3
            if not ok:
                continue
            chosen = [x for cam in ranked for x in have[cam]]
            found.append({
                "date": date, "slots": win, "cameras": sorted(ranked),
                "score": (sum(md.tracklets_per_camera[c] for c in ranked), len(krtd & set(ranked)), len(ranked), rng.random()),
                "clips": chosen, "camera_sets": {c: sets[c] for c in ranked},
                "indoor": sorted(c for c in ranked if md.int_ext.get((c, date)) == "int"),
                "outdoor": sorted(c for c in ranked if md.int_ext.get((c, date)) == "ext"),
                "overlapping_sets": sorted(overl),
            })
    return sorted(found, key=lambda w: w["score"], reverse=True)


def select(cache: Path, days: int = 2, window_slots: int = 24, min_coverage: float = 0.3, min_cameras: int = 8,
           max_cameras: int = 12, seed: int = 0) -> dict:
    rng = random.Random(seed)
    md = load(cache)
    ranked = windows(md, window_slots, min_coverage, min_cameras, max_cameras, rng)
    if not ranked:
        raise SystemExit("no window meets the rules; try --window-slots smaller or --min-coverage lower")
    picked = [ranked[0]]
    if days == 2:
        same = [w for w in ranked if w["date"] != picked[0]["date"] and len(set(w["cameras"]) & set(picked[0]["cameras"])) >= min_cameras // 2]
        if same:
            second = same[0]
            keep = set(picked[0]["cameras"])
            kept = sorted(set(second["cameras"]) & keep)
            second = {**second, "cameras": kept, "clips": [c for c in second["clips"] if c.camera in keep],
                      "camera_sets": {c: second["camera_sets"][c] for c in kept},
                      "indoor": [c for c in second["indoor"] if c in keep], "outdoor": [c for c in second["outdoor"] if c in keep],
                      "overlapping_sets": sorted({s for s, n in collections.Counter(second["camera_sets"][c] for c in kept if second["camera_sets"][c]).items() if n >= 2})}
            picked.append(second)
    sizes: dict[str, int] = {}
    for date in sorted({w["date"] for w in picked}):
        sizes.update(list_sizes(f"drops-123-r13/{date}/", cache))
    clips = []
    for w in picked:
        for c in sorted(w["clips"], key=lambda c: (c.camera, c.start)):
            c.size = sizes.get(c.key, 0)
            clips.append({"name": c.name, "url": c.url, "key": c.key, "bytes": c.size, "date": c.date, "slot": c.slot,
                          "camera": c.camera, "site": c.site, "camera_set": c.camera_set or None, "krtd": c.krtd})
    cameras = sorted({c["camera"] for c in clips})
    return {
        "site_id": "meva_a",
        "licence": LICENCE,
        "selection_seed": seed,
        "rules": {"days": days, "window_slots": window_slots, "min_coverage": min_coverage, "cameras": [min_cameras, max_cameras]},
        "sources": SOURCES,
        "windows": [{k: w[k] for k in ("date", "slots", "cameras", "camera_sets", "indoor", "outdoor", "overlapping_sets")} for w in picked],
        "cameras": [{"camera": cam, "mevid_tracklets_all_dates": md.tracklets_per_camera[cam],
                     "camera_model": next((c["krtd"] for c in clips if c["camera"] == cam and c["krtd"]), None)} for cam in cameras],
        "gps_slots": sorted({c["slot"] for c in clips}),
        "clips": clips,
        "total_bytes": sum(c["bytes"] for c in clips),
    }


def download(url: str, dest: Path, expected_bytes: int = 0, attempts: int = 4) -> int:
    """Download one public file to ``dest`` with retries; returns its size. A file already there
    with the expected size is kept."""
    import time

    if dest.exists() and expected_bytes and dest.stat().st_size == expected_bytes:
        return expected_bytes
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "parallax-meva-subset"})
            with urllib.request.urlopen(req, timeout=300) as r, part.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            size = part.stat().st_size
            if expected_bytes and size != expected_bytes:
                raise OSError(f"{url}: got {size} bytes, expected {expected_bytes}")
            part.replace(dest)
            return size
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return 0


def annotation_paths(dates: Iterable[str], cache: Path) -> dict[str, str]:
    """Repository path of every Kitware annotation file of the given dates, by file name. The
    repository files clips under hour folders that do not always match the clip's start hour, so
    the paths are listed rather than built."""
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for date in sorted(set(dates)):
        f = cache / f"annotation_tree_{date}.json"
        if not f.exists():
            found: dict[str, str] = {}
            page = 1
            while True:
                url = ("https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo/repository/tree"
                       f"?path=annotation/DIVA-phase-2/MEVA/kitware/{date}&recursive=true&per_page=100&page={page}")
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "parallax-meva-subset"}), timeout=120) as r:
                    items = json.loads(r.read().decode())
                found.update({i["name"]: i["path"] for i in items if i["type"] == "blob"})
                if len(items) < 100:
                    break
                page += 1
            f.write_text(json.dumps(found))
        out.update(json.loads(f.read_text()))
    return out


# Converters: the small truth files of site A, in the formats the platform reads.

def _activities(text: str, clip: dict) -> list[dict]:
    """Kitware KPF activities of one clip as flat rows (frame numbers at the clip's own frame rate)."""
    import yaml

    rows = []
    for item in yaml.safe_load(text) or []:
        act = (item or {}).get("act")
        if not act:
            continue
        span = (act.get("timespan") or [{}])[0].get("tsr0") or [None, None]
        rows.append({
            "clip": clip["name"], "camera": clip["camera"], "date": clip["date"],
            "activity": next(iter(act.get("act2") or {}), None), "activity_id": act.get("id2"),
            "start_frame": span[0], "end_frame": span[1],
            "actors": [a.get("id1") for a in act.get("actors") or []],
            "status": act.get("src_status"),
        })
    return rows


def _gps_points(gpx: bytes, slot: str) -> list[dict]:
    """Track points of one GPX slot: logger, UTC time, latitude, longitude, elevation."""
    import xml.etree.ElementTree as ET

    ns = {"g": "http://www.topografix.com/GPX/1/0"}
    root = ET.fromstring(gpx)
    out = []
    for trk in root.findall("g:trk", ns):
        logger = (trk.findtext("g:name", default="", namespaces=ns) or "").split()[0]
        for pt in trk.iter("{http://www.topografix.com/GPX/1/0}trkpt"):
            ele = pt.findtext("g:ele", default=None, namespaces=ns)
            out.append({"slot": slot, "logger": logger, "utc": pt.findtext("g:time", namespaces=ns),
                        "lat": float(pt.get("lat")), "lon": float(pt.get("lon")), "ele": float(ele) if ele else None})
    return out


def convert(selection: dict, cache: Path, out_dir: Path) -> dict:
    """Write the small site A files from the selection and the public metadata:

    - ``cameras.json``: each camera with its indoor or outdoor view per day, camera set
      (overlapping views), camera model file and MEVID tracklet count;
    - ``camera_models/*.krtd``: the KRTD camera models of the selected cameras;
    - ``activities.jsonl``: every Kitware evaluation level activity on the selected clips;
    - ``gps.jsonl.gz``: the actor GPS track points of the selected slots (UTC);
    - ``mevid_cameras.json``: MEVID identities and tracklets per selected camera (MEVID gives no
      clip or time per track, only the camera; see docs/mvp/BLOCKERS.md);
    - ``README.md``: sources, licence and counts.

    Returns the counts."""
    import gzip

    out_dir.mkdir(parents=True, exist_ok=True)
    md = load(cache)
    clips = selection["clips"]
    cams = sorted({c["camera"] for c in clips})
    dates = sorted({c["date"] for c in clips})
    sets = {c["camera"]: c["camera_set"] for c in clips if c["camera_set"]}
    cameras = []
    for cam in cams:
        krtd = next((c["krtd"] for c in clips if c["camera"] == cam and c["krtd"]), None)
        cameras.append({"camera": cam, "views": {d: md.int_ext.get((cam, d)) for d in dates if any(c["camera"] == cam and c["date"] == d for c in clips)},
                        "camera_set": sets.get(cam), "camera_model": f"camera_models/{krtd}" if krtd else None,
                        "clips": sum(1 for c in clips if c["camera"] == cam), "mevid_tracklets_all_dates": md.tracklets_per_camera[cam]})
    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=1))
    models = 0
    for krtd in sorted({c["krtd"] for c in clips if c["krtd"]}):
        dest = out_dir / "camera_models" / krtd
        if not dest.exists():
            download(f"{REPO}/metadata/camera-models/krtd/{krtd}", dest)
        models += 1
    acts = []
    paths = annotation_paths(dates, cache)
    for c in clips:
        p = cache / "activities" / f"{c['name']}.activities.yml"
        if not p.exists():
            download(f"{REPO}/{paths[c['name'] + '.activities.yml']}", p)
        acts.extend(_activities(p.read_text(encoding="utf-8"), c))
    with (out_dir / "activities.jsonl").open("w", encoding="utf-8") as f:
        for a in acts:
            f.write(json.dumps(a) + "\n")
    points = []
    with zipfile.ZipFile(io.BytesIO(fetch("gps_zip", cache))) as z:
        for n in sorted(z.namelist()):
            slot = Path(n).name.replace(".gpx", "")
            if slot in set(selection["gps_slots"]):
                points.extend(_gps_points(z.read(n), slot))
    with gzip.open(out_dir / "gps.jsonl.gz", "wt", encoding="utf-8") as f:
        for pt in points:
            f.write(json.dumps(pt) + "\n")
    ids: dict[str, set] = collections.defaultdict(set)
    tracks: collections.Counter = collections.Counter()
    with zipfile.ZipFile(io.BytesIO(fetch("mevid_annotations", cache))) as z:
        for split in ("train", "test"):
            for row in z.read(f"mevid-v1-annotation-data/track_{split}_info.txt").decode().split("\n"):
                cols = row.split()
                if len(cols) == 5:
                    cam = f"G{int(float(cols[4]))}"
                    if cam in cams:
                        ids[cam].add(int(float(cols[2])))
                        tracks[cam] += 1
    mevid = {cam: {"identities": len(ids[cam]), "tracklets": tracks[cam]} for cam in cams}
    mevid["_all_selected_cameras"] = {"identities": len(set().union(*ids.values())) if ids else 0, "tracklets": sum(tracks.values())}
    (out_dir / "mevid_cameras.json").write_text(json.dumps(mevid, indent=1))
    counts = {"cameras": len(cams), "clips": len(clips), "camera_models": models, "activities": len(acts),
              "activity_kinds": len({a["activity"] for a in acts}), "gps_points": len(points),
              "gps_loggers": len({p["logger"] for p in points}), "mevid_identities": mevid["_all_selected_cameras"]["identities"]}
    readme = [
        "# MEVA site A truth files",
        "",
        "Written by `scripts/meva/convert.py` from `configs/meva/site_a_selection.json` and the public MEVA",
        f"metadata. Licence: {LICENCE}",
        "",
        "The videos, the per frame boxes (KPF geom files), the coarse 3D site model and the aerial base",
        "layer are too large for git; they are in the Kaggle run output `meva-site-a` (see its",
        "`manifest.json`).",
        "",
        "| File | Contents |",
        "| --- | --- |",
        "| `cameras.json` | Each camera: indoor or outdoor view per day, MEVA camera set (cameras of one set overlap), camera model, clip count, MEVID tracklets |",
        "| `camera_models/` | KRTD camera models (intrinsics K, rotation R, translation T, distortion D) |",
        "| `activities.jsonl` | Kitware evaluation level activities: clip, camera, activity, start and end frame, actor track ids |",
        "| `gps.jsonl.gz` | Actor GPS points: five minute slot, logger id, UTC time, latitude, longitude, elevation. Video file names are local time, UTC-4 |",
        "| `mevid_cameras.json` | MEVID identities and tracklets per selected camera, over all MEVID dates |",
        "",
        "Counts: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()) + ".",
    ]
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return counts


def apply_proxies(site_text: str, proxies: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    """Set ``frame_size`` on every recording of a site file whose display proxy is in a cache.

    ``proxies`` is ``meta["proxies"]`` of a perception cache built with proxies: per recording
    name, the proxy file and the original frame size. The site file is edited as text so its
    comments stay. Returns the new text and the recordings that have no proxy in the cache.
    """
    out, missing = [], []
    lines = site_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = re.match(r"^(\s+)source: (\S+)\.mp4\s*$", line)
        i += 1
        if not m:
            continue
        if i < len(lines) and re.match(r"^\s+frame_size:", lines[i]):
            i += 1  # replaced below
        info = proxies.get(Path(m.group(2)).name)
        if info and info.get("frame_size"):
            w, h = info["frame_size"]
            out.append(f"{m.group(1)}frame_size: [{int(w)}, {int(h)}]")
        else:
            missing.append(Path(m.group(2)).name)
    return "\n".join(out) + ("\n" if site_text.endswith("\n") else ""), missing
