"""Module 3 runtime: natural-language person search keyed by Module 2 identities.

Module 3 does not repeat re-identification. Each closed tracklet gets a text-searchable
representation keyed by its Module 2 global id; a query ranks tracklets, and results are grouped
by person so the operator sees each person once with their sightings.

Two backends:
- ``search/text_image`` bundle (the IRRA-style matcher tuned on local clothing terms, exported to
  ONNX with its tokenizer): image and text towers in one embedding space.
- Attribute baseline (no weights): dominant colours of the upper and lower body from a foreground
  mask, matched against colour and garment words parsed from the query, including local garment
  terms such as kameez, shalwar, dupatta and abaya. It is transparent and weak, and exists so the
  search path works before the bundle is trained.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from parallax.core.onnx import onnx_providers
from parallax.core.sitetime import local
from parallax.modules.base import Module, ToolSpec, TrackletData
from parallax.modules.reid.embedders import HistogramEmbedder
from parallax.modules.search.attributes import OnnxAttributes, attribute_filter, parse_attributes
from parallax.modules.search.grouping import group_results
from parallax.modules.search.captions import KIND as CAPTION_KIND
from parallax.modules.search.captions import match as caption_match
from parallax.modules.search.image_query import ImageSearcher, ImageSearchError
from parallax.modules.search.sex import SexCheck, person_female, query_sex, sex_gate

# A word for a person's sex matches here (team decision DEC-11, v0.6), but its threshold is
# the untuned PA-100K default (CLAUDE.md, decision DEC-11, v0.6), not one checked on a
# labelled split the way an attire threshold is, so it never gates a tracklet out or in on its
# own; it only nudges the score, the same way a named colour does.
SEX_ATTRIBUTES = ("Female", "Male")
# Up to this many candidate tracklets are scored one by one against the query; beyond it the vector
# index's nearest neighbours are used.
SCORE_ALL_LIMIT = 50_000
# The sex check asks the local vision model this many rows at once, which matches its server slots.
SEX_VLM_WORKERS = 4

# Reference colours in HSV-friendly BGR, named the way operators describe clothing.
COLOUR_BGR = {
    "black": (25, 25, 25),
    "white": (230, 230, 230),
    "grey": (128, 128, 128),
    "red": (40, 40, 200),
    "maroon": (40, 20, 120),
    "orange": (30, 120, 240),
    "yellow": (40, 200, 230),
    "green": (60, 150, 50),
    "blue": (200, 120, 40),
    "navy": (110, 40, 20),
    "sky blue": (220, 170, 90),
    "brown": (40, 70, 120),
    "beige": (150, 190, 215),
    "pink": (180, 130, 230),
    "purple": (140, 50, 120),
}
SYNONYMS = {
    "gray": "grey",
    "dark blue": "navy",
    "light blue": "sky blue",
    "sky": "sky blue",
    "cream": "beige",
    "khaki": "beige",
    "dark red": "maroon",
    "burgundy": "maroon",
    "violet": "purple",
}
UPPER = {"shirt", "top", "t-shirt", "tshirt", "kameez", "kurta", "jacket", "hoodie", "sweater", "coat", "blouse", "dupatta", "upper"}
LOWER = {"trousers", "trouser", "pants", "jeans", "shalwar", "skirt", "shorts", "lower", "bottoms"}
FULL = {"abaya", "burqa", "gown", "dress"}


def _lab(bgr) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[list(bgr)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


COLOUR_LAB = {k: _lab(v) for k, v in COLOUR_BGR.items()}


def dominant_colours(crop: np.ndarray, top: int = 2) -> list[tuple[str, float]]:
    """Name the dominant colours of a crop region by nearest reference colour in Lab space."""
    if crop.size == 0:
        return []
    mask = HistogramEmbedder.foreground_mask(crop).astype(bool)
    px = crop[mask] if mask.sum() > 10 else crop.reshape(-1, 3)
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    names = list(COLOUR_LAB)
    refs = np.stack([COLOUR_LAB[n] for n in names])
    d = np.linalg.norm(lab[:, None, :] - refs[None], axis=2)
    votes = np.bincount(d.argmin(1), minlength=len(names)).astype(np.float32)
    votes /= votes.sum() + 1e-6
    order = np.argsort(-votes)[:top]
    return [(names[i], round(float(votes[i]), 3)) for i in order if votes[i] > 0.12]


def describe(crops: list[np.ndarray]) -> dict[str, Any]:
    ups, lows = {}, {}
    for c in crops[:4]:
        h = c.shape[0]
        for name, w in dominant_colours(c[int(h * 0.18): int(h * 0.55)]):
            ups[name] = ups.get(name, 0) + w
        for name, w in dominant_colours(c[int(h * 0.55): int(h * 0.95)]):
            lows[name] = lows.get(name, 0) + w
    norm = lambda d: sorted(((k, round(v / max(1, len(crops[:4])), 3)) for k, v in d.items()), key=lambda x: -x[1])[:2]
    return {"upper": norm(ups), "lower": norm(lows)}


def parse_query(q: str) -> dict[str, Any]:
    text = q.lower()
    for a, b in SYNONYMS.items():
        text = re.sub(rf"\b{a}\b", b, text)
    parsed: dict[str, Any] = {"upper": [], "lower": [], "any": [], "camera_id": None, "day": None, "after_hour": None, "before_hour": None}
    names = sorted(COLOUR_BGR, key=len, reverse=True)
    tokens = re.findall(r"[a-z\-]+|\d+", text)
    joined = " ".join(tokens)
    for name in names:
        for m in re.finditer(rf"\b{name}\b", joined):
            after = joined[m.end(): m.end() + 40].split()[:4]
            garment = next((w for w in after if w in UPPER | LOWER | FULL), None)
            slot = "upper" if garment in UPPER else "lower" if garment in LOWER else "any"
            if garment in FULL:
                parsed["upper"].append(name)
                parsed["lower"].append(name)
            elif name not in parsed[slot]:
                parsed[slot].append(name)
        joined = re.sub(rf"\b{name}\b", " ", joined)
    cam = re.search(r"\b(?:camera|cam)\s*0?(\d+)", text)
    if cam:
        parsed["camera_id"] = f"cam{int(cam.group(1)):02d}"
    day = re.search(r"\bday\s*(\d+)", text)
    if day:
        parsed["day"] = int(day.group(1))
    after = re.search(r"after\s+(\d{1,2})\s*(am|pm)?", text)
    if after:
        h = int(after.group(1)) + (12 if after.group(2) == "pm" and int(after.group(1)) < 12 else 0)
        parsed["after_hour"] = h
    before = re.search(r"before\s+(\d{1,2})\s*(am|pm)?", text)
    if before:
        parsed["before_hour"] = int(before.group(1)) + (12 if before.group(2) == "pm" and int(before.group(1)) < 12 else 0)
    return parsed


# Words the reasoning model sometimes lists as "things" that are the person, a place or a pose,
# not something held or carried; a description match on them would only add noise.
NOT_THINGS = {"person", "people", "someone", "somebody", "student", "students", "teacher", "teachers", "man", "men", "woman", "women",
              "girl", "boy", "lady", "guy", "any", "none", "clothing", "clothes", "corridor", "hallway", "classroom", "room",
              "sitting", "standing", "walking", "running", "seated"}


def clean_things(groups: list[list[str]]) -> list[list[str]]:
    """The things a reading names, without people, places, poses or empty fillers."""
    out = []
    for g in groups:
        words = [w for w in dict.fromkeys(g) if w and w not in NOT_THINGS and not w.startswith("[")]
        if words and g and g[0] not in NOT_THINGS:
            out.append(words)
    return out


def colour_score(doc: dict[str, Any], want: list[tuple[str, str]]) -> tuple[float, list[str]]:
    """Mean match, 0 to 1, of a tracklet's own stored dominant colours against ``want`` (slot,
    colour) pairs such as ``("upper", "white")``, and the words that matched. 0 when the
    tracklet's colours were never dominated by any of the named colours in that slot."""
    terms = doc.get("attributes", {}).get("appearance_terms", {})
    if not want:
        return 1.0, []
    score, matched = 0.0, []
    for slot, colour in want:
        pools = [terms.get("upper", []), terms.get("lower", [])] if slot == "any" else [terms.get(slot, [])]
        best = max((w for pool in pools for name, w in pool if name == colour), default=0.0)
        if best > 0:
            matched.append(f"{colour} {slot if slot != 'any' else 'clothing'}")
        score += min(1.0, best * 2)
    return score / len(want), matched


class SearchModule(Module):
    name = "search"

    def load(self, ctx) -> None:
        self.ctx = ctx
        self.bundle = ctx.bundle_dir("search", "text_image")
        self.backend = "attribute-baseline"
        self.text_image = None
        if self.bundle is not None:
            try:
                self.text_image = OnnxTextImage(self.bundle)
                self.backend = self.text_image.name
            except Exception as e:  # pragma: no cover
                ctx.log.append("module_warning", "search", {"error": str(e), "fallback": "attribute-baseline"})
        self.attributes: Optional[OnnxAttributes] = None
        attr_bundle = ctx.bundle_dir("search", "attributes")
        if attr_bundle is not None:
            try:
                self.attributes = OnnxAttributes(attr_bundle)
            except Exception as e:  # pragma: no cover
                ctx.log.append("module_warning", "search", {"error": str(e), "component": "attributes", "fallback": "no attribute filters"})
        self.indexed = 0
        self.reid = None
        self.images = ImageSearcher(ctx, lambda: self.reid.embedder if self.reid is not None else None)
        ctx.log.append("module_loaded", "search", {"backend": self.backend,
                                                    "attributes": self.attributes.name if self.attributes is not None else None})

    def bind_appearance(self, reid) -> None:
        """Share Module 2's appearance embedder, so a photo and the stored tracklets use one space."""
        self.reid = reid

    def on_tracklet_closed(self, t: TrackletData) -> None:
        r = t.record
        attrs = describe(t.crops) if t.crops else {"upper": [], "lower": []}
        doc = self.ctx.store.get("tracklet", r.tracklet_id) or r.model_dump(mode="json")
        doc.setdefault("attributes", {})["appearance_terms"] = attrs
        if self.attributes is not None and t.crops:
            doc["attributes"]["pedestrian"] = self.attributes.predict(t.crops[:5])
            doc["attributes"]["pedestrian_model"] = self.attributes.name
        self.ctx.store.put("tracklet", r.tracklet_id, doc, camera_id=r.camera_id, ts=r.start_ts, global_id=doc.get("global_id"), status=doc.get("verdict"))
        if self.text_image is not None and t.crops:
            v = self.text_image.embed_images(t.crops[:3]).mean(0)
            self.ctx.store.add_vector("search_tracklet", r.tracklet_id, v, owner=doc.get("global_id"), camera_id=r.camera_id, ts=r.start_ts)
        self.indexed += 1

    def search(self, query: str, camera_id: Optional[str] = None, ts_from: Optional[float] = None, ts_to: Optional[float] = None, k: int = 20,
               attributes: Optional[list[str]] = None) -> dict[str, Any]:
        """Find tracklets matching a description. ``attributes`` names PA-100K attributes to require
        (for example ``["Hat"]``); attributes named in the query's own words are added to them.

        A query that names a teacher from the timetable, such as "Dr. Moazam", finds the people that
        name is linked to (DEC-13, ``parallax.analytics.teachers``) instead of matching clothing."""
        by_name = self._by_name(query, camera_id, ts_from, ts_to, k)
        if by_name is not None:
            return by_name
        parsed = parse_query(query)
        terms = self.attributes.search_terms if self.attributes is not None else {}
        wanted = list(dict.fromkeys([a for a in (attributes or []) if a in terms or self.attributes is None] + parse_attributes(query, terms)))
        reading, reading_info = self._read(query)
        things: list[list[str]] = []
        if reading is not None:
            # The model decides the sex the query asks for, so "person" or "students" asks for
            # both and "lady" or "guy" asks for one, without a word list. The attribute names
            # for sex that the word rules found are replaced by the model's answer.
            wanted = [a for a in wanted if a not in SEX_ATTRIBUTES]
            if reading["sex"] == "female" and "Female" in terms:
                wanted.append("Female")
            elif reading["sex"] == "male" and "Male" in terms:
                wanted.append("Male")
            things = clean_things(reading["things"])
        parsed["attributes"] = wanted
        # Colours and garments the query names are matched against the descriptions too: a colour
        # read from pixels counts a white desk or white paper behind a person, while the vision
        # model's description says what the person is wearing.
        described = [list(g) for g in things]
        if reading is not None:
            described += [[c] for c in dict.fromkeys(parsed["upper"] + parsed["lower"] + parsed["any"])]
            described += [[g] for g in reading["garments"] if g not in NOT_THINGS and not any(g in d for d in described)]
        parsed["things"] = things
        camera_id = camera_id or parsed["camera_id"]
        docs = self.ctx.store.query("tracklet", camera_id=camera_id, ts_from=ts_from, ts_to=ts_to, limit=5000)
        if parsed["day"] is not None and docs:
            days = sorted({local(d["start_ts"]).date() for d in self.ctx.store.query("tracklet", limit=5000)})
            if 1 <= parsed["day"] <= len(days):
                want = days[parsed["day"] - 1]
                docs = [d for d in docs if local(d["start_ts"]).date() == want]
        if parsed["after_hour"] is not None:
            docs = [d for d in docs if local(d["start_ts"]).hour >= parsed["after_hour"]]
        if parsed["before_hour"] is not None:
            docs = [d for d in docs if local(d["start_ts"]).hour < parsed["before_hour"]]
        gate_attrs = [a for a in wanted if a not in SEX_ATTRIBUTES]
        sex_attrs = [a for a in wanted if a in SEX_ATTRIBUTES]
        attr_match: dict[str, tuple[float, list[str]]] = {}
        if gate_attrs:
            kept = []
            for d in docs:
                ok, p, words = attribute_filter(d, gate_attrs, self.attributes)
                if ok:
                    kept.append(d)
                    attr_match[d["tracklet_id"]] = (p, words)
            docs = kept
        sex_match: dict[str, tuple[float, list[str]]] = {}
        if sex_attrs and self.attributes is not None:
            for d in docs:
                probs = (d.get("attributes") or {}).get("pedestrian") or {}
                vals = [float(probs[n]) for n in sex_attrs if n in probs]
                if vals:
                    sex_match[d["tracklet_id"]] = (float(np.mean(vals)), [self.attributes.search_terms.get(n, n) for n in sex_attrs])
        # Colour and garment words named in the query (upper, lower, any slot), independent of the
        # text-image backend: a trained embedding space can still miss an explicit colour word on
        # footage far from what it was tuned on, so a named colour is always checked against the
        # tracklet's own stored colours and never only left to the embedding's judgement.
        want_colours = [("upper", c) for c in parsed["upper"]] + [("lower", c) for c in parsed["lower"]] + [("any", c) for c in parsed["any"]]
        colour_match: dict[str, tuple[float, list[str]]] = {}
        if want_colours:
            kept = []
            for d in docs:
                p, words = colour_score(d, want_colours)
                if p > 0:
                    kept.append(d)
                    colour_match[d["tracklet_id"]] = (p, words)
            docs = kept
        results = []
        caption_of = self._captions(docs) if described and self.ctx.settings.search.captions else {}
        if self.text_image is not None:
            q = self.text_image.embed_text(query)
            by_id = {d["tracklet_id"]: d for d in docs}
            scored: dict[str, float] = {}
            # Every tracklet left after the filters is scored, not only the 200 nearest of the whole
            # site: taking the nearest 200 first and filtering them by colour and sex afterwards left
            # a handful of candidates, or none, for a query such as "woman in white".
            if len(by_id) <= SCORE_ALL_LIMIT:
                vecs = self.ctx.store.vectors("search_tracklet")
                qn = q / (np.linalg.norm(q) + 1e-9)
                for tid in by_id:
                    v = vecs.get(tid)
                    if v is not None:
                        scored[tid] = float(np.dot(v, qn) / (np.linalg.norm(v) + 1e-9))
            else:
                for hit in self.ctx.store.search("search_tracklet", q, k=max(200, 20 * k)):
                    if hit["key"] in by_id:
                        scored[hit["key"]] = float(hit["score"])
            # A tracklet whose description names what the query asks for is a candidate even when
            # the text-image matcher, which knows clothing but not cats or umbrellas, ranked it low.
            for tid, cap in caption_of.items():
                if tid in by_id and tid not in scored and things and caption_match(cap, things)[0]:
                    v = self.ctx.store.get_vector("search_tracklet", tid)
                    scored[tid] = float(np.dot(v, q) / (np.linalg.norm(v) * np.linalg.norm(q) + 1e-9)) if v is not None else 0.0
            for tid, score in scored.items():
                d = by_id[tid]
                if want_colours:
                    score = (score + colour_match[tid][0]) / 2
                results.append(self._row(d, score, ["text-image similarity"]))
        else:
            for d in docs:
                if not want_colours:
                    p, words = attr_match.get(d["tracklet_id"], (0.5, []))
                    results.append(self._row(d, p, list(words)))
                    continue
                results.append(self._row(d, *colour_match[d["tracklet_id"]]))
        for r in results:
            if r["tracklet_id"] in attr_match:
                r["matched"] = list(dict.fromkeys(r["matched"] + attr_match[r["tracklet_id"]][1]))
            if r["tracklet_id"] in colour_match:
                r["matched"] = list(dict.fromkeys(r["matched"] + colour_match[r["tracklet_id"]][1]))
            if r["tracklet_id"] in sex_match:
                p, words = sex_match[r["tracklet_id"]]
                r["score"] = (r["score"] + p) / 2
                r["matched"] = list(dict.fromkeys(r["matched"] + words))
        if described and caption_of:
            w = float(self.ctx.settings.search.caption_weight)
            for r in results:
                share, found = caption_match(caption_of.get(r["tracklet_id"]), described)
                cap = caption_of.get(r["tracklet_id"])
                # Not yet described counts as half a match, so a tracklet the captioner has not
                # reached is neither favoured nor buried.
                r["score"] = (1 - w) * r["score"] + w * (0.5 if share is None else share)
                if found:
                    r["matched"] = list(dict.fromkeys(r["matched"] + [f"described: {', '.join(found)}"]))
                if cap is not None:
                    r["caption"] = cap["caption"]
        results.sort(key=lambda r: -r["score"])
        # One row per person: tracklets with the same person id, and unidentified tracklets that
        # look the same on the same camera close in time, become one row with the others under it.
        sc = self.ctx.settings.search
        sim = sc.group_min_similarity
        if sim is None:
            sim = float(self.reid.gallery.tau_accept) if self.reid is not None and getattr(self.reid, "gallery", None) is not None else 0.85
        rows = group_results(results[: max(200, 10 * k)], self._appearance_vector, sc.group_window_s, sim)
        if reading is not None:
            want_sex = reading["sex"]
        else:
            want_sex = query_sex(query) or ("female" if "Female" in sex_attrs else "male" if "Male" in sex_attrs else None)
        sex_info = self._sex_filter(rows, want_sex, {d["tracklet_id"]: d for d in docs})
        if want_sex and sex_info.get("vlm") == "pending":
            rows = self._sex_vlm(rows, want_sex, sex_info, k)
        rows = rows[:k]
        out = {"parsed": parsed, "backend": self.backend, "results": rows, "sex_filter": sex_info, "understanding": reading_info,
               "captions": {"used": bool(described and caption_of), "described": len(caption_of), "of": len(docs)} if described else {"used": False},
               "attribute_filters": {"applied": wanted, "model": self.attributes.name if self.attributes is not None else None,
                                     "thresholds": {n: self.attributes.threshold(n) for n in wanted} if self.attributes is not None else {},
                                     "note": None if self.attributes is not None or not wanted else
                                     "no search/attributes bundle is promoted, so no tracklet can pass an attribute filter"}}
        out["rerank"] = self._rerank(query, rows, out)
        return out

    def _read(self, query: str) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """The local reasoning model's reading of the query, or None with the reason the word
        rules were used instead."""
        cfg = self.ctx.settings
        if not cfg.search.understand_query:
            return None, {"by": "word rules", "reason": "search.understand_query is off"}
        from parallax.modules.search.understand import UnderstandError, read_query

        try:
            reading = read_query(query, cfg.agent.base_url, cfg.agent.model, cfg.data_class, tuple(cfg.agent.lab_hosts),
                                 timeout=cfg.search.understand_timeout_s)
        except (UnderstandError, PermissionError, ValueError) as e:
            self.ctx.log.append("search_understand_failed", "search", {"error": str(e)})
            return None, {"by": "word rules", "reason": f"the reasoning model gave no reading ({e})"}
        return reading, {"by": cfg.agent.model, "sex": reading["sex"] or "any", "things": clean_things(reading["things"])}

    def _captions(self, docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The stored descriptions of these tracklets, by tracklet id."""
        if not docs:
            return {}
        lo = min(d["start_ts"] for d in docs) - 1
        hi = max(d["start_ts"] for d in docs) + 1
        wanted = {d["tracklet_id"] for d in docs}
        return {c["tracklet_id"]: c for c in self.ctx.store.query(CAPTION_KIND, ts_from=lo, ts_to=hi, limit=100_000) if c["tracklet_id"] in wanted}

    def _appearance_vector(self, tracklet_id: str) -> Optional[np.ndarray]:
        """The tracklet's Module 2 appearance vector, or its search vector when Module 2 stored none."""
        v = self.ctx.store.get_vector("reid_tracklet", tracklet_id)
        return v if v is not None else self.ctx.store.get_vector("search_tracklet", tracklet_id)

    def _sex_filter(self, rows: list[dict[str, Any]], want: Optional[str], doc_of: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Drop, in place, the rows whose person is clearly the other sex by the attributes bundle.

        The person's probability is the mean "Female" output over every tracklet of the row. The
        threshold is the untuned PA-100K default (DEC-11), so a row is dropped only beyond
        ``search.sex_margin`` on the wrong side; rows near the threshold, or never scored, stay."""
        if not want:
            return {"wanted": None}
        sc = self.ctx.settings.search
        info: dict[str, Any] = {"wanted": want, "note": "The sex attribute's threshold is the untuned PA-100K default, not checked on a "
                                "labelled campus split like the attire thresholds, so it is less reliable than the other attributes."}
        if self.attributes is None:
            info["attribute"] = "no search/attributes bundle, nothing filtered"
        else:
            thr = self.attributes.threshold("Female")
            kept, dropped, unknown = [], 0, 0
            for r in rows:
                p = person_female([doc_of[t] for t in r.get("members", [r["tracklet_id"]]) if t in doc_of])
                verdict = sex_gate(p, want, thr, sc.sex_margin)
                r["sex"] = {"p_female": None if p is None else round(p, 3), "attribute": verdict}
                if verdict == "drop":
                    dropped += 1
                    continue
                unknown += verdict == "unknown"
                kept.append(r)
            rows[:] = kept
            info.update({"attribute": self.attributes.name, "threshold": thr, "margin": sc.sex_margin, "dropped": dropped, "not_scored": unknown})
        info["vlm"] = "pending" if sc.sex_vlm_check and self.ctx.settings.agent.vlm_base_url else "off"
        self.ctx.log.append("search_sex_filter", "search", {k: v for k, v in info.items() if k != "note"})
        return info

    def _sex_vlm(self, rows: list[dict[str, Any]], want: str, info: dict[str, Any], k: Optional[int] = None) -> list[dict[str, Any]]:
        """Ask the local vision model about the best rows until ``k`` of them survive; a row it
        calls the other sex is dropped, and at most ``search.sex_vlm_top`` rows are asked."""
        cfg = self.ctx.settings
        try:
            check = SexCheck(cfg.agent.vlm_base_url, cfg.agent.vlm_model, cfg.data_class, tuple(cfg.agent.lab_hosts))
        except Exception as e:  # refused by the egress check: reported, never hidden
            info["vlm"] = f"refused: {e}"
            return rows
        k = len(rows) if k is None else k
        order = [i for i, r in enumerate(rows[: cfg.search.sex_vlm_top]) if r.get("thumb_ref")]
        answers: dict[int, Optional[str]] = {}
        status = "done"

        def ask(i: int) -> Optional[str]:
            img = cv2.imread(str(self.ctx.store.evidence_path(rows[i]["thumb_ref"])))
            return None if img is None else check.ask(img)

        # Rows are asked a few at a time, best first, until a full page of rows survives or the
        # cap is reached, so the page shown is checked rather than only its first few rows.
        with ThreadPoolExecutor(max_workers=SEX_VLM_WORKERS) as pool:
            pos = 0
            while pos < len(order) and status == "done":
                if sum(1 for a in answers.values() if not (a in ("female", "male") and a != want)) >= k:
                    break
                batch = order[pos: pos + SEX_VLM_WORKERS]
                pos += len(batch)
                for i, fut in [(i, pool.submit(ask, i)) for i in batch]:
                    try:
                        answers[i] = fut.result()
                    except Exception as e:
                        status = f"failed: {type(e).__name__}"
                        self.ctx.log.append("search_sex_vlm_failed", "search", {"error": str(e)})
                        break
        kept, dropped = [], 0
        for i, r in enumerate(rows):
            answer = answers.get(i)
            if i in answers and answer is not None:
                r.setdefault("sex", {})["vlm"] = answer
                if answer in ("female", "male") and answer != want:
                    dropped += 1
                    continue
            kept.append(r)
        asked = sum(1 for a in answers.values() if a is not None)
        info.update({"vlm": status, "vlm_model": cfg.agent.vlm_model, "vlm_checked": asked, "vlm_dropped": dropped})
        self.ctx.log.append("search_sex_vlm", "search", {"model": cfg.agent.vlm_model, "checked": asked, "dropped": dropped})
        return kept[:k]

    def _by_name(self, query: str, camera_id: Optional[str], ts_from: Optional[float], ts_to: Optional[float], k: int) -> Optional[dict[str, Any]]:
        from parallax.analytics import teachers

        found = teachers.find_by_name(self.ctx, query)
        if found is None:
            return None
        rows = []
        for link in sorted(found["people"], key=lambda d: (d["status"] != "confirmed", -d.get("teacher_labels", 0))):
            docs = self.ctx.store.query("tracklet", global_id=link["global_id"], camera_id=camera_id, ts_from=ts_from, ts_to=ts_to, limit=5000)
            if not docs:
                continue
            docs.sort(key=lambda d: -float(d["start_ts"]))
            row = self._row(docs[0], 1.0, [f"name: {link['name']} ({link['status']})"])
            row["name"] = link["name"]
            row["name_status"] = link["status"]
            row["other_sightings"] = [{"tracklet_id": d["tracklet_id"], "camera_id": d["camera_id"], "ts": d["start_ts"]} for d in docs[1:]]
            rows.append(row)
        note = None if rows else (
            f"{', '.join(found['teachers'])} is on the timetable but is not linked to any person yet: the link needs the person to be "
            "labelled teacher several times in that teacher's own classes.")
        return {"parsed": {"name": found["teachers"]}, "backend": "teacher name link", "results": rows[:k], "name_match": {
                    "teachers": found["teachers"], "note": note},
                "attribute_filters": {"applied": [], "model": None, "thresholds": {}, "note": None}, "rerank": {"status": "off"}}

    def _rerank(self, query: str, rows: list[dict[str, Any]], out: dict[str, Any]) -> dict[str, Any]:
        """Optional second look by the local vision model. A failure is reported, never hidden."""
        cfg = self.ctx.settings
        if not cfg.search.vlm_rerank or not rows:
            return {"status": "off"}
        if not cfg.agent.vlm_base_url:
            return {"status": "failed", "reason": "search.vlm_rerank is on but agent.vlm_base_url is not set"}
        import cv2

        from parallax.modules.search.rerank import VlmReranker

        def load_crop(row: dict[str, Any]):
            ref = row.get("thumb_ref")
            return cv2.imread(str(self.ctx.store.evidence_path(ref))) if ref else None

        try:
            rr = VlmReranker(cfg.agent.vlm_base_url, cfg.agent.vlm_model, cfg.data_class, tuple(cfg.agent.lab_hosts), blend=cfg.search.vlm_rerank_weight)
            out["results"] = rr.rerank(query, rows, load_crop, cfg.search.vlm_rerank_top)
        except Exception as e:  # the model host being down or refused must show in the answer
            self.ctx.log.append("search_rerank_failed", "search", {"error": str(e)})
            return {"status": "failed", "reason": str(e)}
        self.ctx.log.append("search_reranked", "search", {"model": cfg.agent.vlm_model, "checked": min(len(rows), cfg.search.vlm_rerank_top)})
        return {"status": "done", "model": cfg.agent.vlm_model, "checked": min(len(rows), cfg.search.vlm_rerank_top)}

    @staticmethod
    def _row(d: dict[str, Any], score: float, matched: list[str]) -> dict[str, Any]:
        return {
            "tracklet_id": d["tracklet_id"],
            "global_id": d.get("global_id"),
            "camera_id": d["camera_id"],
            "ts": d["start_ts"],
            "end_ts": d.get("end_ts"),
            "score": round(float(score), 4),
            "thumb_ref": d.get("thumb_ref"),
            "matched": matched,
            "terms": d.get("attributes", {}).get("appearance_terms"),
        }

    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "m3_find_person",
                "Module 3. Find people matching a natural-language description of their clothing, optionally limited to a camera and a time range. Returns people (Module 2 ids) ranked by match, with their best sighting.",
                {"type": "object", "properties": {"description": {"type": "string"}, "camera_id": {"type": "string"}, "ts_from": {"type": "number"}, "ts_to": {"type": "number"}}, "required": ["description"]},
                self.tool_find,
                "search",
            ),
            ToolSpec(
                "search_by_image",
                "Module 3. Find tracklets that look like a stored tracklet (its crops, with faces hidden), over a required time window and optional cameras. "
                "A reason is required and the call is logged and rate limited. Results are visual similarity only: they never name anyone and never prove two tracklets are the same person.",
                {
                    "type": "object",
                    "properties": {
                        "tracklet_id": {"type": "string"},
                        "reason": {"type": "string"},
                        "ts_from": {"type": "number"},
                        "ts_to": {"type": "number"},
                        "camera_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["tracklet_id", "reason", "ts_from", "ts_to"],
                },
                self.tool_image_search,
                "search",
            ),
        ]

    def tool_image_search(self, tracklet_id: str, reason: str = "", ts_from: Optional[float] = None, ts_to: Optional[float] = None, camera_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """The agent's search by example. It queries with a stored tracklet, since the agent never receives a photo."""
        try:
            res = self.images.search("agent", self.images.tracklet_crops(tracklet_id), reason, ts_from, ts_to, camera_ids, k=5, source="tracklet", source_tracklet=tracklet_id)
        except ImageSearchError as e:
            return {"result": {"status": "refused", "reason": e.message}, "claims": []}
        rows = res["results"]
        claims = []
        if rows:
            top = rows[0]
            # What Module 3 returned is a fact about the system and may be cited. That the person
            # in a result is the person in the query is model inference, so it stays a candidate.
            claims.append({
                "text": f"Module 3 image search from tracklet {tracklet_id} ranked tracklet {top['tracklet_id']} on {top['camera_id']} most visually similar (similarity {top['score']:.2f}) out of {res['searched_tracklets']} tracklets in the window.",
                "topic": f"image_search_rank:{tracklet_id}={top['tracklet_id']}",
                "confidence": 1.0,
                "direct_data": True,
                "evidence_refs": [top["thumb_ref"]] if top.get("thumb_ref") else [],
            })
        for r in rows[:3]:
            claims.append({
                "text": f"Tracklet {r['tracklet_id']} on {r['camera_id']} at {local(r['ts']).strftime('%d %b %H:%M:%S')} looks similar to tracklet {tracklet_id} in clothing and build (similarity {r['score']:.2f}); this is not a confirmed match.",
                "topic": f"image_search:{tracklet_id}={r['tracklet_id']}",
                "confidence": max(0.0, min(1.0, float(r["score"]))),
                "direct_data": False,
                "evidence_refs": [r["thumb_ref"]] if r.get("thumb_ref") else [],
            })
        return {"result": res, "claims": claims}

    def tool_find(self, description: str, camera_id: Optional[str] = None, ts_from: Optional[float] = None, ts_to: Optional[float] = None) -> dict[str, Any]:
        res = self.search(description, camera_id, ts_from, ts_to, k=5)
        claims = []
        ranked = [r for r in res["results"] if r["score"] > 0]
        if ranked:
            top = ranked[0]
            # A statement about what Module 3 returned is a fact about the system and can be cited.
            # Whether the person really wears those clothes is model inference and stays a candidate.
            claims.append({
                "text": f"Module 3 ({res['backend']}) ranked {top['global_id'] or 'an unidentified person'} first for \"{description}\", out of {len(ranked)} matching people.",
                "topic": f"search_rank:{description}={top['global_id']}",
                "confidence": 1.0,
                "direct_data": True,
                "evidence_refs": [top["thumb_ref"]] if top.get("thumb_ref") else [],
            })
        for r in res["results"][:3]:
            if r["score"] <= 0:
                continue
            who = r["global_id"] or "an unidentified person"
            claims.append({
                "text": f"{who} on {r['camera_id']} at {local(r['ts']).strftime('%d %b %H:%M:%S')} matches the description (score {r['score']:.2f}; {', '.join(r['matched']) or 'no attribute matched'}).",
                "topic": f"search:{description}={who}",
                "confidence": float(r["score"]),
                "direct_data": False,
                "evidence_refs": [r["thumb_ref"]] if r.get("thumb_ref") else [],
            })
        return {"result": res, "claims": claims}

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "backend": self.backend, "indexed": self.indexed}


RESIZE_MODES = ("stretch", "center_crop")


def preprocess_crops(crops: list[np.ndarray], input_size, mean, std, resize_mode: str = "stretch") -> np.ndarray:
    """Turn BGR person crops into the normalised ``float32[N, 3, H, W]`` batch an image tower expects.

    ``resize_mode`` says how a crop reaches the tower's input size ``[H, W]``:

    * ``stretch`` resizes the whole crop to ``[H, W]`` and ignores its aspect ratio. A standing
      person keeps the head and the feet, which descriptions often mention ("white shoes",
      "a cap"), at the cost of looking wider than in reality. A model trained on stretched crops
      learns that distortion, so training and search must both use this mode.
    * ``center_crop`` scales the crop until it covers ``[H, W]`` and cuts the overflow evenly from
      both sides. This is what ``CLIPProcessor`` does by default (shorter side to 224, then a
      224 by 224 centre crop); on a tall person crop it removes the head and the feet.

    The Module 3 training notebook copies this function, and a test checks that both copies
    produce identical pixels, so a bundle sees at search time exactly what it saw in training.
    """
    if resize_mode not in RESIZE_MODES:
        raise ValueError(f"unknown resize_mode {resize_mode!r}; expected one of {RESIZE_MODES}")
    h, w = int(input_size[0]), int(input_size[1])
    mean = np.asarray(mean, np.float32)
    std = np.asarray(std, np.float32)
    batch = []
    for c in crops:
        if resize_mode == "center_crop":
            scale = max(h / c.shape[0], w / c.shape[1])
            rh, rw = max(h, round(c.shape[0] * scale)), max(w, round(c.shape[1] * scale))
            big = cv2.resize(c, (rw, rh))
            top, left = (rh - h) // 2, (rw - w) // 2
            img = big[top: top + h, left: left + w]
        else:
            img = cv2.resize(c, (w, h))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        batch.append(((rgb - mean) / std).transpose(2, 0, 1))
    return np.stack(batch).astype(np.float32)


class OnnxTextImage:
    """A ``search/text_image`` bundle: ONNX image and text towers plus a ``tokenizer.json``.

    The manifest's ``preprocess`` section gives ``input_size``, ``mean``, ``std`` and optionally
    ``resize_mode`` (``stretch`` when absent; see ``preprocess_crops``). Token ids are padded with 0
    to ``context_length``. For CLIP text towers this padding never changes the embedding, because
    the causal attention mask stops a token from seeing anything after it and the embedding is read
    at the end-of-text token, which comes before the padding.
    """

    def __init__(self, bundle_dir: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        m = json.loads((bundle_dir / "manifest.json").read_text())
        io = m.get("io", {})
        prov = onnx_providers()
        self.img = ort.InferenceSession(str(bundle_dir / io.get("image_model", "image.onnx")), providers=prov)
        self.txt = ort.InferenceSession(str(bundle_dir / io.get("text_model", "text.onnx")), providers=prov)
        if io.get("tokenizer_type", "hf_tokenizers") != "hf_tokenizers":
            raise ValueError(
                f"search bundle {m.get('name')} ships a {io.get('tokenizer_type')!r} tokenizer, but the runtime reads only a "
                "Hugging Face tokenizer.json; re-export it with the current export_cell_module3.py"
            )
        self.tok = Tokenizer.from_file(str(bundle_dir / io.get("tokenizer", "tokenizer.json")))
        self.ctx_len = int(io.get("context_length", 77))
        # Truncating inside the tokenizer keeps the special tokens its post-processor adds, so a long
        # query still ends with the end-of-text token that a CLIP text tower reads its embedding from.
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=self.ctx_len)
        pre = m.get("preprocess", {})
        self.h, self.w = pre.get("input_size", [384, 128])
        self.mean = np.array(pre.get("mean", [0.481, 0.458, 0.408]), np.float32)
        self.std = np.array(pre.get("std", [0.269, 0.261, 0.276]), np.float32)
        self.resize_mode = pre.get("resize_mode", "stretch")
        if self.resize_mode not in RESIZE_MODES:
            raise ValueError(f"search bundle {m.get('name')} asks for resize_mode {self.resize_mode!r}, which the runtime does not support; expected one of {RESIZE_MODES}")
        self.name = f"bundle:{m['name']}@{m['version']}"

    def embed_images(self, crops: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        outs = []
        for i in range(0, len(crops), batch_size):
            x = preprocess_crops(crops[i: i + batch_size], (self.h, self.w), self.mean, self.std, self.resize_mode)
            outs.append(self.img.run(None, {self.img.get_inputs()[0].name: x})[0])
        out = np.concatenate(outs)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)

    def embed_text(self, text: str) -> np.ndarray:
        ids = self.tok.encode(text).ids[: self.ctx_len]
        arr = np.zeros((1, self.ctx_len), np.int64)
        arr[0, : len(ids)] = ids
        out = self.txt.run(None, {self.txt.get_inputs()[0].name: arr})[0][0]
        return out / (np.linalg.norm(out) + 1e-8)
