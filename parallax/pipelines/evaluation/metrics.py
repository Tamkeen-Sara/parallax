"""Evaluation metrics in pure NumPy.

Every function here is deterministic, has no dependency beyond NumPy, and is unit tested
against hand-computed values. Conventions:

* Similarity scores are "higher means more alike". Pass ``-distance`` if you hold distances.
* Identifiers can be any hashable value. ``None`` means "no identity" (a missed detection on
  the prediction side, or a false positive on the ground-truth side).
* Functions return plain Python floats and ints so results serialise to JSON directly.
"""

from __future__ import annotations

import math
from typing import Any, Hashable, Iterable, Optional, Sequence

import numpy as np

# Metrics where a smaller value is better. The runner uses this to decide the direction of a
# regression when a suite gives no pass mark for a metric.
LOWER_IS_BETTER = {
    "far", "frr", "fnir", "fpir", "false_alarms_per_hour", "id_switches", "splits", "merges",
    "wrong_id_rate", "merged_share", "split_share", "insufficient_rate", "escalation_rate", "corrections_per_case", "dropped_feeds",
    "wrong_rate_with", "wrong_rate_without", "selective_error", "score_drift_abs",
}


# Re-identification retrieval


def _valid_gallery_mask(q_pid: Any, q_cam: Any, g_pids: np.ndarray, g_cams: np.ndarray) -> np.ndarray:
    """Standard Market-1501 protocol: drop gallery entries with the same id from the same camera."""
    return ~((g_pids == q_pid) & (g_cams == q_cam))


def _reid_ranked(sim: np.ndarray, q_pids, g_pids, q_cams, g_cams):
    sim = np.asarray(sim)
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_cams, g_cams = np.asarray(q_cams), np.asarray(g_cams)
    if sim.shape != (len(q_pids), len(g_pids)):
        raise ValueError(f"similarity matrix shape {sim.shape} does not match {len(q_pids)} queries and {len(g_pids)} gallery items")
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i], kind="stable")  # one row at a time keeps memory flat on large galleries
        keep = _valid_gallery_mask(q_pids[i], q_cams[i], g_pids[order], g_cams[order])
        matches = (g_pids[order] == q_pids[i])[keep]
        yield matches


def cmc_curve(sim, q_pids, g_pids, q_cams, g_cams, max_rank: int = 50) -> tuple[np.ndarray, int]:
    """Cumulative matching characteristic. Queries with no valid true match are skipped."""
    hits = np.zeros(max_rank, dtype=np.float64)
    n = 0
    for matches in _reid_ranked(sim, q_pids, g_pids, q_cams, g_cams):
        if not matches.any():
            continue
        first = int(np.argmax(matches))
        if first < max_rank:
            hits[first:] += 1
        n += 1
    return (hits / n if n else hits), n


def rank_k(sim, q_pids, g_pids, q_cams, g_cams, k: int = 1) -> float:
    """Fraction of queries whose first correct match is within the top ``k`` valid gallery items."""
    cmc, n = cmc_curve(sim, q_pids, g_pids, q_cams, g_cams, max_rank=max(k, 1))
    return float(cmc[k - 1]) if n else float("nan")


def average_precision(matches: np.ndarray) -> float:
    """AP of one ranked boolean relevance list: mean of precision at each relevant position."""
    matches = np.asarray(matches, dtype=bool)
    n_rel = int(matches.sum())
    if n_rel == 0:
        return float("nan")
    hits = np.cumsum(matches)
    precision_at = hits / np.arange(1, len(matches) + 1)
    return float((precision_at * matches).sum() / n_rel)


def mAP(sim, q_pids, g_pids, q_cams, g_cams) -> float:
    """Mean average precision over queries that have at least one valid true match."""
    aps = [average_precision(m) for m in _reid_ranked(sim, q_pids, g_pids, q_cams, g_cams) if m.any()]
    return float(np.mean(aps)) if aps else float("nan")


mean_average_precision = mAP


def far_frr_at(genuine: Sequence[float], impostor: Sequence[float], threshold: float) -> dict[str, float]:
    """Verification error rates at an acceptance threshold (accept when score >= threshold).

    FAR (false accept rate) is the fraction of impostor pairs accepted. FRR (false reject rate)
    is the fraction of genuine pairs rejected.
    """
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    return {
        "far": float((i >= threshold).mean()) if i.size else float("nan"),
        "frr": float((g < threshold).mean()) if g.size else float("nan"),
        "threshold": float(threshold),
    }


def fnir_at_fpir(mate_scores: Sequence[float], mate_ranks: Sequence[float], nonmate_scores: Sequence[float],
                 fpir: float = 0.01, rank: int = 1) -> dict[str, float]:
    """Open-set identification error, in the NIST FRVT style.

    * Mated searches have their subject enrolled. ``mate_scores[j]`` is the score of the true
      mate and ``mate_ranks[j]`` its 1-based rank (use ``inf`` if it was not returned).
    * Non-mated searches have no enrolled mate. ``nonmate_scores[j]`` is the top candidate's score.

    The threshold is the smallest value at which the false positive identification rate (the
    fraction of non-mated searches whose top score reaches the threshold) is at most ``fpir``.
    FNIR is then the fraction of mated searches whose mate is not within ``rank`` or scores
    below the threshold.
    """
    ms = np.asarray(mate_scores, dtype=np.float64)
    mr = np.asarray(mate_ranks, dtype=np.float64)
    nm = np.sort(np.asarray(nonmate_scores, dtype=np.float64))
    if nm.size == 0 or ms.size == 0:
        return {"fnir": float("nan"), "fpir": float("nan"), "threshold": float("nan")}
    uniq = np.unique(nm)
    counts_ge = nm.size - np.searchsorted(nm, uniq, side="left")
    ok = counts_ge / nm.size <= fpir
    t = float(uniq[ok][0]) if ok.any() else float(np.nextafter(nm[-1], np.inf))
    achieved = float((nm >= t).mean())
    miss = (mr > rank) | (ms < t)
    return {"fnir": float(miss.mean()), "fpir": achieved, "threshold": t}


# Multi-camera identity (MTMC)


def linear_sum_assignment_max(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-weight assignment on a rectangular matrix (Hungarian algorithm, O(n^3)).

    Implemented with the shortest augmenting path formulation (Jonker and Volgenant style
    potentials) on the cost matrix ``max(weights) - weights``, padded to a square. Returns row
    and column indices of the matched pairs, like ``scipy.optimize.linear_sum_assignment``.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    n_r, n_c = w.shape
    n = max(n_r, n_c)
    cost = np.zeros((n, n))
    cost[:n_r, :n_c] = w.max() - w
    if n_r != n_c:
        cost[n_r:, :] = w.max()
        cost[:, n_c:] = w.max()
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)  # p[j]: row matched to column j (1-based, 0 = none)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            used_idx = np.where(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, n + 1):
        i = p[j]
        if i and i - 1 < n_r and j - 1 < n_c:
            rows.append(i - 1)
            cols.append(j - 1)
    order = np.argsort(rows)
    return np.asarray(rows, int)[order], np.asarray(cols, int)[order]


def identity_metrics(gt_ids: Sequence[Optional[Hashable]], pred_ids: Sequence[Optional[Hashable]],
                     weights: Optional[Sequence[float]] = None) -> dict[str, Any]:
    """Global identity metrics from aligned per-frame pairs, pooled over all cameras and days.

    Each position is one observation: the ground-truth identity and the predicted global id of
    the same person box (``None`` on either side for a miss or a false positive). ``weights``
    lets one pair stand for many frames, which is how tracklet-level records are expanded.

    IDF1 follows Ristani et al. (2016): ground-truth and predicted identities are matched one to
    one over the whole sequence by maximum overlap, and
    ``IDF1 = 2 IDTP / (number of ground-truth observations + number of predicted observations)``.
    Pooling every camera before matching is what makes it the multi-target multi-camera
    (MTMC) IDF1: a person who keeps one id across cameras scores well, one who is re-labelled
    at every camera does not, even if every single-camera track is perfect.

    Also returned: IDP, IDR, identity ``splits`` (ground-truth ids that received more than one
    predicted id), ``merges`` (predicted ids that covered more than one ground-truth id),
    ``wrong_id_rate`` (fraction of matched observations whose predicted id is not the one
    assigned to that person) and ``majority_accuracy``, the naive per-frame accuracy obtained
    when each predicted id is mapped to its most frequent person. The last one is reported
    because it hides splits, which is exactly why IDF1 is the headline number.

    ``wrong_id_rate`` counts two different errors together, so they are also given apart over the
    matched observations: ``merged_share``, observations that carry an id belonging mostly to
    someone else (two people under one id, the error that shows a stranger as a known person), and
    ``split_share``, observations that carry an id other than the one the person mostly has (one
    person under several ids, which costs continuity but never names the wrong person).
    """
    gt = list(gt_ids)
    pr = list(pred_ids)
    if len(gt) != len(pr):
        raise ValueError("gt_ids and pred_ids must have the same length")
    wt = np.ones(len(gt)) if weights is None else np.asarray(weights, dtype=np.float64)
    g_keys = sorted({g for g in gt if g is not None}, key=str)
    p_keys = sorted({p for p in pr if p is not None}, key=str)
    gi = {g: i for i, g in enumerate(g_keys)}
    pi = {p: i for i, p in enumerate(p_keys)}
    C = np.zeros((len(g_keys), len(p_keys)))
    n_gt = n_pr = 0.0
    for g, p, w in zip(gt, pr, wt):
        if g is not None:
            n_gt += w
        if p is not None:
            n_pr += w
        if g is not None and p is not None:
            C[gi[g], pi[p]] += w
    if C.size:
        r, c = linear_sum_assignment_max(C)
        idtp = float(C[r, c].sum())
        match = {g_keys[a]: p_keys[b] for a, b in zip(r, c) if C[a, b] > 0}
    else:
        idtp, match = 0.0, {}
    both = float(C.sum())
    wrong = both - idtp
    splits = int(((C > 0).sum(axis=1) > 1).sum()) if C.size else 0
    merges = int(((C > 0).sum(axis=0) > 1).sum()) if C.size else 0
    majority = float(C.max(axis=0).sum() / n_gt) if (C.size and n_gt) else float("nan")
    return {
        "idf1": float(2 * idtp / (n_gt + n_pr)) if (n_gt + n_pr) else float("nan"),
        "idp": float(idtp / n_pr) if n_pr else float("nan"),
        "idr": float(idtp / n_gt) if n_gt else float("nan"),
        "idtp": idtp,
        "splits": splits,
        "merges": merges,
        "wrong_id_rate": float(wrong / both) if both else float("nan"),
        "merged_share": float(1.0 - C.max(axis=0).sum() / both) if both else float("nan"),
        "split_share": float(1.0 - C.max(axis=1).sum() / both) if both else float("nan"),
        "majority_accuracy": majority,
        "n_gt": n_gt,
        "n_pred": n_pr,
        "matching": {str(k): str(v) for k, v in match.items()},
    }


def idf1(gt_ids, pred_ids, weights=None) -> float:
    return identity_metrics(gt_ids, pred_ids, weights)["idf1"]


def id_switches(gt_ids: Sequence[Optional[Hashable]], pred_ids: Sequence[Optional[Hashable]]) -> int:
    """Number of times a person's predicted id changes, in the given temporal order.

    Pairs must be ordered in time. For each ground-truth identity, the last predicted id it
    had is remembered; a later observation with a different (non-missing) predicted id counts
    as one switch. Misses neither count nor reset the memory, following CLEAR MOT.
    """
    last: dict[Hashable, Hashable] = {}
    n = 0
    for g, p in zip(gt_ids, pred_ids):
        if g is None or p is None:
            continue
        if g in last and last[g] != p:
            n += 1
        last[g] = p
    return n


def splits(gt_ids, pred_ids) -> int:
    return identity_metrics(gt_ids, pred_ids)["splits"]


def merges(gt_ids, pred_ids) -> int:
    return identity_metrics(gt_ids, pred_ids)["merges"]


# Anomaly detection


def frame_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve, computed as the Mann-Whitney U statistic with average ranks for ties.

    Equals the probability that a random anomalous frame scores higher than a random normal
    frame, counting ties as one half. Returns NaN if either class is absent.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def precision_recall_at(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, float]:
    """Frame-level precision, recall and F1 when frames with score >= threshold are flagged."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    pred = s >= threshold
    tp = float((pred & y).sum())
    fp = float((pred & ~y).sum())
    fn = float((~pred & y).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (tp and p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "threshold": float(threshold)}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def false_alarms_per_hour(scores: Sequence[float], labels: Sequence[int], threshold: float, fps: float,
                          segments: Optional[Sequence[Hashable]] = None) -> float:
    """False alarms per hour of footage.

    An alarm is a maximal run of consecutive frames with score >= threshold, which is how an
    operator experiences it (one notification, not one per frame). It is false when none of
    its frames is labelled anomalous. ``segments`` (for example a video id per frame) stops a
    run from continuing across a video boundary. The rate divides by the total duration.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    if s.size == 0 or fps <= 0:
        return float("nan")
    seg = np.asarray(segments) if segments is not None else np.zeros(len(s))
    false = 0
    boundaries = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    for lo, hi in zip(np.r_[0, boundaries], np.r_[boundaries, len(s)]):
        for a, b in _runs(s[lo:hi] >= threshold):
            if not y[lo + a:lo + b].any():
                false += 1
    hours = len(s) / fps / 3600.0
    return float(false / hours)


# Natural-language search


def recall_at_k(ranked: Sequence[Sequence[Hashable]], positives: Sequence[Iterable[Hashable]], k: int) -> float:
    """Fraction of queries with at least one relevant item in their top ``k`` results."""
    hits = []
    for r, pos in zip(ranked, positives):
        pos = set(pos)
        if not pos:
            continue
        hits.append(bool(set(list(r)[:k]) & pos))
    return float(np.mean(hits)) if hits else float("nan")


def mean_reciprocal_rank(ranked: Sequence[Sequence[Hashable]], positives: Sequence[Iterable[Hashable]]) -> float:
    """Mean over queries of 1 / rank of the first relevant result (0 if none is returned)."""
    rr = []
    for r, pos in zip(ranked, positives):
        pos = set(pos)
        if not pos:
            continue
        val = 0.0
        for i, item in enumerate(r):
            if item in pos:
                val = 1.0 / (i + 1)
                break
        rr.append(val)
    return float(np.mean(rr)) if rr else float("nan")


# Orchestrator


def _sentence_claims(sentence: dict[str, Any]) -> list[str]:
    for key in ("claim_ids", "claims", "cites", "citations"):
        if key in sentence and sentence[key] is not None:
            v = sentence[key]
            return [x if isinstance(x, str) else str(x.get("claim_id")) for x in v]
    return []


def evidential_soundness(cases: Sequence[Any]) -> dict[str, Any]:
    """Fraction of explanation sentences whose cited claims are all verified.

    A sentence is sound only if it cites at least one claim and every cited claim exists in the
    same case with status ``verified``. A sentence with no citation is unsupported and counts
    as unsound. Accepts ``Case`` models or their dict form.
    """
    total = sound = uncited = 0
    for case in cases:
        c = case.model_dump(mode="json") if hasattr(case, "model_dump") else case
        status = {cl["claim_id"]: cl.get("status") for cl in c.get("claims", [])}
        for sent in c.get("explanation", []):
            total += 1
            ids = _sentence_claims(sent)
            if not ids:
                uncited += 1
                continue
            if all(status.get(i) == "verified" for i in ids):
                sound += 1
    return {
        "evidential_soundness": float(sound / total) if total else float("nan"),
        "sentences": total,
        "sound_sentences": sound,
        "uncited_sentences": uncited,
    }


ABSTAIN = {"insufficient", "abstain", "unknown"}


def abstention_effect(with_abstention: Sequence[tuple[Any, Any]],
                      without_abstention: Optional[Sequence[tuple[Any, Any]]] = None) -> dict[str, float]:
    """Compare wrong-verdict rates with and without the option to abstain.

    Each list holds ``(verdict, ground_truth)`` pairs for the same cases. In the abstaining run,
    a verdict of ``insufficient`` is routed to a person and is not a wrong verdict, but it
    lowers coverage. ``wrong_rate_*`` is wrong verdicts over all cases; ``selective_error`` is
    wrong verdicts over answered cases only. A good abstention policy lowers the wrong rate
    while keeping coverage high; ``reduction`` is the absolute drop in wrong rate.
    """
    def wrong_rate(pairs):
        pairs = list(pairs)
        if not pairs:
            return float("nan"), 0, 0
        answered = [(v, g) for v, g in pairs if str(getattr(v, "value", v)) not in ABSTAIN]
        wrong = sum(1 for v, g in answered if str(getattr(v, "value", v)) != str(getattr(g, "value", g)))
        return wrong / len(pairs), len(answered), wrong

    w_with, answered, wrong = wrong_rate(with_abstention)
    n = len(list(with_abstention))
    out = {
        "wrong_rate_with": float(w_with),
        "coverage": float(answered / n) if n else float("nan"),
        "abstention_rate": float(1 - answered / n) if n else float("nan"),
        "selective_error": float(wrong / answered) if answered else float("nan"),
    }
    if without_abstention is not None:
        w_without, _, _ = wrong_rate(without_abstention)
        out["wrong_rate_without"] = float(w_without)
        out["reduction"] = float(w_without - w_with)
    return out


def replay_success_rate(results: Sequence[Any]) -> float:
    """Fraction of replays that reproduced the original verdict. Accepts booleans or dicts with ``ok``."""
    vals = [bool(r.get("ok")) if isinstance(r, dict) else bool(r) for r in results]
    return float(np.mean(vals)) if vals else float("nan")


def clean(value: Any) -> Any:
    """Replace NaN and infinity with None, recursively, so reports are valid JSON."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    return value
