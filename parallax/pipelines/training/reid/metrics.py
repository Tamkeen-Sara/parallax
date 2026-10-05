"""Retrieval metrics for person re-identification (NumPy only).

The protocol is the standard Market-1501 one. For each query, gallery images of the same
identity seen by the same camera are removed before ranking, because matching a person to
another frame of the same camera shot is trivially easy and says nothing about cross-camera
re-identification. Queries that are left with no true match are skipped. Rank-k is the share
of queries whose first correct match is within the top k; mAP is the mean over queries of
average precision over the full ranked gallery.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def rank_metrics(
    qf: np.ndarray,
    gf: np.ndarray,
    q_pids: Sequence[int],
    g_pids: Sequence[int],
    q_cams: Sequence[int],
    g_cams: Sequence[int],
    ranks: Sequence[int] = (1, 5, 10),
    chunk: int = 512,
) -> dict:
    """Cosine-similarity retrieval metrics with same-camera same-identity exclusion."""
    qf, gf = l2_normalize(qf), l2_normalize(gf)
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_cams, g_cams = np.asarray(q_cams), np.asarray(g_cams)
    max_rank = max(ranks)
    cmc_sum = np.zeros(max_rank, dtype=np.float64)
    aps: list[float] = []
    for start in range(0, len(qf), chunk):
        sims = qf[start : start + chunk] @ gf.T
        for row, i in enumerate(range(start, min(start + chunk, len(qf)))):
            order = np.argsort(-sims[row], kind="stable")
            remove = (g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i])
            matches = (g_pids[order] == q_pids[i])[~remove].astype(np.float64)
            if not matches.any():
                continue
            hits = matches.cumsum()
            cmc = np.minimum(hits, 1.0)
            if len(cmc) < max_rank:
                cmc = np.concatenate([cmc, np.ones(max_rank - len(cmc))])
            cmc_sum += cmc[:max_rank]
            precision = hits / np.arange(1, len(matches) + 1)
            aps.append(float((precision * matches).sum() / matches.sum()))
    n = len(aps)
    out = {f"rank{k}": (float(cmc_sum[k - 1] / n) if n else 0.0) for k in ranks}
    out["mAP"] = float(np.mean(aps)) if n else 0.0
    out["num_query_evaluated"] = n
    out["num_query"] = int(len(qf))
    out["num_gallery"] = int(len(gf))
    return out
