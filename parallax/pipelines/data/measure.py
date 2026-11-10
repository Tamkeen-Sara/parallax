"""Annotation measurements: agreement with gold, Cohen's kappa, and review action counts.

These are the numbers the annotation study reports (plan Tasks 1.6, 1.7 and 2.3): how often a
reviewer's final label matches the gold label, how far that agreement is above chance (Cohen's
kappa), and how often the machine's proposal was accepted, edited or rejected. Reporting the
acceptance rate next to agreement is what stops a high acceptance rate from hiding automation
bias.

``STUDY_COLUMNS`` is the one row per review that the study table holds. The simulated annotator
writes the same columns as the real review screen, so the analysis code is tested before any
person labels anything.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Hashable, Iterable, Sequence

STUDY_COLUMNS = ("item_id", "task", "condition", "annotator", "proposed_label", "final_label", "gold_label",
                 "action", "seconds", "replays", "edits", "schema_version", "screen_version", "simulated")
ACTIONS = ("accepted", "edited", "rejected")


def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items where the two label lists agree."""
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa: observed agreement corrected for the agreement expected by chance.

    kappa = (p_o - p_e) / (1 - p_e), where p_e sums, over labels, the product of the two raters'
    label frequencies. It is 1 for perfect agreement and 0 for chance-level agreement. When both
    raters use one single label, p_e is 1 and kappa is defined here as 1 if they agree fully.
    """
    p_o = agreement(a, b)
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def expected_kappa_vs_gold(gold_freq: dict[Hashable, float], error_rate: float) -> float:
    """Kappa expected between gold and an annotator who errs with the given rate.

    The model is the simulated annotator's: with probability ``1 - error_rate`` the annotator
    gives the gold label, otherwise one of the other ``K - 1`` labels chosen uniformly. Then
    p_o = 1 - e, the annotator's label frequency is q_k = p_k (1 - e) + (1 - p_k) e / (K - 1), and
    p_e = sum of p_k q_k.
    """
    total = sum(gold_freq.values())
    p = {k: v / total for k, v in gold_freq.items()}
    k = len(p)
    if k < 2:
        raise ValueError("need at least two labels")
    e = error_rate
    q = {lab: p[lab] * (1 - e) + (1 - p[lab]) * e / (k - 1) for lab in p}
    p_e = sum(p[lab] * q[lab] for lab in p)
    return ((1 - e) - p_e) / (1 - p_e)


def action_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = {a: 0 for a in ACTIONS}
    for r in rows:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    return counts


def summarise_review(rows: list[dict[str, Any]], label_space: Sequence[str]) -> dict[str, Any]:
    """Per-run measurements over study rows that carry a gold label.

    ``label_space`` is the full set of labels, so kappa is computed over the same classes even
    when a run happens not to use some of them.
    """
    gold = [r["gold_label"] for r in rows]
    final = [r["final_label"] for r in rows]
    proposed = [r["proposed_label"] for r in rows]
    counts = action_counts(rows)
    n = len(rows)
    unknown = sorted({x for x in gold + final + proposed if x not in label_space})
    if unknown:
        raise ValueError(f"labels outside the label space: {unknown}")
    return {
        "items": n,
        "gold_accuracy": agreement(final, gold),
        "kappa_vs_gold": cohen_kappa(final, gold),
        "proposer_accuracy": agreement(proposed, gold),
        "actions": counts,
        "action_rates": {a: (c / n if n else 0.0) for a, c in counts.items()},
        # How often the reviewer kept a proposal that gold says is wrong: the automation bias signal.
        "accepted_when_wrong": sum(1 for r in rows if r["action"] == "accepted" and r["proposed_label"] != r["gold_label"]),
        "median_seconds": sorted(r["seconds"] for r in rows)[n // 2] if n else None,
    }
