"""A rough text measure for comparing a model's person description with a dataset caption.

The measure is deliberately simple and is only a proxy. Two descriptions of the same person can
use different words, and a description can be correct and still miss what the caption mentions,
so a low score does not mean a wrong description and a high one does not mean a right one. It
is used to compare models and prompts on the same data, never as an accuracy.

Three scores are computed between a candidate and one reference text, after lower casing,
removing punctuation and stop words, and folding a few synonyms:

* ``word_f1``: F1 of the content words (the share of the candidate's words found in the
  reference, and the share of the reference's words found in the candidate).
* ``colour_f1``: F1 over the set of colour words each text mentions.
* ``garment_f1``: F1 over the set of garment and carried item words each text mentions.

When there are several references (RSTPReid has two captions per image) the best score over the
references is used. A baseline that scores the same candidates against the captions of a
different person shows how much of the score is just shared everyday vocabulary.
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Optional

STOP = frozenset("""a an the is are was were be been being has have had with without and or of on in at to for from by as it its his
her their he she they this that these those who whom which while wearing wears wear carrying carries carry
appears appear seems seem looks look person man woman male female lady guy people""".split())
COLOURS = frozenset("black white red blue green yellow gray orange brown pink purple beige khaki navy cream maroon".split())
GARMENTS = frozenset("""coat jacket shirt tshirt pants shorts skirt dress jeans sweater hoodie shoes backpack bag handbag cap hat scarf
vest shawl suit glasses mask gloves""".split())
SYNONYMS = {"grey": "gray", "trousers": "pants", "trouser": "pants", "pant": "pants", "sneakers": "shoes", "sneaker": "shoes",
            "boots": "shoes", "boot": "shoes", "tee": "tshirt", "shirts": "shirt", "jackets": "jacket", "coats": "coat",
            "bags": "bag", "backpacks": "backpack", "hats": "hat", "caps": "cap", "glass": "glasses", "sweatshirt": "hoodie",
            "windbreaker": "jacket", "blouse": "shirt", "blue-jeans": "jeans"}


def content_words(text: str) -> list[str]:
    text = text.lower().replace("t-shirt", "tshirt").replace("t shirt", "tshirt")
    out = []
    for w in re.findall(r"[a-z]+", text):
        w = SYNONYMS.get(w, w)
        if w not in STOP and len(w) > 1:
            out.append(w)
    return out


def _f1(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    hit = len(a & b)
    if hit == 0:
        return 0.0
    p, r = hit / len(a), hit / len(b)
    return 2 * p * r / (p + r)


def scores(candidate: str, reference: str) -> dict[str, float]:
    c, r = set(content_words(candidate)), set(content_words(reference))
    return {"word_f1": _f1(c, r), "colour_f1": _f1(c & COLOURS, r & COLOURS), "garment_f1": _f1(c & GARMENTS, r & GARMENTS)}


def best_scores(candidate: str, references: Iterable[str]) -> dict[str, float]:
    """The best of each score over the references."""
    all_s = [scores(candidate, ref) for ref in references]
    return {k: max(s[k] for s in all_s) for k in ("word_f1", "colour_f1", "garment_f1")}


def compare(items: list[tuple[str, list[str]]], seed: int = 0) -> dict[str, object]:
    """Mean scores of candidates against their own references and against another item's references.

    ``items`` is a list of ``(candidate, references)``. The baseline pairs each candidate with the
    references of a different item (a fixed shuffle with no item paired with itself), and
    ``win_rate`` is the share of items whose own references score higher than the other ones on
    ``word_f1``, which shows whether the measure can tell descriptions of different people apart.
    """
    n = len(items)
    if n < 2:
        return {"items": n}
    rng = random.Random(seed)
    order = list(range(n))
    while True:
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            break
    own = [best_scores(c, refs) for c, refs in items]
    other = [best_scores(items[i][0], items[order[i]][1]) for i in range(n)]
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    wins = sum(o["word_f1"] > x["word_f1"] for o, x in zip(own, other))
    ties = sum(o["word_f1"] == x["word_f1"] for o, x in zip(own, other))
    return {
        "items": n,
        "own_references": {k: round(mean(own, k), 4) for k in own[0]},
        "other_persons_references": {k: round(mean(other, k), 4) for k in other[0]},
        "win_rate_word_f1": round(wins / n, 4), "tie_rate_word_f1": round(ties / n, 4),
    }


def forbidden_terms(text: str, terms: Optional[Iterable[str]] = None) -> list[str]:
    """Terms a description must not use (faces, emotion, intent, religion, ethnicity), found as word starts."""
    terms = terms or ("face", "smil", "angry", "happy", "sad", "emotion", "intent", "ethnic", "religio", "muslim", "hindu")
    low = text.lower()
    return [t for t in terms if re.search(r"\b" + t, low)]
