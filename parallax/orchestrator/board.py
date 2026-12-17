"""The evidence board, extending the AgenticVAU anchor registry.

Every finding becomes a claim with its source, confidence and evidence. A claim is verified only
when it comes directly from stored data, or when two independent sources agree on the same
topic. Two sources that disagree on a topic make both claims unclear. The stop rule and these
statuses run in code; the model reads the board but cannot change a status.
"""

from __future__ import annotations

from typing import Any, Optional

from parallax.core.schemas import Claim, ClaimStatus


class EvidenceBoard:
    def __init__(self) -> None:
        self.claims: list[Claim] = []
        self._topics: dict[str, list[tuple[str, str]]] = {}  # topic key -> [(claim_id, value)]

    def add(
        self,
        text: str,
        source: str,
        topic: str,
        confidence: float = 0.5,
        direct_data: bool = False,
        evidence_refs: Optional[list[str]] = None,
        detail: Optional[dict[str, Any]] = None,
    ) -> Claim:
        cid = f"C{len(self.claims) + 1}"
        c = Claim(
            claim_id=cid,
            text=text,
            source=source,
            direct_data=direct_data,
            confidence=round(float(confidence), 3),
            evidence_refs=list(evidence_refs or []),
            status=ClaimStatus.verified if direct_data else ClaimStatus.candidate,
            topic=topic,
            detail=dict(detail or {}),
        )
        self.claims.append(c)
        key, _, value = topic.partition("=")
        if value:
            for other_id, other_value in self._topics.get(key, []):
                other = self.get(other_id)
                if other is None or other.source == source:
                    continue
                if other_value == value:
                    for x in (c, other):
                        if x.status in (ClaimStatus.candidate, ClaimStatus.unclear):
                            x.status = ClaimStatus.verified
                    c.supports.append(other.claim_id)
                    other.supports.append(c.claim_id)
                elif not other.direct_data and not c.direct_data:
                    other.status = c.status = ClaimStatus.unclear
                elif other.direct_data and not c.direct_data:
                    c.status = ClaimStatus.rejected
            self._topics.setdefault(key, []).append((cid, value))
        return c

    def get(self, claim_id: str) -> Optional[Claim]:
        return next((c for c in self.claims if c.claim_id == claim_id), None)

    def topic(self, c: Claim) -> str:
        return c.topic

    def as_text(self) -> str:
        if not self.claims:
            return "The evidence board is empty."
        lines = []
        for c in self.claims:
            lines.append(f"[{c.claim_id}] ({c.status.value}, source {c.source}, confidence {c.confidence}) {c.text}")
        return "\n".join(lines)

    def as_state(self) -> list[dict[str, Any]]:
        return [{"claim_id": c.claim_id, "text": c.text, "status": c.status.value, "topic": self.topic(c), "source": c.source} for c in self.claims]

    def verified_ids(self) -> set[str]:
        return {c.claim_id for c in self.claims if c.status == ClaimStatus.verified}
