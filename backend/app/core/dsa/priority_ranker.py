import heapq
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    dt_id: str
    dt_code: str
    prob_30d: float
    est_avoided_cost_inr: float
    criticality_weight: float
    iot_breach_boost: float = 0.0

    @property
    def composite_score(self) -> float:
        # Score combines probability (0-100), economic outage impact (lakhs INR),
        # feeder criticality weight, plus live ESP32 IoT emergency boost.
        base = (self.prob_30d * 100.0) * max(self.est_avoided_cost_inr / 100000.0, 0.5) * self.criticality_weight
        return round(base + self.iot_breach_boost, 4)


class DispatchPriorityRanker:
    """
    Top-K Min-Heap Priority Ranker for Distribution Transformers.

    Complexity:
      - O(N log K) to extract the Top-K highest risk-impact transformers out of N DTs.
      - Paired with Redis ZSET for O(log N) live rank updates during IoT bursts.
    """

    @staticmethod
    def compute_composite_score(
        prob_30d: float,
        est_avoided_cost_inr: float,
        criticality_weight: float = 1.0,
        iot_breach_boost: float = 0.0,
    ) -> float:
        base = (prob_30d * 100.0) * max(est_avoided_cost_inr / 100000.0, 0.5) * criticality_weight
        return round(base + iot_breach_boost, 4)

    @staticmethod
    def top_k(candidates: list[RankedCandidate], k: int = 20) -> list[RankedCandidate]:
        if k <= 0 or not candidates:
            return []
        # Min-heap of size K holding (composite_score, prob_30d, dt_code, candidate)
        heap: list[tuple[float, float, str, RankedCandidate]] = []
        for cand in candidates:
            entry = (cand.composite_score, cand.prob_30d, cand.dt_code, cand)
            if len(heap) < k:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
        ranked = [item[3] for item in sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)]
        return ranked
