import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Waypoint:
    node_id: str
    label: str
    lat: float
    lon: float
    prob_30d: float = 0.0
    risk_band: str = "DEPOT"


@dataclass(frozen=True, slots=True)
class RouteLeg:
    from_id: str
    to_id: str
    distance_km: float
    est_minutes: float


@dataclass(frozen=True, slots=True)
class OptimizedRoute:
    ordered_waypoints: list[Waypoint]
    legs: list[RouteLeg]
    total_distance_km: float
    est_total_travel_minutes: float
    naive_distance_km: float
    distance_saved_km: float
    risk_weighted: bool = True


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


class CrewRouteOptimizer:
    """
    Risk-Weighted Graph Crew Route Optimizer:
      Greedy Nearest-Neighbor weighted by `(distance / risk_score)` + 2-Opt TSP Refinement.

    Minimizes field travel time while ensuring imminent-burnout transformers
    are prioritized earlier along the open-path dispatch tour.
    Complexity: O(K^2 * iterations).
    """

    ROAD_TORTUOSITY_FACTOR = 1.28  # Indian urban/peri-urban feeder road multiplier vs straight-line
    AVG_CREW_SPEED_KMPH = 26.0

    @classmethod
    def optimize(
        cls,
        origin: Waypoint,
        stops: list[Waypoint],
        *,
        risk_weighted: bool = True,
    ) -> OptimizedRoute:
        if not stops:
            return OptimizedRoute(
                ordered_waypoints=[origin],
                legs=[],
                total_distance_km=0.0,
                est_total_travel_minutes=0.0,
                naive_distance_km=0.0,
                distance_saved_km=0.0,
                risk_weighted=risk_weighted,
            )

        nodes = [origin, *stops]
        n = len(nodes)
        dist = [[0.0] * n for _ in range(n)]
        cost = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = haversine_km(nodes[i].lat, nodes[i].lon, nodes[j].lat, nodes[j].lon) * cls.ROAD_TORTUOSITY_FACTOR
                dist[i][j] = d
                dist[j][i] = d
                # Risk-weighted edge traversal cost: distance / risk_score
                if risk_weighted:
                    cost[i][j] = d / max(nodes[j].prob_30d, 0.25)
                    cost[j][i] = d / max(nodes[i].prob_30d, 0.25)
                else:
                    cost[i][j] = d
                    cost[j][i] = d

        # Naive input order distance (priority-rank order without spatial optimization)
        naive_dist = sum(dist[i][i + 1] for i in range(n - 1))

        # Step 1: Greedy Nearest Neighbor on (distance / risk_score) from depot (index 0)
        unvisited = set(range(1, n))
        tour = [0]
        while unvisited:
            curr = tour[-1]
            nxt = min(unvisited, key=lambda idx: cost[curr][idx])
            tour.append(nxt)
            unvisited.remove(nxt)

        # Step 2: 2-Opt Local Search refinement on physical road distance (keep origin fixed at index 0)
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    a, b = tour[i - 1], tour[i]
                    c, d = tour[j], tour[j + 1] if j + 1 < n else None
                    before = dist[a][b] + (dist[c][d] if d is not None else 0.0)
                    after = dist[a][c] + (dist[b][d] if d is not None else 0.0)
                    if after + 1e-6 < before:
                        tour[i : j + 1] = reversed(tour[i : j + 1])
                        improved = True

        ordered = [nodes[idx] for idx in tour]
        legs: list[RouteLeg] = []
        total_km = 0.0
        for pos in range(len(tour) - 1):
            u, v = tour[pos], tour[pos + 1]
            leg_km = dist[u][v]
            total_km += leg_km
            legs.append(
                RouteLeg(
                    from_id=nodes[u].node_id,
                    to_id=nodes[v].node_id,
                    distance_km=round(leg_km, 2),
                    est_minutes=round((leg_km / cls.AVG_CREW_SPEED_KMPH) * 60.0, 1),
                )
            )

        return OptimizedRoute(
            ordered_waypoints=ordered,
            legs=legs,
            total_distance_km=round(total_km, 2),
            est_total_travel_minutes=round((total_km / cls.AVG_CREW_SPEED_KMPH) * 60.0, 1),
            naive_distance_km=round(naive_dist, 2),
            distance_saved_km=round(max(naive_dist - total_km, 0.0), 2),
            risk_weighted=risk_weighted,
        )
