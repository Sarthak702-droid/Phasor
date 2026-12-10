import pytest

from app.core.dsa.fault_aho_corasick import FaultTrieMatcher
from app.core.dsa.priority_ranker import DispatchPriorityRanker, RankedCandidate
from app.core.dsa.route_optimizer import CrewRouteOptimizer, Waypoint
from app.core.dsa.sliding_window import (
    EWMAThermalCoupler,
    RapidOilDropDetector,
    SlidingWindowOverloadTracker,
    WelfordOnlineStats,
)
from app.core.dsa.work_order_fsm import InvalidStateTransitionError, WorkOrderFSM
from app.modules.ingestion.adapters import (
    DiscomIS15959MdmsAdapter,
    OpenMeteoWeatherAdapter,
)
from app.modules.nlp.lexicon import HINDI_ENGLISH_PATTERNS
from app.modules.nlp.service import nlp_service


def test_aho_corasick_hinglish_extraction_and_spans():
    note = "DTR par tel tapak rha hai aur HT fuse uda hai, jumper dhila"
    res = nlp_service.parse(note)
    cats = set(res["fault_categories"])
    assert "oil_leak" in cats
    assert "ht_fuse" in cats
    assert "jumper_loose" in cats
    assert res["severity_score"] >= 0.90
    assert len(res["embedding_pca8"]) == 8

    for tag in res["nlp_fault_tags"]:
        assert note[tag["start"] : tag["end"]] == tag["matched_text"]


def test_aho_corasick_longest_match_resolution():
    matcher = FaultTrieMatcher(HINDI_ENGLISH_PATTERNS)
    matches = matcher.extract("HV bushing flashover observed with oil leakage")
    cats = [m.category for m in matches]
    assert "bushing_crack" in cats
    assert "oil_leak" in cats
    for i in range(len(matches) - 1):
        assert matches[i].end <= matches[i + 1].start


def test_sliding_window_monotonic_deque_and_welford():
    tracker = SlidingWindowOverloadTracker(window_size=4)
    vals = [60.0, 92.0, 104.0, 88.0, 50.0, 52.0, 45.0]
    peaks = [tracker.push(v) for v in vals]
    assert peaks == [60.0, 92.0, 104.0, 104.0, 104.0, 104.0, 88.0]
    summary = tracker.summary()
    assert summary.max_streak_above_85 == 3
    assert summary.current_streak_above_85 == 0

    welford = WelfordOnlineStats(min_samples=5)
    for _ in range(10):
        welford.update(70.0)
    welford.update(72.0)
    welford.update(68.0)
    z = welford.update(25.0)
    assert z < -3.0


def test_rapid_oil_drop_detector_60s_window():
    det = RapidOilDropDetector(window_seconds=60, drop_threshold_pct=10.0)
    triggered1, drop1 = det.push(1000.0, 92.0)
    assert triggered1 is False and drop1 == 0.0
    triggered2, drop2 = det.push(1025.0, 89.0)
    assert triggered2 is False and drop2 == 3.0
    # Sudden 16% oil loss within 45s window -> theft / rupture alarm
    triggered3, drop3 = det.push(1045.0, 76.0)
    assert triggered3 is True and drop3 == 16.0


def test_ewma_thermal_decoupling():
    coupler = EWMAThermalCoupler(alpha=0.5)
    out = coupler.update(load_pct=50.0, oil_temp_c=78.0, ambient_temp_c=34.0)
    assert out["is_thermal_anomaly"] is True
    assert float(out["thermal_decoupling_c"]) > 20.0


def test_priority_ranker_top_k_min_heap():
    cands = [
        RankedCandidate("1", "DT-1", 0.30, 280000, 1.0),
        RankedCandidate("2", "DT-2", 0.94, 280000, 1.35),
        RankedCandidate("3", "DT-3", 0.72, 360000, 1.0),
        RankedCandidate("4", "DT-4", 0.55, 280000, 1.0, iot_breach_boost=1500.0),
    ]
    top2 = DispatchPriorityRanker.top_k(cands, k=2)
    assert [c.dt_code for c in top2] == ["DT-4", "DT-2"]


def test_crew_route_optimizer_2opt_reduces_distance():
    origin = Waypoint("DEPOT", "Depot", 20.300, 85.820)
    stops = [
        Waypoint("A", "DT-A", 20.350, 85.820, 0.9, "CRITICAL"),
        Waypoint("B", "DT-B", 20.305, 85.822, 0.85, "CRITICAL"),
        Waypoint("C", "DT-C", 20.345, 85.825, 0.80, "CRITICAL"),
        Waypoint("D", "DT-D", 20.310, 85.825, 0.78, "HIGH"),
    ]
    route = CrewRouteOptimizer.optimize(origin, stops, risk_weighted=True)
    assert route.risk_weighted is True
    assert route.total_distance_km <= route.naive_distance_km
    assert len(route.ordered_waypoints) == 5
    assert route.ordered_waypoints[0].node_id == "DEPOT"


def test_work_order_fsm_guards():
    WorkOrderFSM.validate_transition("OPEN", "DISPATCHED", assigned_crew_id="crew-1")
    with pytest.raises(InvalidStateTransitionError):
        WorkOrderFSM.validate_transition("OPEN", "DISPATCHED", assigned_crew_id=None)
    with pytest.raises(InvalidStateTransitionError):
        WorkOrderFSM.validate_transition("DISPATCHED", "VERIFIED_CLOSED", field_outcome=None)
    with pytest.raises(InvalidStateTransitionError):
        WorkOrderFSM.validate_transition("VERIFIED_CLOSED", "OPEN")


def test_ingestion_adapters_and_sensor_bounds():
    mdms = DiscomIS15959MdmsAdapter().adapt(
        {
            "DTR_CODE": "DT-042",
            "DATE_TIME": "2026-12-10T10:15:00Z",
            "KW_TOT": "81.0",
            "PF": "0.9",
            "IR": "140",
            "IY": "120",
            "IB": "118",
            "OTI_TEMP": "-127.0",
        }
    )
    assert mdms.load_kva == 90.0
    _, _, fault, reason = mdms.check_physical_bounds(100)
    assert fault is True and "DS18B20_DISCONNECT_-127C" in reason

    wx = OpenMeteoWeatherAdapter.adapt_hourly_json(
        {
            "hourly": {
                "time": ["2026-05-15T14:00"],
                "temperature_2m": [43.8],
                "relative_humidity_2m": [38.0],
                "rain": [0.0],
            }
        }
    )
    assert len(wx) == 1 and wx[0].ambient_temp_c == 43.8
