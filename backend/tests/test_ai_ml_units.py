"""Unit tests for the AI/ML/DL layer (no DB / network required)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.modules.agent_orchestrator.graph import infer_suspected_fault
from app.modules.agent_orchestrator.guardrails import (
    ungrounded_numbers,
    validate_fault_category,
    validate_step_selection,
)
from app.modules.agent_orchestrator.tools import (
    assess_weather_hazards,
    weather_window_status,
)
from app.modules.knowledge.sop_store import SopParseError, parse_sop_markdown
from app.modules.nlp.ruler import extract_entities, in_text_repeat_hint
from app.modules.nlp.signals import parse_note
from app.modules.risk_ml.features import FEATURE_COLUMNS, compute_dt_features
from app.modules.risk_ml.physics import (
    aging_acceleration_factor,
    simulate_top_oil_and_hotspot,
    three_phase_unbalance_index,
)
from app.modules.risk_ml.predictor import risk_tier

# ---------------------------------------------------------------- NLP (spec Phase 2 verification)


def test_hinglish_bushing_oil_leak_is_oil_leak_with_high_severity():
    sig = parse_note("HT bushing se oil tapak raha")
    assert sig.fault_category == "OIL_LEAK"
    assert sig.nlp_severity_score >= 0.75


@pytest.mark.parametrize(
    ("note", "category"),
    [
        ("DO fuse 3rd time blown", "FUSE_TRIP"),
        ("loud humming at night", "THERMAL_OVERLOAD"),
        ("Routine PM check OK, silica gel blue", "ROUTINE_OK"),
        ("pink gel in breather", "INSULATION_STRESS"),
        ("LV bushing spark kar raha", "BUSHING_FAULT"),
    ],
)
def test_rule_stage_categories(note: str, category: str):
    assert parse_note(note, use_semantic=False).fault_category == category


def test_negated_symptom_is_ignored_and_repeat_hint_parsed():
    ents = extract_entities("no oil leak found, neutral burnt")
    assert [e.spec_category for e in ents] == ["THERMAL_OVERLOAD"]
    assert in_text_repeat_hint("DO fuse 3rd time blown") == 2
    assert parse_note("DO fuse 3rd time blown", use_semantic=False).nlp_severity_score > 0.84


def test_semantic_stage_catches_keyword_free_note():
    sig = parse_note("insulator pe crack dikh raha")
    assert sig.stage == "semantic"
    assert sig.fault_category == "BUSHING_FAULT"


# ---------------------------------------------------------------- IEEE C57.91 physics


def test_aging_factor_reference_and_doubling():
    assert aging_acceleration_factor(110.0) == pytest.approx(1.0)
    # Ageing roughly doubles per ~6-7 °C above the 110 °C reference.
    assert 1.8 < float(aging_acceleration_factor(116.0)) < 2.3
    assert float(aging_acceleration_factor(98.0)) < 0.35


def test_steady_state_rated_load_hotspot_matches_ieee_rise():
    n = 400
    top_oil, hotspot = simulate_top_oil_and_hotspot(np.ones(n), np.full(n, 30.0), np.full(n, 15.0))
    assert top_oil[-1] == pytest.approx(30.0 + 55.0, abs=0.5)
    assert hotspot[-1] == pytest.approx(30.0 + 55.0 + 25.0, abs=0.5)


def test_unbalance_index_formula():
    idx = three_phase_unbalance_index(np.array([120.0]), np.array([100.0]), np.array([80.0]))
    assert idx[0] == pytest.approx((120 - 80) / 100)


# ---------------------------------------------------------------- shared feature builder


def _telemetry(days: int, load: float) -> pd.DataFrame:
    ts = pd.date_range(end=datetime(2026, 6, 1, tzinfo=UTC), periods=days * 24, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"ts": ts, "load_pct": load, "i_r": 110.0, "i_y": 100.0, "i_b": 90.0, "oil_temp_c": 70.0, "ambient_temp_c": 32.0}
    )


def test_feature_builder_emits_full_vector_and_scales_partial_windows():
    as_of = datetime(2026, 6, 1, tzinfo=UTC)
    sig = pd.DataFrame(
        {
            "reported_at": pd.to_datetime([as_of - timedelta(days=3)], utc=True),
            "fault_category": ["OIL_LEAK"],
            "nlp_severity_score": [0.92],
            "repeat_symptom_count_30d": [1],
        }
    )
    asset = {"rated_kva": 100, "age_years": 12, "is_aluminum_winding": 1, "vendor_repeat_failures": 0, "days_since_last_pm": 40}
    f = compute_dt_features(_telemetry(20, 90.0), sig, asset, as_of, humidity_mean_30d=80.0)
    assert set(f) == set(FEATURE_COLUMNS)
    assert f["oil_leak_signals_60d"] == 1 and f["nlp_severity_max_90d"] == pytest.approx(0.92)
    # 20 days observed fully above 85% -> 30-day overload hours extrapolated to the full window.
    assert f["overload_hrs_85_30d"] == pytest.approx(30 * 24, rel=0.02)
    assert f["unbalance_idx_mean_30d"] == pytest.approx(0.2, abs=1e-6)
    assert f["humidity_x_bushing"] == 0.0  # humidity known, but no bushing reports


def test_feature_builder_handles_no_telemetry():
    f = compute_dt_features(
        pd.DataFrame(columns=["ts", "load_pct", "i_r", "i_y", "i_b", "oil_temp_c", "ambient_temp_c"]),
        pd.DataFrame(columns=["reported_at", "fault_category", "nlp_severity_score", "repeat_symptom_count_30d"]),
        {"rated_kva": 63, "age_years": 3, "is_aluminum_winding": 0},
        datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert np.isnan(f["load_mean_30d"]) and f["nlp_severity_max_90d"] == 0.0


@pytest.mark.parametrize(("score", "tier"), [(10, "HEALTHY"), (40, "WATCH"), (65, "HIGH_RISK"), (84.9, "HIGH_RISK"), (85, "CRITICAL")])
def test_spec_risk_tiers(score: float, tier: str):
    assert risk_tier(score) == tier


# ---------------------------------------------------------------- agent guardrails


def test_guardrail_flags_invented_numbers():
    evidence = {"risk_score": 87.7, "hotspot": 134.06, "notes": ["DO fuse 3rd time"]}
    assert ungrounded_numbers("Risk 88/100, hot-spot 134 °C over 30 days", evidence) == []
    assert ungrounded_numbers("Oil temperature reached 142 °C", evidence) == ["142"]


def test_guardrail_fault_and_step_validation():
    assert validate_fault_category("OIL_LEAK", {"OIL_LEAK"}) == "OIL_LEAK"
    assert validate_fault_category("OIL_LEAK", {"THERMAL_OVERLOAD"}) is None
    assert validate_fault_category("MADE_UP", {"MADE_UP"}) is None
    cands = {"S1.1": {}, "S1.2": {}}
    assert validate_step_selection(["S1.2", "S9.9", "S1.2", 3], cands) == ["S1.2"]


def test_fault_vote_prefers_field_evidence_over_correlated_shap():
    shap = [{"feature": f, "impact": 1.5} for f in ("aging_factor_30d", "hotspot_max_c_30d", "load_p95_30d", "thermal_residual_c_7d")]
    notes = [{"fault_category": "OIL_LEAK", "severity": 0.95, "repeat_count_30d": 1}] * 2
    primary, secondary, votes = infer_suspected_fault(shap, notes)
    assert primary == "OIL_LEAK" and secondary == "THERMAL_OVERLOAD"
    assert votes["THERMAL_OVERLOAD"] == pytest.approx(2.0)


# ---------------------------------------------------------------- weather hazard windows


def test_weather_hazard_window_skips_thunderstorm():
    now = datetime(2026, 12, 10, 18, 0, tzinfo=UTC)  # 23:30 IST
    times = [(now + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(72)]
    codes = [95 if 2 <= h <= 20 else 1 for h in range(72)]  # storm through next IST morning/afternoon
    hourly = {
        "time": times,
        "weather_code": codes,
        "precipitation": [0.0] * 72,
        "wind_gusts_10m": [10.0] * 72,
        "temperature_2m": [25.0] * 72,
    }
    out = assess_weather_hazards(hourly, now=now)
    assert out["thunderstorm_forecast"] is True
    win = out["recommended_window"]
    assert win is not None
    assert datetime.fromisoformat(win["start_utc"]) > now + timedelta(hours=21)
    assert weather_window_status(out).startswith("SAFE_WINDOW_AFTER_HAZARD")
    assert weather_window_status({"available": False}).startswith("FORECAST_UNAVAILABLE")


# ---------------------------------------------------------------- SOP corpus parsing


def test_sop_markdown_parser():
    raw = """---
doc_id: T-1
title: Test SOP
authority: unit test
---
## Oil leak repair
fault_tags: OIL_LEAK, ALL
kva: 0-250
safety_lockout: false
spares: Gasket kit; none; Oil 20L
Intro text.
steps:
- Step one
- Step two
"""
    (chunk,) = parse_sop_markdown(raw)
    assert chunk.chunk_id == "T-1#oil-leak-repair"
    assert chunk.fault_tags == ["OIL_LEAK", "ALL"] and chunk.kva_max == 250
    assert chunk.steps == ["Step one", "Step two"] and chunk.spares == ["Gasket kit", "Oil 20L"]
    # CRLF files parse identically; files without front-matter / doc_id are rejected, never silently empty.
    assert parse_sop_markdown(raw.replace("\n", "\r\n"))[0].chunk_id == chunk.chunk_id
    with pytest.raises(SopParseError):
        parse_sop_markdown("## no header\n- step")
    with pytest.raises(SopParseError):
        parse_sop_markdown("---\ntitle: x\n---\n## A\n- step")


# ---------------------------------------------------------------- Phase-2 oil temperature forecaster


def test_seasonal_forecaster_tracks_daily_cycle_and_breach_eta():
    from app.modules.iot.tsf_forecaster import SeasonalRidgeForecaster

    ts = pd.date_range("2026-11-01", periods=24 * 14, freq="1h", tz="UTC")
    daily = np.sin(2 * np.pi * ts.hour / 24)
    trend = np.linspace(0, 6, len(ts))  # slow heating trend
    hist = pd.DataFrame({"ts": ts, "oil_temp_c": 80 + 8 * daily + trend, "load_pct": 70 + 20 * daily})
    res = SeasonalRidgeForecaster().forecast(hist, horizon_hours=72, breach_c=93.0)
    assert len(res.predicted_oil_temp_c) == 72
    peak_hours = [i for i, t in enumerate(res.timestamps) if pd.Timestamp(t).hour == 6]
    trough_hours = [i for i, t in enumerate(res.timestamps) if pd.Timestamp(t).hour == 18]
    assert np.mean([res.predicted_oil_temp_c[i] for i in peak_hours]) > np.mean([res.predicted_oil_temp_c[i] for i in trough_hours]) + 8
    assert res.thermal_breach_eta_hours is not None


def test_forecaster_rejects_short_history():
    from app.modules.iot.tsf_forecaster import SeasonalRidgeForecaster

    ts = pd.date_range("2026-11-01", periods=24, freq="1h", tz="UTC")
    with pytest.raises(ValueError):
        SeasonalRidgeForecaster().forecast(pd.DataFrame({"ts": ts, "oil_temp_c": 70.0, "load_pct": 50.0}))


# ---------------------------------------------------------------- review fixes: SDE edits + worker payload
def test_sde_edit_payload_is_typed():
    from pydantic import ValidationError

    from app.modules.agent_orchestrator.router import DecisionRequest

    ok = DecisionRequest(decision="edit", reviewer_id="sde-1", edits={"inspection_checklist": ["Check gasket"]})
    assert ok.edits.inspection_checklist == ["Check gasket"]
    for bad in (
        {"recommended_crew_id": "not-a-uuid"},
        {"inspection_checklist": "a string, not a list"},
        {"unknown_field": 1},
        {},
    ):
        with pytest.raises(ValidationError):
            DecisionRequest(decision="edit", reviewer_id="sde-1", edits=bad)


def test_worker_payload_parsing():
    from app.workers.ml_worker import _payload

    assert _payload({"payload": '{"subdivision_code": "BBSR-1"}'}) == {"subdivision_code": "BBSR-1"}
    assert _payload({"payload": "not json"}) == {} and _payload({}) == {} and _payload({"payload": "[1]"}) == {}


def test_sde_edit_keeps_mandatory_safety_steps():
    """An SDE 'edit' replaces fault steps only; lockout/restoration steps are always preserved."""
    from app.modules.agent_orchestrator.graph import merge_sde_checklist

    plan = [
        {"step_no": 1, "category": "SAFETY_LOCKOUT", "instruction_en": "Isolate", "citation": "SOP-SAFE-01#iso"},
        {"step_no": 2, "category": "OIL_LEAK", "instruction_en": "Check gasket", "citation": "SOP-OIL#1"},
        {"step_no": 3, "category": "RESTORATION", "instruction_en": "Return permit", "citation": "SOP-SAFE-01#rest"},
    ]
    out = merge_sde_checklist(plan, ["Replace bushing", "Top up oil"])
    assert [i["category"] for i in out] == ["SAFETY_LOCKOUT", "SDE_EDIT", "SDE_EDIT", "RESTORATION"]
    assert [i["step_no"] for i in out] == [1, 2, 3, 4]
    assert "OIL_LEAK" not in {i["category"] for i in out}
