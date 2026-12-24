"""Phase 19C tests: causal thermal sensor fusion, leakage prevention, and calibration evaluation."""

import pathlib
import pandas as pd
from app.services.sensor_fusion_service import (
    evaluate_against_calibration_truth,
    reconstruct_fire_state,
)


def test_causal_sensor_fusion_and_calibration_eval():
    root = pathlib.Path(__file__).resolve().parents[2] / "organizer_dataset"
    tp = pd.read_csv(root / "thermal_packets.csv")
    ct = pd.read_csv(root / "calibration_truth.csv")
    sc = str(ct["scenario_id"].iloc[0])
    step = int(sorted(ct["cutoff_step"].unique())[0])

    rec = reconstruct_fire_state(tp, sc, step, method="quality_recency", threshold=0.5)
    assert len(rec["evidence_grid"]) == 64 and len(rec["evidence_grid"][0]) == 64
    assert len(rec["units_summary"]) == 16
    assert 0.0 <= rec["observation_coverage"] <= 1.0

    ev = evaluate_against_calibration_truth(ct, rec)
    assert 0.0 <= ev["f1"] <= 1.0
    assert 0.0 <= ev["iou"] <= 1.0
    assert ev["confusion_matrix"]["tp"] + ev["confusion_matrix"]["fp"] + ev["confusion_matrix"]["tn"] + ev["confusion_matrix"]["fn"] == 4096


def test_future_leakage_and_missing_observations_preserved():
    df = pd.DataFrame([
        {"scenario_id": "S1", "packet_id": "P1", "source_id": "SAT", "cell_id": "C0000", "event_step": 1, "available_step": 1, "thermal_value": 80.0, "thermal_unit": "pct", "quality_hint": 0.9},
        {"scenario_id": "S1", "packet_id": "P2", "source_id": "SAT", "cell_id": "C0001", "event_step": 1, "available_step": 5, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9},
        {"scenario_id": "S1", "packet_id": "P3", "source_id": "SAT", "cell_id": "C0002", "event_step": 1, "available_step": 1, "thermal_value": None, "thermal_unit": "fraction", "quality_hint": 0.9},
    ])
    rec = reconstruct_fire_state(df, "S1", cutoff_step=2, method="quality_recency", threshold=0.5)
    assert rec["burning_grid"][0][0] == 1  # P1 normalized 80% -> 0.8 >= 0.5
    assert rec["observed_mask"][0][1] is False  # P2 delayed (available_step=5 > 2)
    assert rec["observed_mask"][0][2] is False  # P3 missing thermal_value preserved as unobserved


def test_causal_cell_features_shape_and_leakage():
    from app.services.sensor_fusion_service import build_causal_cell_features

    df = pd.DataFrame([
        {"scenario_id": "S1", "packet_id": "P1", "source_id": "SAT", "cell_id": "C0000", "event_step": 1, "available_step": 1, "thermal_value": 0.8, "thermal_unit": "fraction", "quality_hint": 0.9},
        {"scenario_id": "S1", "packet_id": "P2", "source_id": "SAT", "cell_id": "C0001", "event_step": 5, "available_step": 5, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9},
    ])
    feats = build_causal_cell_features(df, "S1", cutoff_step=3, window_steps=6)
    assert feats.shape == (4096, 12)
    assert feats[0, 0] == 0.8  # C0000 observed
    assert feats[1, 8] == 0.0  # C0001 not yet available at cutoff 3 (is_observed == 0)
