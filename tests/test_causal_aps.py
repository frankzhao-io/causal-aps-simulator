"""Unit & integration tests for Causal APS Simulator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.causal_engine import CausalAPSEngine, get_causal_dag_topology
from src.simulator import generate_historical_logs


def test_simulator_selection_bias_and_schema():
    df = generate_historical_logs(n_samples=600, seed=7)
    assert len(df) == 600
    expected_cols = {
        "order_surge_index",
        "urgent_order_ratio",
        "machine_breakdown_prob",
        "setup_time_reduction",
        "dispatching_rule",
        "bottleneck_utilization",
        "avg_queue_wait_time",
        "total_tardiness_hours",
    }
    assert expected_cols.issubset(df.columns)
    # Selection bias: order surge positively correlates with setup_time_reduction
    assert df["order_surge_index"].corr(df["setup_time_reduction"]) > 0.30


def test_causal_engine_strips_selection_bias():
    df = generate_historical_logs(n_samples=1500, seed=42)
    engine = CausalAPSEngine(random_state=42)
    summary = engine.fit(df)

    # Naive unadjusted slope is misled upward (> 0) by selection bias
    assert summary.naive_setup_slope_per_10pct > 0
    # EconML CausalForestDML recovers the true negative (tardiness-reducing) ATE
    assert summary.causal_ate_setup_per_10pct < 0

    cf = engine.predict_counterfactual(
        order_surge_index=1.6,
        urgent_order_ratio=0.30,
        machine_breakdown_prob=0.06,
        baseline_setup_reduction=0.0,
        baseline_rule="FIFO",
        target_setup_reduction=0.25,
        target_rule="EDD",
    )
    assert cf["counterfactual"]["total_tardiness_hours"] < cf["baseline"]["total_tardiness_hours"]
    assert cf["attribution"]["delta_from_setup_hours"] < 0


def test_api_endpoints():
    with TestClient(app) as client:
        r_dag = client.get("/api/dag")
        assert r_dag.status_code == 200
        dag = r_dag.json()
        assert len(dag["nodes"]) == 8
        assert any(e["type"] == "selection_bias" for e in dag["edges"])

        r_sum = client.get("/api/summary")
        assert r_sum.status_code == 200
        assert "causal_summary" in r_sum.json()

        r_cf = client.post(
            "/api/counterfactual",
            json={
                "order_surge_index": 1.5,
                "urgent_order_ratio": 0.25,
                "machine_breakdown_prob": 0.05,
                "baseline_setup_reduction": 0.0,
                "baseline_rule": "FIFO",
                "target_setup_reduction": 0.20,
                "target_rule": "EDD",
                "include_ground_truth_mc": False,
            },
        )
        assert r_cf.status_code == 200
        assert "attribution" in r_cf.json()

        r_gantt = client.post(
            "/api/gantt",
            json={
                "order_surge_index": 1.5,
                "urgent_order_ratio": 0.25,
                "machine_breakdown_prob": 0.05,
                "baseline_setup_reduction": 0.0,
                "baseline_rule": "FIFO",
                "target_setup_reduction": 0.25,
                "target_rule": "EDD",
            },
        )
        assert r_gantt.status_code == 200
        g = r_gantt.json()
        assert len(g["baseline"]["bars"]) == len(g["counterfactual"]["bars"])
        assert g["counterfactual"]["total_tardiness_hours"] <= g["baseline"]["total_tardiness_hours"]


def test_dag_topology_structure():
    dag = get_causal_dag_topology()
    node_ids = {n["id"] for n in dag["nodes"]}
    assert "total_tardiness_hours" in node_ids
    assert "setup_time_reduction" in node_ids
