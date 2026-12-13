"""Unit & integration tests for Causal APS Simulator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.causal_engine import CausalAPSEngine, get_causal_dag_topology
from src.research_eval import (
    PolicyRecommendation,
    compare_ate_estimators,
    compute_cate_subgroups,
    recommend_optimal_policy,
    run_dowhy_refutation,
    run_sensitivity_analysis,
)
from src.simulator import (
    DISPATCHING_RULES,
    evaluate_cost_aware_policies_oos,
    evaluate_policies_oos,
    generate_historical_logs,
    simulate_multistage_shift,
)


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

        r_res = client.get("/api/research")
        assert r_res.status_code == 200
        res = r_res.json()
        assert {"dowhy_refutation", "ate_comparison", "cate_subgroups", "policy_uplift_oos"}.issubset(
            res.keys()
        )
        assert "sensitivity_analysis" in res
        assert "cost_aware_policy_oos" in res
        assert res["sensitivity_analysis"]["robustness_threshold"] >= 0.0
        assert len(res["sensitivity_analysis"]["grid"]) == 4
        assert "Causal-Cost-Aware Policy" in res["cost_aware_policy_oos"]["by_policy"]
        assert res["dowhy_refutation"]["all_passed"] is True
        assert len(res["dowhy_refutation"]["refutations"]) == 3
        assert len(res["ate_comparison"]["continuous_setup_per_10pct"]) >= 3
        assert len(res["cate_subgroups"]["by_order_surge_index"]) == 3
        assert res["policy_uplift_oos"]["causal_vs_baseline_saved_hours"] > 0
        assert res["policy_uplift_oos"]["causal_vs_naive_saved_hours"] > 0

        r_ms = client.post(
            "/api/multistage",
            json={
                "order_surge_index": 1.35,
                "urgent_order_ratio": 0.22,
                "machine_breakdown_prob": 0.05,
                "baseline_setup_reduction": 0.0,
                "baseline_rule": "FIFO",
                "target_setup_reduction": 0.30,
                "target_rule": "EDD",
                "m2_capacity_factor": 0.82,
            },
        )
        assert r_ms.status_code == 200
        ms = r_ms.json()
        assert ms["baseline"]["bottleneck_machine"] in ("M1", "M2")
        assert ms["counterfactual"]["bottleneck_machine"] in ("M1", "M2")

        r_rec = client.post(
            "/api/recommend",
            json={
                "order_surge_index": 1.6,
                "urgent_order_ratio": 0.30,
                "machine_breakdown_prob": 0.06,
                "baseline_setup_reduction": 0.0,
                "baseline_rule": "FIFO",
                "target_setup_reduction": 0.20,
                "target_rule": "EDD",
                "tardiness_cost_per_hour": 120.0,
                "setup_cost_per_10pct": 650.0,
                "m2_capacity_factor": 0.82,
            },
        )
        assert r_rec.status_code == 200
        rec = r_rec.json()
        assert {"best", "top_options", "setup_cate_per_10pct"}.issubset(rec.keys())
        assert rec["best"]["target_rule"] in DISPATCHING_RULES
        assert rec["best"]["net_roi"] >= 0
        assert len(rec["top_options"]) >= 1


def test_dag_topology_structure():
    dag = get_causal_dag_topology()
    node_ids = {n["id"] for n in dag["nodes"]}
    assert "total_tardiness_hours" in node_ids
    assert "setup_time_reduction" in node_ids


def test_research_eval_refuters_ate_cate_and_policy():
    df = generate_historical_logs(n_samples=2000, seed=42)
    engine = CausalAPSEngine(random_state=42)
    engine.fit(df)

    # 1. DoWhy identification + 3 refutation tests
    ref_res = run_dowhy_refutation(df, num_simulations=15, random_state=42)
    assert ref_res["treatment"] == "setup_time_reduction"
    assert ref_res["outcome"] == "total_tardiness_hours"
    assert ref_res["estimated_ate_per_10pct"] < 0
    assert ref_res["all_passed"] is True
    methods = {r["method"] for r in ref_res["refutations"]}
    assert methods == {"random_common_cause", "placebo_treatment_refuter", "data_subset_refuter"}
    for r in ref_res["refutations"]:
        assert r["passed"] is True
        assert 0.0 <= r["p_value"] <= 1.0

    # 2. Multi-estimator ATE comparison
    ate_res = compare_ate_estimators(df, random_state=42, engine=engine)
    cont_by_name = {item["estimator"]: item for item in ate_res["continuous_setup_per_10pct"]}
    assert cont_by_name["Naive OLS"]["ate"] > 0
    assert cont_by_name["Naive OLS"]["is_biased"] is True
    for est_name in ("LinearDML", "CausalForestDML"):
        row = cont_by_name[est_name]
        assert row["ate"] < 0
        assert row["ci_low"] <= row["ate"] <= row["ci_high"]
        assert row["is_biased"] is False
    edd_names = {item["estimator"] for item in ate_res["discrete_rule_edd_vs_fifo"]}
    spt_names = {item["estimator"] for item in ate_res["discrete_rule_spt_vs_fifo"]}
    assert "DRLearner" in edd_names and "CausalForestDML" in edd_names
    assert "DRLearner" in spt_names and "CausalForestDML" in spt_names

    # 3. CATE subgroup heterogeneity
    cate_res = compute_cate_subgroups(df, engine)
    surge_groups = {g["regime"]: g for g in cate_res["by_order_surge_index"]}
    urgent_groups = {g["regime"]: g for g in cate_res["by_urgent_order_ratio"]}
    assert set(surge_groups.keys()) == {"Low", "Medium", "High"}
    assert set(urgent_groups.keys()) == {"Low", "Medium", "High"}
    for g in surge_groups.values():
        assert g["n_samples"] > 0
        assert g["setup_cate_per_10pct"] < 0
    # High order surge benefits more from setup reduction than Low order surge
    assert surge_groups["High"]["setup_cate_per_10pct"] < surge_groups["Low"]["setup_cate_per_10pct"]

    # 4. Optimal policy recommendation
    rec = recommend_optimal_policy(engine, [1.6, 0.35, 0.05])
    assert isinstance(rec, PolicyRecommendation)
    assert rec.setup_reduction in (0.0, 0.10, 0.20, 0.30)
    assert rec.dispatching_rule in DISPATCHING_RULES


def test_evaluate_policies_oos_causal_beats_fifo_and_naive():
    df = generate_historical_logs(n_samples=1500, seed=42)
    engine = CausalAPSEngine(random_state=42)
    engine.fit(df)

    oos = evaluate_policies_oos(engine, n_shifts=60, seed=777, policy_fn=lambda _x: (0.10, "EDD"))
    by_policy = oos["by_policy"]
    expected_policies = {
        "Baseline (FIFO, 0%)",
        "Always-EDD (20%)",
        "Always-SPT (20%)",
        "Naive-OLS Policy",
        "Causal-CATE Policy",
        "Custom Policy",
    }
    assert expected_policies.issubset(by_policy.keys())
    assert oos["causal_vs_baseline_saved_hours"] > 0
    assert oos["causal_vs_naive_saved_hours"] > 0
    assert (
        by_policy["Causal-CATE Policy"]["mean_tardiness_hours"]
        < by_policy["Baseline (FIFO, 0%)"]["mean_tardiness_hours"]
    )
    assert (
        by_policy["Causal-CATE Policy"]["mean_tardiness_hours"]
        < by_policy["Naive-OLS Policy"]["mean_tardiness_hours"]
    )


def test_sensitivity_multistage_and_cost_aware_roi():
    df = generate_historical_logs(n_samples=2000, seed=42)
    engine = CausalAPSEngine(random_state=42)
    engine.fit(df)

    # Direction 1: Unobserved confounder sensitivity analysis
    sens = run_sensitivity_analysis(df, random_state=42)
    assert sens["baseline_ate_per_10pct"] < 0
    assert len(sens["grid"]) == 4
    assert sens["robustness_threshold"] >= 0.05
    for row in sens["grid"]:
        assert {"strength_t", "strength_y", "adjusted_ate_per_10pct", "stays_negative"}.issubset(row.keys())

    # Direction 2: Multi-stage shifting bottleneck (M1 -> M2)
    base_ms = simulate_multistage_shift(1.35, 0.22, 0.05, 0.0, "FIFO", m2_capacity_factor=0.82, seed=42)
    cf_ms = simulate_multistage_shift(1.35, 0.22, 0.05, 0.30, "EDD", m2_capacity_factor=0.82, seed=42)
    assert base_ms["bottleneck_machine"] == "M1"
    assert base_ms["bottleneck_shifted"] is False
    assert cf_ms["bottleneck_machine"] == "M2"
    assert cf_ms["bottleneck_shifted"] is True
    assert cf_ms["total_tardiness_hours"] < base_ms["total_tardiness_hours"]

    # Direction 3: Cost-aware net ROI policy evaluation
    cost_res = evaluate_cost_aware_policies_oos(engine, n_shifts=60, seed=777)
    by_pol = cost_res["by_policy"]
    assert {"Baseline (FIFO, 0%)", "Always-20% (EDD)", "Always-30% (EDD)", "Causal-Cost-Aware Policy"}.issubset(
        by_pol.keys()
    )
    assert by_pol["Causal-Cost-Aware Policy"]["mean_net_savings"] > 0
    assert (
        by_pol["Causal-Cost-Aware Policy"]["mean_net_savings"]
        > by_pol["Always-20% (EDD)"]["mean_net_savings"]
    )
