"""FastAPI Backend for Causal APS Simulator.

Exposes:
- GET /                 : Serves frontend/index.html
- GET /api/summary      : Dataset stats, Naive vs EconML ATE comparison, selection bias metrics
- GET /api/dag          : Structural Causal Model (SCM) DAG topology
- GET /api/scatter      : Sampled observational points + binned trend for bias visualization
- GET /api/research     : DoWhy refutation, sensitivity, multi-estimator ATE, CATE subgroups, OOS policy & cost-aware ROI
- POST /api/counterfactual : Real-time CATE(X) what-if counterfactual inference + optional MC check
- POST /api/multistage  : 2-stage flow-shop (M1 -> M2) shifting bottleneck comparison
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.causal_engine import CausalAPSEngine, CausalEngineSummary, get_causal_dag_topology
from src.research_eval import run_full_research_eval
from src.simulator import (
    DispatchingRule,
    evaluate_cost_aware_policies_oos,
    evaluate_policies_oos,
    generate_historical_logs,
    simulate_gantt_comparison,
    simulate_multistage_shift,
    simulate_true_counterfactual,
)

FRONTEND_PATH = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


class _AppState:
    df: pd.DataFrame | None = None
    engine: CausalAPSEngine | None = None
    summary: CausalEngineSummary | None = None
    research: dict[str, Any] | None = None


state = _AppState()


def ensure_initialized(n_samples: int = 5000) -> None:
    if state.df is None or state.engine is None or state.summary is None:
        state.df = generate_historical_logs(n_samples=n_samples, seed=42)
        state.engine = CausalAPSEngine(random_state=42)
        state.summary = state.engine.fit(state.df)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_initialized(5000)
    yield


app = FastAPI(
    title="Causal APS — Production Scheduling Counterfactual Sandbox",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CounterfactualRequest(BaseModel):
    order_surge_index: float = Field(1.4, ge=0.5, le=2.0)
    urgent_order_ratio: float = Field(0.25, ge=0.05, le=0.40)
    machine_breakdown_prob: float = Field(0.06, ge=0.01, le=0.15)
    baseline_setup_reduction: float = Field(0.0, ge=0.0, le=0.30)
    baseline_rule: DispatchingRule = "FIFO"
    target_setup_reduction: float = Field(0.20, ge=0.0, le=0.30)
    target_rule: DispatchingRule = "EDD"
    include_ground_truth_mc: bool = True
    tardiness_cost_per_hour: float = Field(120.0, ge=0.0, le=5000.0)
    setup_cost_per_10pct: float = Field(650.0, ge=0.0, le=20000.0)
    m2_capacity_factor: float = Field(0.82, ge=0.40, le=1.20)


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_PATH)


@app.get("/api/summary")
def get_summary() -> dict[str, Any]:
    ensure_initialized(5000)
    assert state.df is not None and state.summary is not None
    df = state.df
    rule_counts = df["dispatching_rule"].value_counts().to_dict()
    rule_means = df.groupby("dispatching_rule")["total_tardiness_hours"].mean().round(2).to_dict()
    return {
        "causal_summary": asdict(state.summary),
        "dataset_stats": {
            "n_samples": len(df),
            "avg_tardiness_hours": round(float(df["total_tardiness_hours"].mean()), 2),
            "avg_utilization": round(float(df["bottleneck_utilization"].mean()), 4),
            "avg_queue_wait_time": round(float(df["avg_queue_wait_time"].mean()), 2),
            "rule_counts": rule_counts,
            "naive_rule_mean_tardiness": rule_means,
        },
    }


@app.get("/api/dag")
def get_dag() -> dict[str, Any]:
    return get_causal_dag_topology()


@app.get("/api/scatter")
def get_scatter() -> dict[str, Any]:
    ensure_initialized(5000)
    assert state.df is not None
    df = state.df
    sample = df.sample(n=min(350, len(df)), random_state=42)
    points = [
        {
            "setup_pct": round(float(r.setup_time_reduction) * 100, 1),
            "tardiness": round(float(r.total_tardiness_hours), 2),
            "surge": round(float(r.order_surge_index), 2),
            "rule": r.dispatching_rule,
        }
        for r in sample.itertuples()
    ]

    # Binned naive mean curve across setup reduction bins
    bins = np.linspace(0.0, 0.30, 7)
    df_tmp = df.copy()
    df_tmp["bin"] = pd.cut(df_tmp["setup_time_reduction"], bins=bins, include_lowest=True)
    grouped = df_tmp.groupby("bin", observed=False)["total_tardiness_hours"].mean()
    naive_curve = [
        {"setup_pct": round((b.left + b.right) / 2 * 100, 1), "avg_tardiness": round(float(v), 2)}
        for b, v in grouped.items()
        if not np.isnan(v)
    ]

    return {"points": points, "naive_curve": naive_curve}


@app.get("/api/research")
def get_research() -> dict[str, Any]:
    ensure_initialized(5000)
    assert state.df is not None and state.engine is not None
    if state.research is None:
        eval_res = run_full_research_eval(
            state.df,
            engine=state.engine,
            num_simulations=25,
            random_state=42,
        )
        oos_res = evaluate_policies_oos(state.engine, n_shifts=150, seed=777)
        cost_aware_res = evaluate_cost_aware_policies_oos(state.engine, n_shifts=150, seed=777)
        state.research = {
            **eval_res,
            "policy_uplift_oos": oos_res,
            "cost_aware_policy_oos": cost_aware_res,
        }
    return state.research


@app.post("/api/counterfactual")
def run_counterfactual(req: CounterfactualRequest) -> dict[str, Any]:
    ensure_initialized(5000)
    assert state.engine is not None
    result = state.engine.predict_counterfactual(
        order_surge_index=req.order_surge_index,
        urgent_order_ratio=req.urgent_order_ratio,
        machine_breakdown_prob=req.machine_breakdown_prob,
        baseline_setup_reduction=req.baseline_setup_reduction,
        baseline_rule=req.baseline_rule,
        target_setup_reduction=req.target_setup_reduction,
        target_rule=req.target_rule,
    )
    if req.include_ground_truth_mc:
        result["ground_truth_mc"] = {
            "baseline": simulate_true_counterfactual(
                req.order_surge_index,
                req.urgent_order_ratio,
                req.machine_breakdown_prob,
                req.baseline_setup_reduction,
                req.baseline_rule,
                n_mc=10,
            ),
            "counterfactual": simulate_true_counterfactual(
                req.order_surge_index,
                req.urgent_order_ratio,
                req.machine_breakdown_prob,
                req.target_setup_reduction,
                req.target_rule,
                n_mc=10,
            ),
        }
    return result


@app.post("/api/gantt")
def run_gantt_comparison(req: CounterfactualRequest) -> dict[str, Any]:
    return simulate_gantt_comparison(
        order_surge_index=req.order_surge_index,
        urgent_order_ratio=req.urgent_order_ratio,
        machine_breakdown_prob=req.machine_breakdown_prob,
        baseline_setup_reduction=req.baseline_setup_reduction,
        baseline_rule=req.baseline_rule,
        target_setup_reduction=req.target_setup_reduction,
        target_rule=req.target_rule,
    )


@app.post("/api/multistage")
def run_multistage(req: CounterfactualRequest) -> dict[str, Any]:
    return {
        "baseline": simulate_multistage_shift(
            order_surge_index=req.order_surge_index,
            urgent_order_ratio=req.urgent_order_ratio,
            machine_breakdown_prob=req.machine_breakdown_prob,
            setup_time_reduction=req.baseline_setup_reduction,
            dispatching_rule=req.baseline_rule,
            m2_capacity_factor=req.m2_capacity_factor,
        ),
        "counterfactual": simulate_multistage_shift(
            order_surge_index=req.order_surge_index,
            urgent_order_ratio=req.urgent_order_ratio,
            machine_breakdown_prob=req.machine_breakdown_prob,
            setup_time_reduction=req.target_setup_reduction,
            dispatching_rule=req.target_rule,
            m2_capacity_factor=req.m2_capacity_factor,
        ),
    }


@app.post("/api/recommend")
def recommend_policy(req: CounterfactualRequest) -> dict[str, Any]:
    """Cost-aware grid search over (setup_reduction, rule) using CATE(X) for the given shift state."""
    ensure_initialized(5000)
    assert state.engine is not None
    eng = state.engine
    x = np.array([[req.order_surge_index, req.urgent_order_ratio, req.machine_breakdown_prob]])
    setup_cate = float(np.asarray(eng.setup_dml.effect(x, T0=0.0, T1=1.0)).ravel()[0])
    rule_eff = {
        "FIFO": 0.0,
        "EDD": float(np.asarray(eng.rule_dml.effect(x, T0=0, T1=1)).ravel()[0]),
        "SPT": float(np.asarray(eng.rule_dml.effect(x, T0=0, T1=2)).ravel()[0]),
    }
    base_s, base_r = req.baseline_setup_reduction, req.baseline_rule
    options: list[dict[str, Any]] = []
    for s in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        for r in ("FIFO", "EDD", "SPT"):
            hours_saved = -(setup_cate * (s - base_s) + (rule_eff[r] - rule_eff[base_rule_key(base_r)]))
            cost = (s - base_s) / 0.10 * req.setup_cost_per_10pct
            options.append(
                {
                    "target_setup_reduction": s,
                    "target_rule": r,
                    "expected_hours_saved": round(hours_saved, 2),
                    "setup_cost": round(cost, 2),
                    "net_roi": round(hours_saved * req.tardiness_cost_per_hour - cost, 2),
                }
            )
    options.sort(key=lambda o: o["net_roi"], reverse=True)
    return {"best": options[0], "top_options": options[:5], "setup_cate_per_10pct": round(setup_cate * 0.10, 2)}


def base_rule_key(rule: str) -> str:
    return rule if rule in ("FIFO", "EDD", "SPT") else "FIFO"
