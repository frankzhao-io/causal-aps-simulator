"""Causal Inference Engine for Causal APS Simulator.

Uses EconML (CausalForestDML) to strip away confounding selection bias from
historical Job-Shop logs, recovering ATE, CATE(X), and counterfactual what-if
predictions for both continuous (setup_time_reduction) and discrete
(dispatching_rule) interventions. Also builds the explicit DoWhy Causal DAG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.simulator import DISPATCHING_RULES, DispatchingRule

CONFOUNDER_COLS = [
    "order_surge_index",
    "urgent_order_ratio",
    "machine_breakdown_prob",
]
RULE_TO_INT: dict[DispatchingRule, int] = {"FIFO": 0, "EDD": 1, "SPT": 2}


def get_causal_dag_topology() -> dict[str, Any]:
    """Return the Structural Causal Model (SCM) DAG nodes and directed edges."""
    nodes = [
        {"id": "order_surge_index", "label": "Order Surge Index", "group": "confounder"},
        {"id": "urgent_order_ratio", "label": "Urgent Order Ratio", "group": "confounder"},
        {"id": "machine_breakdown_prob", "label": "Breakdown Prob", "group": "confounder"},
        {"id": "setup_time_reduction", "label": "Setup Reduction (T1)", "group": "treatment"},
        {"id": "dispatching_rule", "label": "Dispatching Rule (T2)", "group": "treatment"},
        {"id": "bottleneck_utilization", "label": "Bottleneck Utilization (M1)", "group": "mediator"},
        {"id": "avg_queue_wait_time", "label": "Avg Queue Wait (M2)", "group": "mediator"},
        {"id": "total_tardiness_hours", "label": "Total Tardiness (Y)", "group": "outcome"},
    ]
    edges = [
        # Selection bias: Confounders -> Treatments
        {"source": "order_surge_index", "target": "setup_time_reduction", "type": "selection_bias"},
        {"source": "urgent_order_ratio", "target": "setup_time_reduction", "type": "selection_bias"},
        {"source": "machine_breakdown_prob", "target": "setup_time_reduction", "type": "selection_bias"},
        {"source": "order_surge_index", "target": "dispatching_rule", "type": "selection_bias"},
        {"source": "urgent_order_ratio", "target": "dispatching_rule", "type": "selection_bias"},
        # Confounders -> Mediators & Outcome
        {"source": "order_surge_index", "target": "bottleneck_utilization", "type": "causal"},
        {"source": "machine_breakdown_prob", "target": "bottleneck_utilization", "type": "causal"},
        {"source": "urgent_order_ratio", "target": "avg_queue_wait_time", "type": "causal"},
        {"source": "urgent_order_ratio", "target": "total_tardiness_hours", "type": "causal"},
        # Treatments -> Mediators
        {"source": "setup_time_reduction", "target": "bottleneck_utilization", "type": "intervention"},
        {"source": "setup_time_reduction", "target": "avg_queue_wait_time", "type": "intervention"},
        {"source": "dispatching_rule", "target": "avg_queue_wait_time", "type": "intervention"},
        {"source": "dispatching_rule", "target": "total_tardiness_hours", "type": "intervention"},
        # Mediators -> Outcome
        {"source": "bottleneck_utilization", "target": "avg_queue_wait_time", "type": "causal"},
        {"source": "bottleneck_utilization", "target": "total_tardiness_hours", "type": "causal"},
        {"source": "avg_queue_wait_time", "target": "total_tardiness_hours", "type": "causal"},
    ]
    return {"nodes": nodes, "edges": edges}


@dataclass
class CausalEngineSummary:
    n_samples: int
    naive_setup_slope_per_10pct: float
    causal_ate_setup_per_10pct: float
    causal_ate_setup_ci_low: float
    causal_ate_setup_ci_high: float
    naive_edd_diff: float
    naive_spt_diff: float
    causal_ate_edd_vs_fifo: float
    causal_ate_spt_vs_fifo: float
    selection_bias_corr_surge_setup: float


class CausalAPSEngine:
    """Fits EconML CausalForestDML models and naive baselines on Job-Shop logs."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.setup_dml: CausalForestDML | None = None
        self.rule_dml: CausalForestDML | None = None
        self.outcome_rf: RandomForestRegressor | None = None
        self.util_rf: RandomForestRegressor | None = None
        self.wait_rf: RandomForestRegressor | None = None
        self.naive_setup_reg: LinearRegression | None = None
        self.summary: CausalEngineSummary | None = None

    def fit(self, df: pd.DataFrame) -> CausalEngineSummary:
        X = df[CONFOUNDER_COLS].to_numpy(dtype=float)
        T_setup = df["setup_time_reduction"].to_numpy(dtype=float)
        T_rule = df["dispatching_rule"].map(RULE_TO_INT).to_numpy(dtype=int)
        Y = df["total_tardiness_hours"].to_numpy(dtype=float)

        # 1. Naive unadjusted regression (demonstrates Selection Bias!)
        rule_dummies = pd.get_dummies(df["dispatching_rule"], dtype=float)
        X_naive = np.column_stack(
            [
                T_setup,
                rule_dummies.get("EDD", pd.Series(0.0, index=df.index)).to_numpy(),
                rule_dummies.get("SPT", pd.Series(0.0, index=df.index)).to_numpy(),
            ]
        )
        self.naive_setup_reg = LinearRegression().fit(X_naive, Y)
        naive_setup_slope = float(self.naive_setup_reg.coef_[0])
        naive_edd_diff = float(self.naive_setup_reg.coef_[1])
        naive_spt_diff = float(self.naive_setup_reg.coef_[2])

        # 2. EconML CausalForestDML for continuous treatment (setup_time_reduction)
        # Include rule dummies in W so setup effect is isolated cleanly
        W_setup = np.column_stack(
            [
                X,
                rule_dummies.get("EDD", pd.Series(0.0, index=df.index)).to_numpy(),
                rule_dummies.get("SPT", pd.Series(0.0, index=df.index)).to_numpy(),
            ]
        )
        self.setup_dml = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=80, max_depth=8, random_state=self.random_state, n_jobs=-1),
            model_t=RandomForestRegressor(n_estimators=80, max_depth=8, random_state=self.random_state, n_jobs=-1),
            n_estimators=120,
            min_samples_leaf=15,
            max_depth=8,
            cv=3,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.setup_dml.fit(Y=Y, T=T_setup, X=X, W=W_setup)

        ate_setup_raw = float(self.setup_dml.ate(X))
        ate_ci_low, ate_ci_high = self.setup_dml.ate_interval(X, alpha=0.05)

        # 3. EconML CausalForestDML for discrete treatment (dispatching_rule: 0=FIFO, 1=EDD, 2=SPT)
        W_rule = np.column_stack([X, T_setup])
        self.rule_dml = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=80, max_depth=8, random_state=self.random_state, n_jobs=-1),
            model_t=RandomForestClassifier(n_estimators=80, max_depth=8, random_state=self.random_state, n_jobs=-1),
            discrete_treatment=True,
            n_estimators=120,
            min_samples_leaf=15,
            max_depth=8,
            cv=3,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.rule_dml.fit(Y=Y, T=T_rule, X=X, W=W_rule)

        cate_edd = self.rule_dml.effect(X, T0=0, T1=1)
        cate_spt = self.rule_dml.effect(X, T0=0, T1=2)

        # 4. Outcome & Mediator estimators for baseline & mediator projections
        X_full = np.column_stack([X, T_setup, T_rule])
        self.outcome_rf = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=self.random_state, n_jobs=-1).fit(X_full, Y)
        self.util_rf = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=-1).fit(
            X_full, df["bottleneck_utilization"].to_numpy(dtype=float)
        )
        self.wait_rf = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=-1).fit(
            X_full, df["avg_queue_wait_time"].to_numpy(dtype=float)
        )

        corr_surge_setup = float(df["order_surge_index"].corr(df["setup_time_reduction"]))

        self.summary = CausalEngineSummary(
            n_samples=len(df),
            naive_setup_slope_per_10pct=round(naive_setup_slope * 0.10, 2),
            causal_ate_setup_per_10pct=round(ate_setup_raw * 0.10, 2),
            causal_ate_setup_ci_low=round(float(ate_ci_low) * 0.10, 2),
            causal_ate_setup_ci_high=round(float(ate_ci_high) * 0.10, 2),
            naive_edd_diff=round(naive_edd_diff, 2),
            naive_spt_diff=round(naive_spt_diff, 2),
            causal_ate_edd_vs_fifo=round(float(np.mean(cate_edd)), 2),
            causal_ate_spt_vs_fifo=round(float(np.mean(cate_spt)), 2),
            selection_bias_corr_surge_setup=round(corr_surge_setup, 3),
        )
        return self.summary

    def predict_counterfactual(
        self,
        order_surge_index: float,
        urgent_order_ratio: float,
        machine_breakdown_prob: float,
        baseline_setup_reduction: float = 0.0,
        baseline_rule: DispatchingRule = "FIFO",
        target_setup_reduction: float = 0.20,
        target_rule: DispatchingRule = "EDD",
    ) -> dict[str, Any]:
        """Compute factual baseline vs counterfactual do(T=target) using CATE(X)."""
        if self.setup_dml is None or self.rule_dml is None or self.outcome_rf is None:
            raise RuntimeError("CausalAPSEngine must be fitted before calling predict_counterfactual().")

        x_vec = np.array([[order_surge_index, urgent_order_ratio, machine_breakdown_prob]], dtype=float)
        base_rule_int = RULE_TO_INT[baseline_rule]
        target_rule_int = RULE_TO_INT[target_rule]

        # Baseline predicted outcome & mediators
        x_base = np.array([[order_surge_index, urgent_order_ratio, machine_breakdown_prob, baseline_setup_reduction, base_rule_int]])
        x_target = np.array([[order_surge_index, urgent_order_ratio, machine_breakdown_prob, target_setup_reduction, target_rule_int]])

        base_tardiness = float(self.outcome_rf.predict(x_base)[0])
        base_util = float(self.util_rf.predict(x_base)[0])
        base_wait = float(self.wait_rf.predict(x_base)[0])

        target_util = float(self.util_rf.predict(x_target)[0])
        target_wait = float(self.wait_rf.predict(x_target)[0])

        # CATE for continuous setup_time_reduction
        setup_slope_cate = float(self.setup_dml.effect(x_vec, T0=0.0, T1=1.0)[0])
        setup_ci_low, setup_ci_high = self.setup_dml.effect_interval(x_vec, T0=0.0, T1=1.0, alpha=0.05)
        delta_setup_pct = target_setup_reduction - baseline_setup_reduction
        delta_setup_hours = setup_slope_cate * delta_setup_pct

        # CATE for discrete dispatching rule
        if base_rule_int == target_rule_int:
            delta_rule_hours = 0.0
        else:
            delta_rule_hours = float(self.rule_dml.effect(x_vec, T0=base_rule_int, T1=target_rule_int)[0])

        total_causal_delta = delta_setup_hours + delta_rule_hours
        cf_tardiness = max(0.0, base_tardiness + total_causal_delta)

        # Naive prediction delta (for side-by-side bias contrast)
        naive_slope = float(self.naive_setup_reg.coef_[0])
        naive_delta = naive_slope * delta_setup_pct
        naive_cf_tardiness = max(0.0, base_tardiness + naive_delta)

        return {
            "baseline": {
                "setup_time_reduction": baseline_setup_reduction,
                "dispatching_rule": baseline_rule,
                "total_tardiness_hours": round(base_tardiness, 2),
                "bottleneck_utilization": round(base_util, 4),
                "avg_queue_wait_time": round(base_wait, 2),
            },
            "counterfactual": {
                "setup_time_reduction": target_setup_reduction,
                "dispatching_rule": target_rule,
                "total_tardiness_hours": round(cf_tardiness, 2),
                "bottleneck_utilization": round(target_util, 4),
                "avg_queue_wait_time": round(target_wait, 2),
            },
            "attribution": {
                "setup_cate_per_10pct": round(setup_slope_cate * 0.10, 2),
                "setup_cate_ci_low_10pct": round(float(setup_ci_low[0]) * 0.10, 2),
                "setup_cate_ci_high_10pct": round(float(setup_ci_high[0]) * 0.10, 2),
                "delta_from_setup_hours": round(delta_setup_hours, 2),
                "delta_from_rule_hours": round(delta_rule_hours, 2),
                "total_causal_delta_hours": round(total_causal_delta, 2),
                "naive_predicted_tardiness": round(naive_cf_tardiness, 2),
                "naive_delta_hours": round(naive_delta, 2),
            },
        }
