"""Research-grade Causal Validation, Multi-Estimator Benchmarking & Policy Optimization.

Provides:
1. DoWhy CausalModel identification & 3 refutation tests
   (random_common_cause, placebo_treatment_refuter, data_subset_refuter).
2. Multi-estimator ATE comparison (Naive OLS, LinearDML, CausalForestDML, DRLearner)
   with 95% confidence intervals.
3. Heterogeneous Treatment Effect (CATE) subgroup breakdown by order_surge_index
   terciles and urgent_order_ratio regimes.
4. Optimal counterfactual policy recommendation: recommend_optimal_policy(engine, x).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import CausalModel
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import RidgeCV

from src.causal_engine import CONFOUNDER_COLS, RULE_TO_INT, CausalAPSEngine
from src.simulator import DISPATCHING_RULES, DispatchingRule

# Compatibility shim: NetworkX >= 3.4 removed nx.algorithms.d_separated in favor of
# nx.algorithms.d_separation.is_d_separator, which dowhy <= 0.12 still references.
if not hasattr(nx.algorithms, "d_separated") and hasattr(nx.algorithms, "d_separation"):
    nx.algorithms.d_separated = nx.algorithms.d_separation.is_d_separator


class PolicyRecommendation(NamedTuple):
    """Recommended (setup_reduction, dispatching_rule) minimizing net tardiness."""

    setup_reduction: float
    dispatching_rule: DispatchingRule


def _ols_with_ci(X: np.ndarray, y: np.ndarray, coef_indices: list[int], alpha: float = 0.05) -> list[tuple[float, float, float]]:
    """Fit OLS with intercept and return (coef, ci_low, ci_high) for requested feature indices."""
    n = X.shape[0]
    X_design = np.column_stack([np.ones(n, dtype=float), X])
    p = X_design.shape[1]
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    residuals = y - X_design @ beta
    s2 = float(np.sum(residuals ** 2) / max(1, n - p))
    cov = s2 * np.linalg.pinv(X_design.T @ X_design)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, n - p)))

    results: list[tuple[float, float, float]] = []
    for idx in coef_indices:
        j = idx + 1  # offset by intercept column
        est = float(beta[j])
        half_w = t_crit * float(se[j])
        results.append((est, est - half_w, est + half_w))
    return results


def run_dowhy_refutation(
    df: pd.DataFrame,
    num_simulations: int = 25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Identify and refute setup_time_reduction -> total_tardiness_hours via DoWhy."""
    model = CausalModel(
        data=df,
        treatment="setup_time_reduction",
        outcome="total_tardiness_hours",
        common_causes=list(CONFOUNDER_COLS),
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.econml.dml.LinearDML",
        method_params={
            "init_params": {
                "model_y": RidgeCV(),
                "model_t": RidgeCV(),
                "discrete_treatment": False,
                "random_state": random_state,
            },
            "fit_params": {},
        },
    )

    refuter_specs = [
        ("random_common_cause", "Random Common Cause", {"num_simulations": num_simulations}),
        (
            "placebo_treatment_refuter",
            "Placebo Treatment (Permute)",
            {"num_simulations": num_simulations, "placebo_type": "permute"},
        ),
        ("data_subset_refuter", "Data Subset (80% Subsample)", {"num_simulations": num_simulations}),
    ]

    refutations: list[dict[str, Any]] = []
    for method_name, label, kwargs in refuter_specs:
        ref = model.refute_estimate(identified_estimand, estimate, method_name=method_name, **kwargs)
        res_dict = getattr(ref, "refutation_result", None) or {}
        p_val = float(res_dict.get("p_value", 1.0))
        is_sig = bool(res_dict.get("is_statistically_significant", False))
        # In DoWhy:
        # - random_common_cause & data_subset_refuter test H0: new_effect == estimated_effect (pass if NOT significant).
        # - placebo_treatment_refuter tests H0: new_effect == 0 (pass if NOT significant).
        passed = not is_sig
        refutations.append(
            {
                "method": method_name,
                "label": label,
                "estimated_effect_per_10pct": round(float(ref.estimated_effect) * 0.10, 2),
                "new_effect_per_10pct": round(float(ref.new_effect) * 0.10, 2),
                "p_value": round(p_val, 4),
                "passed": passed,
            }
        )

    return {
        "treatment": "setup_time_reduction",
        "outcome": "total_tardiness_hours",
        "confounders": list(CONFOUNDER_COLS),
        "estimand_type": str(getattr(identified_estimand, "estimand_type", "nonparametric-ate")),
        "estimated_ate_raw": round(float(estimate.value), 3),
        "estimated_ate_per_10pct": round(float(estimate.value) * 0.10, 2),
        "refutations": refutations,
        "all_passed": all(r["passed"] for r in refutations),
    }


def compare_ate_estimators(
    df: pd.DataFrame,
    random_state: int = 42,
    engine: CausalAPSEngine | None = None,
) -> dict[str, Any]:
    """Compare Naive OLS, LinearDML, CausalForestDML, and DRLearner ATEs with 95% CIs."""
    X = df[CONFOUNDER_COLS].to_numpy(dtype=float)
    T_setup = df["setup_time_reduction"].to_numpy(dtype=float)
    T_rule = df["dispatching_rule"].map(RULE_TO_INT).to_numpy(dtype=int)
    Y = df["total_tardiness_hours"].to_numpy(dtype=float)

    rule_dummies = pd.get_dummies(df["dispatching_rule"], dtype=float)
    edd_col = rule_dummies.get("EDD", pd.Series(0.0, index=df.index)).to_numpy()
    spt_col = rule_dummies.get("SPT", pd.Series(0.0, index=df.index)).to_numpy()

    # 1. Naive OLS (unadjusted for confounders -> selection bias!)
    X_naive = np.column_stack([T_setup, edd_col, spt_col])
    (naive_setup, naive_setup_lo, naive_setup_hi), (naive_edd, naive_edd_lo, naive_edd_hi), (naive_spt, naive_spt_lo, naive_spt_hi) = _ols_with_ci(
        X_naive, Y, coef_indices=[0, 1, 2]
    )

    # 2. LinearDML for continuous setup_time_reduction
    W_setup = np.column_stack([X, edd_col, spt_col])
    linear_dml = LinearDML(
        model_y=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
        model_t=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
        cv=3,
        random_state=random_state,
    )
    linear_dml.fit(Y=Y, T=T_setup, X=X, W=W_setup)
    ldml_ate = float(linear_dml.ate(X))
    ldml_lo, ldml_hi = linear_dml.ate_interval(X, alpha=0.05)

    # 3. CausalForestDML (reuse fitted engine if available)
    if engine is not None and engine.setup_dml is not None and engine.rule_dml is not None:
        setup_cf = engine.setup_dml
        rule_cf = engine.rule_dml
    else:
        setup_cf = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
            model_t=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
            n_estimators=100,
            min_samples_leaf=15,
            max_depth=8,
            cv=3,
            random_state=random_state,
            n_jobs=-1,
        )
        setup_cf.fit(Y=Y, T=T_setup, X=X, W=W_setup)

        W_rule = np.column_stack([X, T_setup])
        rule_cf = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
            model_t=RandomForestClassifier(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
            discrete_treatment=True,
            n_estimators=100,
            min_samples_leaf=15,
            max_depth=8,
            cv=3,
            random_state=random_state,
            n_jobs=-1,
        )
        rule_cf.fit(Y=Y, T=T_rule, X=X, W=W_rule)

    cf_setup_ate = float(setup_cf.ate(X))
    cf_setup_lo, cf_setup_hi = setup_cf.ate_interval(X, alpha=0.05)

    cf_edd_ate = float(rule_cf.ate(X, T0=0, T1=1))
    cf_edd_lo, cf_edd_hi = rule_cf.ate_interval(X, T0=0, T1=1, alpha=0.05)

    cf_spt_ate = float(rule_cf.ate(X, T0=0, T1=2))
    cf_spt_lo, cf_spt_hi = rule_cf.ate_interval(X, T0=0, T1=2, alpha=0.05)

    # 4. DRLearner for discrete dispatching_rule
    W_rule = np.column_stack([X, T_setup])
    dr_learner = DRLearner(
        model_propensity=RandomForestClassifier(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
        model_regression=RandomForestRegressor(n_estimators=60, max_depth=8, random_state=random_state, n_jobs=-1),
        cv=3,
        random_state=random_state,
    )
    dr_learner.fit(Y=Y, T=T_rule, X=X, W=W_rule)

    dr_edd_ate = float(dr_learner.ate(X, T0=0, T1=1))
    dr_edd_lo, dr_edd_hi = dr_learner.ate_interval(X, T0=0, T1=1, alpha=0.05)

    dr_spt_ate = float(dr_learner.ate(X, T0=0, T1=2))
    dr_spt_lo, dr_spt_hi = dr_learner.ate_interval(X, T0=0, T1=2, alpha=0.05)

    return {
        "continuous_setup_per_10pct": [
            {
                "estimator": "Naive OLS",
                "ate": round(naive_setup * 0.10, 2),
                "ci_low": round(naive_setup_lo * 0.10, 2),
                "ci_high": round(naive_setup_hi * 0.10, 2),
                "is_biased": True,
            },
            {
                "estimator": "LinearDML",
                "ate": round(ldml_ate * 0.10, 2),
                "ci_low": round(float(ldml_lo) * 0.10, 2),
                "ci_high": round(float(ldml_hi) * 0.10, 2),
                "is_biased": False,
            },
            {
                "estimator": "CausalForestDML",
                "ate": round(cf_setup_ate * 0.10, 2),
                "ci_low": round(float(cf_setup_lo) * 0.10, 2),
                "ci_high": round(float(cf_setup_hi) * 0.10, 2),
                "is_biased": False,
            },
        ],
        "discrete_rule_edd_vs_fifo": [
            {
                "estimator": "Naive OLS",
                "ate": round(naive_edd, 2),
                "ci_low": round(naive_edd_lo, 2),
                "ci_high": round(naive_edd_hi, 2),
                "is_biased": True,
            },
            {
                "estimator": "CausalForestDML",
                "ate": round(cf_edd_ate, 2),
                "ci_low": round(float(cf_edd_lo), 2),
                "ci_high": round(float(cf_edd_hi), 2),
                "is_biased": False,
            },
            {
                "estimator": "DRLearner",
                "ate": round(dr_edd_ate, 2),
                "ci_low": round(float(dr_edd_lo), 2),
                "ci_high": round(float(dr_edd_hi), 2),
                "is_biased": False,
            },
        ],
        "discrete_rule_spt_vs_fifo": [
            {
                "estimator": "Naive OLS",
                "ate": round(naive_spt, 2),
                "ci_low": round(naive_spt_lo, 2),
                "ci_high": round(naive_spt_hi, 2),
                "is_biased": True,
            },
            {
                "estimator": "CausalForestDML",
                "ate": round(cf_spt_ate, 2),
                "ci_low": round(float(cf_spt_lo), 2),
                "ci_high": round(float(cf_spt_hi), 2),
                "is_biased": False,
            },
            {
                "estimator": "DRLearner",
                "ate": round(dr_spt_ate, 2),
                "ci_low": round(float(dr_spt_lo), 2),
                "ci_high": round(float(dr_spt_hi), 2),
                "is_biased": False,
            },
        ],
    }


def _summarize_subgroups(
    df: pd.DataFrame,
    col: str,
    setup_cate_10pct: np.ndarray,
    edd_cate: np.ndarray,
    spt_cate: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute subgroup CATE means and 95% CIs across terciles of `col`."""
    bins = pd.qcut(df[col], q=3, labels=["Low", "Medium", "High"], duplicates="drop")
    rows: list[dict[str, Any]] = []
    for label in ["Low", "Medium", "High"]:
        mask = (bins == label).to_numpy()
        n = int(np.sum(mask))
        if n == 0:
            continue
        vals_setup = setup_cate_10pct[mask]
        mean_setup = float(np.mean(vals_setup))
        sem_setup = float(np.std(vals_setup, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append(
            {
                "regime": label,
                "n_samples": n,
                "range_min": round(float(df.loc[mask, col].min()), 3),
                "range_max": round(float(df.loc[mask, col].max()), 3),
                "setup_cate_per_10pct": round(mean_setup, 2),
                "setup_ci_low": round(mean_setup - 1.96 * sem_setup, 2),
                "setup_ci_high": round(mean_setup + 1.96 * sem_setup, 2),
                "edd_cate_vs_fifo": round(float(np.mean(edd_cate[mask])), 2),
                "spt_cate_vs_fifo": round(float(np.mean(spt_cate[mask])), 2),
            }
        )
    return rows


def compute_cate_subgroups(df: pd.DataFrame, engine: CausalAPSEngine) -> dict[str, Any]:
    """Compute CATE heterogeneity by order_surge_index terciles and urgent_order_ratio regimes."""
    if engine.setup_dml is None or engine.rule_dml is None:
        raise RuntimeError("CausalAPSEngine must be fitted before calling compute_cate_subgroups().")

    X = df[CONFOUNDER_COLS].to_numpy(dtype=float)
    setup_cate_10pct = engine.setup_dml.effect(X, T0=0.0, T1=1.0) * 0.10
    edd_cate = engine.rule_dml.effect(X, T0=0, T1=1)
    spt_cate = engine.rule_dml.effect(X, T0=0, T1=2)

    return {
        "by_order_surge_index": _summarize_subgroups(
            df, "order_surge_index", setup_cate_10pct, edd_cate, spt_cate
        ),
        "by_urgent_order_ratio": _summarize_subgroups(
            df, "urgent_order_ratio", setup_cate_10pct, edd_cate, spt_cate
        ),
    }


def _extract_confounder_vector(x: Any) -> np.ndarray:
    """Normalize ShiftConfounders, dict, or sequence into a (1, 3) float ndarray."""
    if isinstance(x, dict):
        vals = [float(x[c]) for c in CONFOUNDER_COLS]
    elif hasattr(x, "order_surge_index") and hasattr(x, "urgent_order_ratio") and hasattr(x, "machine_breakdown_prob"):
        vals = [float(x.order_surge_index), float(x.urgent_order_ratio), float(x.machine_breakdown_prob)]
    else:
        arr = np.asarray(x, dtype=float).ravel()
        if arr.shape[0] != len(CONFOUNDER_COLS):
            raise ValueError(f"Expected {len(CONFOUNDER_COLS)} confounder features, got {arr.shape[0]}.")
        vals = arr.tolist()
    return np.array([vals], dtype=float)


def recommend_optimal_policy(
    engine: CausalAPSEngine,
    x: Any,
    setup_candidates: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30),
) -> PolicyRecommendation:
    """Pick optimal (setup_reduction, dispatching_rule) minimizing expected net tardiness."""
    if engine.setup_dml is None or engine.rule_dml is None:
        raise RuntimeError("CausalAPSEngine must be fitted before calling recommend_optimal_policy().")

    x_vec = _extract_confounder_vector(x)
    setup_slope = float(engine.setup_dml.effect(x_vec, T0=0.0, T1=1.0)[0])
    best_setup = max(setup_candidates) if setup_slope < 0.0 else min(setup_candidates)

    rule_effects: dict[DispatchingRule, float] = {
        "FIFO": 0.0,
        "EDD": float(engine.rule_dml.effect(x_vec, T0=0, T1=1)[0]),
        "SPT": float(engine.rule_dml.effect(x_vec, T0=0, T1=2)[0]),
    }
    best_rule: DispatchingRule = min(DISPATCHING_RULES, key=lambda r: rule_effects[r])
    return PolicyRecommendation(setup_reduction=float(best_setup), dispatching_rule=best_rule)


def run_sensitivity_analysis(
    df: pd.DataFrame,
    strength_grid: tuple[tuple[float, float], ...] = (
        (0.05, 0.05),
        (0.15, 0.15),
        (0.30, 0.30),
        (0.50, 0.50),
    ),
    random_state: int = 42,
) -> dict[str, Any]:
    """Run DoWhy unobserved common-cause sensitivity analysis across a confounding grid."""
    model = CausalModel(
        data=df,
        treatment="setup_time_reduction",
        outcome="total_tardiness_hours",
        common_causes=list(CONFOUNDER_COLS),
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.econml.dml.LinearDML",
        method_params={
            "init_params": {
                "model_y": RidgeCV(),
                "model_t": RidgeCV(),
                "discrete_treatment": False,
                "random_state": random_state,
            },
            "fit_params": {},
        },
    )
    baseline_ate_per_10pct = round(float(estimate.value) * 0.10, 2)

    grid_results: list[dict[str, Any]] = []
    robustness_threshold = 0.0
    still_robust = True
    for idx, (strength_t, strength_y) in enumerate(strength_grid):
        np.random.seed(random_state + idx)
        ref = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="linear",
            confounders_effect_on_outcome="linear",
            effect_strength_on_treatment=float(strength_t),
            effect_strength_on_outcome=float(strength_y),
        )
        adj_ate_10pct = round(float(ref.new_effect) * 0.10, 2)
        stays_negative = adj_ate_10pct < 0.0
        if still_robust and stays_negative:
            robustness_threshold = float(min(strength_t, strength_y))
        else:
            still_robust = False
        grid_results.append(
            {
                "strength_t": float(strength_t),
                "strength_y": float(strength_y),
                "adjusted_ate_per_10pct": adj_ate_10pct,
                "stays_negative": stays_negative,
            }
        )

    return {
        "baseline_ate_per_10pct": baseline_ate_per_10pct,
        "grid": grid_results,
        "robustness_threshold": robustness_threshold,
    }


def run_full_research_eval(
    df: pd.DataFrame,
    engine: CausalAPSEngine | None = None,
    num_simulations: int = 25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run DoWhy refutation, sensitivity analysis, multi-estimator ATE comparison, and CATE subgroups."""
    if engine is None:
        engine = CausalAPSEngine(random_state=random_state)
        engine.fit(df)

    return {
        "dowhy_refutation": run_dowhy_refutation(df, num_simulations=num_simulations, random_state=random_state),
        "sensitivity_analysis": run_sensitivity_analysis(df, random_state=random_state),
        "ate_comparison": compare_ate_estimators(df, random_state=random_state, engine=engine),
        "cate_subgroups": compute_cate_subgroups(df, engine=engine),
    }
