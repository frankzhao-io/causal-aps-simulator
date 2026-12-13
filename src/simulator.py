"""Job-Shop Scheduling Simulator & Structural Causal Model (SCM) Log Generator.

Models a manufacturing bottleneck workcenter with realistic selection bias:
supervisors tend to intervene (reduce setup times, switch from FIFO to EDD/SPT)
mainly during high order surges or urgent-order spikes. Naive regression thus
suffers from confounding bias, whereas Causal ML recovers the true negative
(beneficial) treatment effect on tardiness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

DispatchingRule = Literal["FIFO", "EDD", "SPT"]
DISPATCHING_RULES: tuple[DispatchingRule, ...] = ("FIFO", "EDD", "SPT")


@dataclass(frozen=True)
class ShiftConfounders:
    order_surge_index: float
    urgent_order_ratio: float
    machine_breakdown_prob: float


def _simulate_job_shop_shift_core(
    rng: np.random.Generator,
    order_surge_index: float,
    urgent_order_ratio: float,
    machine_breakdown_prob: float,
    setup_time_reduction: float,
    dispatching_rule: DispatchingRule,
) -> tuple[float, float, float, float]:
    """Run a fast discrete-event bottleneck Job-Shop shift and return (utilization, avg_wait_h, tardiness_h, on_time_rate)."""
    n_jobs = int(np.clip(round(24 * order_surge_index + rng.normal(0, 1.5)), 10, 60))
    shift_horizon = 48.0  # hours in planning window

    # Generate job attributes
    arrivals = np.sort(rng.uniform(0.0, shift_horizon * 0.72, size=n_jobs))
    proc_times = rng.gamma(shape=2.6, scale=0.48, size=n_jobs)  # mean ~1.25h
    base_setups = rng.uniform(0.22, 0.55, size=n_jobs)
    effective_setups = base_setups * (1.0 - setup_time_reduction)
    is_urgent = rng.random(size=n_jobs) < urgent_order_ratio

    # Urgent jobs have tighter due dates
    slack = np.where(
        is_urgent,
        rng.uniform(1.2, 3.2, size=n_jobs),
        rng.uniform(4.5, 11.0, size=n_jobs),
    )
    due_dates = arrivals + proc_times + effective_setups + slack

    # Breakdown downtime multiplier on bottleneck machine
    breakdown_events = rng.binomial(n=4, p=machine_breakdown_prob)
    breakdown_penalty = 1.0 + 0.08 * breakdown_events

    # Dispatching simulation on the bottleneck machine
    pending = list(range(n_jobs))
    ready_queue: list[int] = []
    current_time = 0.0
    total_busy = 0.0
    wait_times: list[float] = []
    tardiness_list: list[float] = []

    idx_ptr = 0
    while idx_ptr < n_jobs or ready_queue:
        if not ready_queue and idx_ptr < n_jobs and arrivals[pending[idx_ptr]] > current_time:
            current_time = float(arrivals[pending[idx_ptr]])

        while idx_ptr < n_jobs and arrivals[pending[idx_ptr]] <= current_time:
            ready_queue.append(pending[idx_ptr])
            idx_ptr += 1

        if dispatching_rule == "FIFO":
            chosen_pos = 0
        elif dispatching_rule == "EDD":
            chosen_pos = min(range(len(ready_queue)), key=lambda i: due_dates[ready_queue[i]])
        else:  # SPT
            chosen_pos = min(
                range(len(ready_queue)),
                key=lambda i: proc_times[ready_queue[i]] + effective_setups[ready_queue[i]],
            )

        job = ready_queue.pop(chosen_pos)
        wait = max(0.0, current_time - float(arrivals[job]))
        wait_times.append(wait)

        service = float((proc_times[job] + effective_setups[job]) * breakdown_penalty)
        total_busy += service
        current_time += service

        tardiness = max(0.0, current_time - float(due_dates[job]))
        # Urgent jobs carry higher penalty weight in business tardiness
        weight = 1.6 if is_urgent[job] else 1.0
        tardiness_list.append(tardiness * weight)

    available_capacity = max(shift_horizon * 0.88, current_time)
    utilization = float(np.clip(total_busy / (shift_horizon * 0.85), 0.30, 0.99))
    avg_wait_h = float(np.mean(wait_times)) if wait_times else 0.0
    total_tardiness_h = float(np.sum(tardiness_list))

    # Add structural queuing amplification under high utilization
    congestion_amp = 1.0 + 1.15 * max(0.0, utilization - 0.72) ** 1.4
    total_tardiness_h = float(total_tardiness_h * congestion_amp + rng.normal(0.0, 0.8))
    total_tardiness_h = max(0.0, total_tardiness_h)
    on_time_rate = float(sum(1 for t in tardiness_list if t <= 0.0) / len(tardiness_list)) if tardiness_list else 1.0

    return round(utilization, 4), round(avg_wait_h, 4), round(total_tardiness_h, 4), round(on_time_rate, 4)


def _simulate_job_shop_shift(
    rng: np.random.Generator,
    order_surge_index: float,
    urgent_order_ratio: float,
    machine_breakdown_prob: float,
    setup_time_reduction: float,
    dispatching_rule: DispatchingRule,
) -> tuple[float, float, float]:
    """Run a fast discrete-event bottleneck Job-Shop shift and return (utilization, avg_wait_h, tardiness_h)."""
    util, avg_wait_h, total_tardiness_h, _ = _simulate_job_shop_shift_core(
        rng=rng,
        order_surge_index=order_surge_index,
        urgent_order_ratio=urgent_order_ratio,
        machine_breakdown_prob=machine_breakdown_prob,
        setup_time_reduction=setup_time_reduction,
        dispatching_rule=dispatching_rule,
    )
    return util, avg_wait_h, total_tardiness_h


def generate_historical_logs(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate observational Job-Shop scheduling logs with strong selection bias."""
    rng = np.random.default_rng(seed)

    # 1. Confounders X
    order_surge_index = np.clip(rng.normal(1.15, 0.34, size=n_samples), 0.50, 2.00)
    urgent_order_ratio = np.clip(
        0.12 + 0.10 * (order_surge_index - 1.0) + rng.normal(0.0, 0.07, size=n_samples),
        0.05,
        0.40,
    )
    machine_breakdown_prob = np.clip(rng.beta(2.2, 26.0, size=n_samples), 0.01, 0.15)

    # 2. Treatments T with Selection Bias (supervisors react to bad conditions)
    stress_score = (
        0.55 * (order_surge_index - 0.5) / 1.5
        + 0.30 * (urgent_order_ratio - 0.05) / 0.35
        + 0.15 * (machine_breakdown_prob - 0.01) / 0.14
    )
    # Positive correlation between stress and setup_time_reduction -> induces positive naive bias!
    setup_time_reduction = np.clip(
        0.02 + 0.24 * stress_score + rng.normal(0.0, 0.055, size=n_samples),
        0.0,
        0.30,
    )

    rules: list[DispatchingRule] = []
    for i in range(n_samples):
        # Propensity for EDD rises with urgent_order_ratio; SPT rises with order_surge_index
        p_edd = float(np.clip(0.15 + 1.2 * (urgent_order_ratio[i] - 0.10), 0.08, 0.65))
        p_spt = float(np.clip(0.15 + 0.32 * (order_surge_index[i] - 0.80), 0.08, 0.55))
        p_fifo = max(0.10, 1.0 - p_edd - p_spt)
        probs = np.array([p_fifo, p_edd, p_spt])
        probs = probs / probs.sum()
        rules.append(DISPATCHING_RULES[int(rng.choice(3, p=probs))])

    rows = []
    for i in range(n_samples):
        util, wait_h, tardiness_h = _simulate_job_shop_shift(
            rng=rng,
            order_surge_index=float(order_surge_index[i]),
            urgent_order_ratio=float(urgent_order_ratio[i]),
            machine_breakdown_prob=float(machine_breakdown_prob[i]),
            setup_time_reduction=float(setup_time_reduction[i]),
            dispatching_rule=rules[i],
        )
        rows.append(
            {
                "order_surge_index": round(float(order_surge_index[i]), 4),
                "urgent_order_ratio": round(float(urgent_order_ratio[i]), 4),
                "machine_breakdown_prob": round(float(machine_breakdown_prob[i]), 4),
                "setup_time_reduction": round(float(setup_time_reduction[i]), 4),
                "dispatching_rule": rules[i],
                "bottleneck_utilization": util,
                "avg_queue_wait_time": wait_h,
                "total_tardiness_hours": tardiness_h,
            }
        )

    return pd.DataFrame(rows)


def simulate_true_counterfactual(
    order_surge_index: float,
    urgent_order_ratio: float,
    machine_breakdown_prob: float,
    setup_time_reduction: float,
    dispatching_rule: DispatchingRule,
    n_mc: int = 12,
    seed: int = 123,
) -> dict[str, float]:
    """Monte Carlo ground-truth evaluation under do(T=t) for a fixed confounder state X=x."""
    rng = np.random.default_rng(seed)
    utils, waits, tardiness = [], [], []
    for _ in range(n_mc):
        u, w, t = _simulate_job_shop_shift(
            rng=rng,
            order_surge_index=order_surge_index,
            urgent_order_ratio=urgent_order_ratio,
            machine_breakdown_prob=machine_breakdown_prob,
            setup_time_reduction=setup_time_reduction,
            dispatching_rule=dispatching_rule,
        )
        utils.append(u)
        waits.append(w)
        tardiness.append(t)
    return {
        "bottleneck_utilization": round(float(np.mean(utils)), 4),
        "avg_queue_wait_time": round(float(np.mean(waits)), 4),
        "total_tardiness_hours": round(float(np.mean(tardiness)), 2),
    }


def _run_paired_gantt_single(
    arrivals: np.ndarray,
    proc_times: np.ndarray,
    base_setups: np.ndarray,
    is_urgent: np.ndarray,
    due_dates_base: np.ndarray,
    breakdown_penalty: float,
    setup_time_reduction: float,
    dispatching_rule: DispatchingRule,
) -> dict[str, object]:
    """Schedule a fixed set of jobs under a specific (setup_reduction, rule) and return Gantt bars."""
    n_jobs = len(arrivals)
    effective_setups = base_setups * (1.0 - setup_time_reduction)
    # Keep due dates fixed to the factual baseline so tardiness comparison is apples-to-apples
    due_dates = due_dates_base

    pending = list(range(n_jobs))
    ready_queue: list[int] = []
    current_time = 0.0
    bars = []

    idx_ptr = 0
    while idx_ptr < n_jobs or ready_queue:
        if not ready_queue and idx_ptr < n_jobs and arrivals[pending[idx_ptr]] > current_time:
            current_time = float(arrivals[pending[idx_ptr]])

        while idx_ptr < n_jobs and arrivals[pending[idx_ptr]] <= current_time:
            ready_queue.append(pending[idx_ptr])
            idx_ptr += 1

        if dispatching_rule == "FIFO":
            chosen_pos = 0
        elif dispatching_rule == "EDD":
            chosen_pos = min(range(len(ready_queue)), key=lambda i: due_dates[ready_queue[i]])
        else:
            chosen_pos = min(
                range(len(ready_queue)),
                key=lambda i: proc_times[ready_queue[i]] + effective_setups[ready_queue[i]],
            )

        job = ready_queue.pop(chosen_pos)
        setup_dur = float(effective_setups[job] * breakdown_penalty)
        proc_dur = float(proc_times[job] * breakdown_penalty)

        setup_start = current_time
        setup_end = setup_start + setup_dur
        proc_start = setup_end
        proc_end = proc_start + proc_dur
        current_time = proc_end

        tardiness = max(0.0, proc_end - float(due_dates[job]))
        bars.append(
            {
                "job_id": f"J{job + 1:02d}",
                "is_urgent": bool(is_urgent[job]),
                "arrival": round(float(arrivals[job]), 2),
                "due_date": round(float(due_dates[job]), 2),
                "setup_start": round(setup_start, 2),
                "setup_end": round(setup_end, 2),
                "proc_start": round(proc_start, 2),
                "proc_end": round(proc_end, 2),
                "tardiness": round(tardiness, 2),
            }
        )

    on_time = sum(1 for b in bars if b["tardiness"] <= 0.0)
    total_tard = sum(b["tardiness"] * (1.6 if b["is_urgent"] else 1.0) for b in bars)
    return {
        "bars": bars,
        "makespan": round(current_time, 2),
        "on_time_count": on_time,
        "total_jobs": n_jobs,
        "total_tardiness_hours": round(total_tard, 2),
    }


def simulate_gantt_comparison(
    order_surge_index: float,
    urgent_order_ratio: float,
    machine_breakdown_prob: float,
    baseline_setup_reduction: float,
    baseline_rule: DispatchingRule,
    target_setup_reduction: float,
    target_rule: DispatchingRule,
    seed: int = 99,
) -> dict[str, object]:
    """Generate paired Baseline vs Counterfactual Gantt schedules on identical incoming jobs."""
    rng = np.random.default_rng(seed)
    n_jobs = int(np.clip(round(18 * order_surge_index), 10, 32))
    horizon = 36.0

    arrivals = np.sort(rng.uniform(0.0, horizon * 0.65, size=n_jobs))
    proc_times = rng.gamma(shape=2.6, scale=0.48, size=n_jobs)
    base_setups = rng.uniform(0.25, 0.60, size=n_jobs)
    is_urgent = rng.random(size=n_jobs) < urgent_order_ratio
    slack = np.where(
        is_urgent,
        rng.uniform(1.2, 3.0, size=n_jobs),
        rng.uniform(4.5, 10.5, size=n_jobs),
    )
    due_dates = arrivals + proc_times + base_setups * (1.0 - baseline_setup_reduction) + slack
    breakdown_events = rng.binomial(n=4, p=machine_breakdown_prob)
    breakdown_penalty = 1.0 + 0.08 * breakdown_events

    baseline = _run_paired_gantt_single(
        arrivals, proc_times, base_setups, is_urgent, due_dates,
        breakdown_penalty, baseline_setup_reduction, baseline_rule,
    )
    counterfactual = _run_paired_gantt_single(
        arrivals, proc_times, base_setups, is_urgent, due_dates,
        breakdown_penalty, target_setup_reduction, target_rule,
    )
    return {"baseline": baseline, "counterfactual": counterfactual}


def _sample_oos_confounders(n_shifts: int, seed: int) -> np.ndarray:
    """Sample out-of-sample shift confounder states X = [surge, urgent_ratio, breakdown_prob]."""
    rng = np.random.default_rng(seed)
    order_surge_index = np.clip(rng.normal(1.15, 0.34, size=n_shifts), 0.50, 2.00)
    urgent_order_ratio = np.clip(
        0.12 + 0.10 * (order_surge_index - 1.0) + rng.normal(0.0, 0.07, size=n_shifts),
        0.05,
        0.40,
    )
    machine_breakdown_prob = np.clip(rng.beta(2.2, 26.0, size=n_shifts), 0.01, 0.15)
    return np.column_stack([order_surge_index, urgent_order_ratio, machine_breakdown_prob])


def evaluate_policies_oos(
    engine: Any,
    n_shifts: int = 150,
    seed: int = 777,
    policy_fn: Callable[[np.ndarray], tuple[float, DispatchingRule]] | None = None,
) -> dict[str, Any]:
    """Evaluate out-of-sample policy uplift on paired Job-Shop shifts.

    Compares fixed baselines (`Baseline (FIFO, 0%)`, `Always-EDD (20%)`,
    `Always-SPT (20%)`), `Naive-OLS Policy` (misled by positive naive slope),
    and `Causal-CATE Policy` (using CausalForestDML CATEs to pick optimal
    dispatching rule + setup reduction). Optionally evaluates a custom `policy_fn`.
    """
    if (
        getattr(engine, "setup_dml", None) is None
        or getattr(engine, "rule_dml", None) is None
        or getattr(engine, "naive_setup_reg", None) is None
    ):
        raise RuntimeError("CausalAPSEngine must be fitted before calling evaluate_policies_oos().")

    X = _sample_oos_confounders(n_shifts=n_shifts, seed=seed)

    # Naive-OLS decision: misled by observational selection bias (coef > 0 => avoids setup reduction)
    naive_coefs = engine.naive_setup_reg.coef_
    naive_setup = 0.20 if float(naive_coefs[0]) < 0.0 else 0.0
    naive_rule_scores: dict[DispatchingRule, float] = {
        "FIFO": 0.0,
        "EDD": float(naive_coefs[1]),
        "SPT": float(naive_coefs[2]),
    }
    naive_rule: DispatchingRule = min(naive_rule_scores, key=lambda r: naive_rule_scores[r])

    # Causal-CATE decision: vectorized CATE(X) for setup_time_reduction and dispatching_rule
    setup_cate = np.asarray(engine.setup_dml.effect(X, T0=0.0, T1=1.0), dtype=float).ravel()
    cate_edd = np.asarray(engine.rule_dml.effect(X, T0=0, T1=1), dtype=float).ravel()
    cate_spt = np.asarray(engine.rule_dml.effect(X, T0=0, T1=2), dtype=float).ravel()

    policy_actions: dict[str, list[tuple[float, DispatchingRule]]] = {
        "Baseline (FIFO, 0%)": [(0.0, "FIFO")] * n_shifts,
        "Always-EDD (20%)": [(0.20, "EDD")] * n_shifts,
        "Always-SPT (20%)": [(0.20, "SPT")] * n_shifts,
        "Naive-OLS Policy": [(naive_setup, naive_rule)] * n_shifts,
        "Causal-CATE Policy": [],
    }

    for i in range(n_shifts):
        opt_setup = 0.20 if setup_cate[i] < 0.0 else 0.0
        rule_effects: dict[DispatchingRule, float] = {
            "FIFO": 0.0,
            "EDD": float(cate_edd[i]),
            "SPT": float(cate_spt[i]),
        }
        opt_rule: DispatchingRule = min(rule_effects, key=lambda r: rule_effects[r])
        policy_actions["Causal-CATE Policy"].append((opt_setup, opt_rule))

    if policy_fn is not None:
        policy_actions["Custom Policy"] = [policy_fn(X[i]) for i in range(n_shifts)]

    # Paired evaluation using identical per-shift random seeds across all policies
    raw_results: dict[str, tuple[list[float], list[float]]] = {
        name: ([], []) for name in policy_actions
    }
    for i in range(n_shifts):
        surge, urgent, breakdown = float(X[i, 0]), float(X[i, 1]), float(X[i, 2])
        for name, actions in policy_actions.items():
            setup_red, rule = actions[i]
            shift_rng = np.random.default_rng(seed + 1000 + i)
            _, _, tardiness_h, on_time_rate = _simulate_job_shop_shift_core(
                rng=shift_rng,
                order_surge_index=surge,
                urgent_order_ratio=urgent,
                machine_breakdown_prob=breakdown,
                setup_time_reduction=setup_red,
                dispatching_rule=rule,
            )
            raw_results[name][0].append(tardiness_h)
            raw_results[name][1].append(on_time_rate)

    baseline_mean = float(np.mean(raw_results["Baseline (FIFO, 0%)"][0]))
    summaries: list[dict[str, Any]] = []
    by_policy: dict[str, dict[str, Any]] = {}

    for name, actions in policy_actions.items():
        tard_arr = np.asarray(raw_results[name][0], dtype=float)
        ontime_arr = np.asarray(raw_results[name][1], dtype=float)
        mean_tard = float(np.mean(tard_arr))
        std_err = float(np.std(tard_arr, ddof=1) / np.sqrt(n_shifts)) if n_shifts > 1 else 0.0
        mean_ontime = float(np.mean(ontime_arr))
        net_saved = baseline_mean - mean_tard
        uplift_pct = (net_saved / baseline_mean * 100.0) if baseline_mean > 0.0 else 0.0
        avg_setup = float(np.mean([a[0] for a in actions]))
        rule_dist = {r: sum(1 for _, rule in actions if rule == r) for r in DISPATCHING_RULES}

        entry = {
            "policy": name,
            "mean_tardiness_hours": round(mean_tard, 2),
            "std_error": round(std_err, 2),
            "on_time_rate": round(mean_ontime, 4),
            "net_hours_saved": round(net_saved, 2),
            "uplift_pct": round(uplift_pct, 2),
            "avg_setup_reduction": round(avg_setup, 4),
            "rule_distribution": rule_dist,
        }
        summaries.append(entry)
        by_policy[name] = entry

    return {
        "n_shifts": n_shifts,
        "seed": seed,
        "policies": summaries,
        "by_policy": by_policy,
        "causal_vs_baseline_saved_hours": by_policy["Causal-CATE Policy"]["net_hours_saved"],
        "causal_vs_naive_saved_hours": round(
            by_policy["Naive-OLS Policy"]["mean_tardiness_hours"]
            - by_policy["Causal-CATE Policy"]["mean_tardiness_hours"],
            2,
        ),
    }


def simulate_multistage_shift(
    order_surge_index: float,
    urgent_order_ratio: float,
    machine_breakdown_prob: float,
    setup_time_reduction: float,
    dispatching_rule: DispatchingRule,
    m2_capacity_factor: float = 0.82,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a 2-stage flow-shop (M1 Bottleneck -> M2 Finishing) to capture shifting bottlenecks."""
    rng = np.random.default_rng(seed)
    n_jobs = int(np.clip(round(24 * order_surge_index + rng.normal(0, 1.5)), 10, 60))
    shift_horizon = 48.0

    arrivals = np.sort(rng.uniform(0.0, shift_horizon * 0.72, size=n_jobs))
    proc_times_m1 = rng.gamma(shape=2.6, scale=0.48, size=n_jobs)  # mean ~1.25h
    base_setups_m1 = rng.uniform(0.22, 0.55, size=n_jobs)
    effective_setups_m1 = base_setups_m1 * (1.0 - setup_time_reduction)
    proc_times_m2 = proc_times_m1 * 0.95 + rng.uniform(0.08, 0.16, size=n_jobs)  # mean ~1.31h
    is_urgent = rng.random(size=n_jobs) < urgent_order_ratio

    slack = np.where(
        is_urgent,
        rng.uniform(1.2, 3.2, size=n_jobs),
        rng.uniform(4.5, 11.0, size=n_jobs),
    )
    due_dates = arrivals + proc_times_m1 + effective_setups_m1 + proc_times_m2 + slack

    breakdown_events = rng.binomial(n=4, p=machine_breakdown_prob)
    breakdown_penalty = 1.0 + 0.08 * breakdown_events

    # Stage 1: Bottleneck M1
    pending = list(range(n_jobs))
    ready_m1: list[int] = []
    t_m1 = 0.0
    m1_busy = 0.0
    m1_finish = np.zeros(n_jobs, dtype=float)
    idx_ptr = 0

    while idx_ptr < n_jobs or ready_m1:
        if not ready_m1 and idx_ptr < n_jobs and arrivals[pending[idx_ptr]] > t_m1:
            t_m1 = float(arrivals[pending[idx_ptr]])
        while idx_ptr < n_jobs and arrivals[pending[idx_ptr]] <= t_m1:
            ready_m1.append(pending[idx_ptr])
            idx_ptr += 1

        if dispatching_rule == "FIFO":
            chosen = 0
        elif dispatching_rule == "EDD":
            chosen = min(range(len(ready_m1)), key=lambda i: due_dates[ready_m1[i]])
        else:
            chosen = min(
                range(len(ready_m1)),
                key=lambda i: proc_times_m1[ready_m1[i]] + effective_setups_m1[ready_m1[i]],
            )

        job = ready_m1.pop(chosen)
        service_m1 = float((proc_times_m1[job] + effective_setups_m1[job]) * breakdown_penalty)
        m1_busy += service_m1
        t_m1 += service_m1
        m1_finish[job] = t_m1

    # Stage 2: Finishing M2 (arrivals are M1 completions, scaled by 1/m2_capacity_factor)
    m2_order = sorted(range(n_jobs), key=lambda j: m1_finish[j])
    t_m2 = 0.0
    m2_busy = 0.0
    tardiness_list: list[float] = []
    for job in m2_order:
        if m1_finish[job] > t_m2:
            t_m2 = float(m1_finish[job])
        service_m2 = float(proc_times_m2[job])
        m2_busy += service_m2
        t_m2 += service_m2 / max(0.2, m2_capacity_factor)
        tard = max(0.0, t_m2 - float(due_dates[job]))
        weight = 1.6 if is_urgent[job] else 1.0
        tardiness_list.append(tard * weight)

    m1_util = float(np.clip(m1_busy / (shift_horizon * 1.25), 0.25, 0.99))
    m2_util = float(np.clip(m2_busy / (shift_horizon * 1.25 * max(0.2, m2_capacity_factor)), 0.25, 0.99))
    bottleneck_machine = "M2" if m2_util > m1_util else "M1"
    bottleneck_shifted = bottleneck_machine == "M2"

    max_util = max(m1_util, m2_util)
    congestion_amp = 1.0 + 1.15 * max(0.0, max_util - 0.72) ** 1.4
    total_tardiness_h = max(0.0, float(np.sum(tardiness_list) * congestion_amp + rng.normal(0.0, 0.8)))

    return {
        "m1_utilization": round(m1_util, 4),
        "m2_utilization": round(m2_util, 4),
        "bottleneck_machine": bottleneck_machine,
        "bottleneck_shifted": bottleneck_shifted,
        "total_tardiness_hours": round(total_tardiness_h, 4),
    }


def evaluate_cost_aware_policies_oos(
    engine: Any,
    n_shifts: int = 150,
    seed: int = 777,
    tardiness_cost_per_hour: float = 120.0,
    setup_cost_per_10pct: float = 650.0,
) -> dict[str, Any]:
    """Evaluate cost-aware policies on paired shifts balancing tardiness savings vs setup cost."""
    if getattr(engine, "setup_dml", None) is None or getattr(engine, "rule_dml", None) is None:
        raise RuntimeError("CausalAPSEngine must be fitted before calling evaluate_cost_aware_policies_oos().")

    X = _sample_oos_confounders(n_shifts=n_shifts, seed=seed)
    setup_cate = np.asarray(engine.setup_dml.effect(X, T0=0.0, T1=1.0), dtype=float).ravel()
    cate_edd = np.asarray(engine.rule_dml.effect(X, T0=0, T1=1), dtype=float).ravel()
    cate_spt = np.asarray(engine.rule_dml.effect(X, T0=0, T1=2), dtype=float).ravel()

    setup_candidates = (0.0, 0.10, 0.20, 0.30)
    policy_actions: dict[str, list[tuple[float, DispatchingRule]]] = {
        "Baseline (FIFO, 0%)": [(0.0, "FIFO")] * n_shifts,
        "Always-20% (EDD)": [(0.20, "EDD")] * n_shifts,
        "Always-30% (EDD)": [(0.30, "EDD")] * n_shifts,
        "Causal-Cost-Aware Policy": [],
    }

    for i in range(n_shifts):
        rule_effects: dict[DispatchingRule, float] = {
            "FIFO": 0.0,
            "EDD": float(cate_edd[i]),
            "SPT": float(cate_spt[i]),
        }
        best_action: tuple[float, DispatchingRule] = (0.0, "FIFO")
        best_net_benefit = float("-inf")
        for s in setup_candidates:
            s_cost = (s / 0.10) * setup_cost_per_10pct
            for r in DISPATCHING_RULES:
                est_hours_saved = -(setup_cate[i] * s + rule_effects[r])
                est_net = est_hours_saved * tardiness_cost_per_hour - s_cost
                if est_net > best_net_benefit:
                    best_net_benefit = est_net
                    best_action = (s, r)
        policy_actions["Causal-Cost-Aware Policy"].append(best_action)

    raw_tard: dict[str, list[float]] = {name: [] for name in policy_actions}
    raw_setup_cost: dict[str, list[float]] = {name: [] for name in policy_actions}

    for i in range(n_shifts):
        surge, urgent, breakdown = float(X[i, 0]), float(X[i, 1]), float(X[i, 2])
        for name, actions in policy_actions.items():
            setup_red, rule = actions[i]
            shift_rng = np.random.default_rng(seed + 1000 + i)
            _, _, tardiness_h, _ = _simulate_job_shop_shift_core(
                rng=shift_rng,
                order_surge_index=surge,
                urgent_order_ratio=urgent,
                machine_breakdown_prob=breakdown,
                setup_time_reduction=setup_red,
                dispatching_rule=rule,
            )
            raw_tard[name].append(tardiness_h)
            raw_setup_cost[name].append((setup_red / 0.10) * setup_cost_per_10pct)

    base_total_cost = float(
        np.mean(np.asarray(raw_tard["Baseline (FIFO, 0%)"], dtype=float) * tardiness_cost_per_hour)
    )
    summaries: list[dict[str, Any]] = []
    by_policy: dict[str, dict[str, Any]] = {}

    for name, actions in policy_actions.items():
        tard_arr = np.asarray(raw_tard[name], dtype=float)
        setup_cost_arr = np.asarray(raw_setup_cost[name], dtype=float)
        tard_cost_arr = tard_arr * tardiness_cost_per_hour
        total_cost_arr = tard_cost_arr + setup_cost_arr

        mean_tard = float(np.mean(tard_arr))
        mean_setup_c = float(np.mean(setup_cost_arr))
        mean_tard_c = float(np.mean(tard_cost_arr))
        mean_total_c = float(np.mean(total_cost_arr))
        mean_net_savings = base_total_cost - mean_total_c
        avg_setup = float(np.mean([a[0] for a in actions]))
        rule_dist = {r: sum(1 for _, rule in actions if rule == r) for r in DISPATCHING_RULES}

        entry = {
            "policy": name,
            "mean_tardiness_hours": round(mean_tard, 2),
            "mean_setup_cost": round(mean_setup_c, 2),
            "mean_tardiness_cost": round(mean_tard_c, 2),
            "mean_total_cost": round(mean_total_c, 2),
            "mean_net_savings": round(mean_net_savings, 2),
            "avg_setup_reduction": round(avg_setup, 4),
            "rule_distribution": rule_dist,
        }
        summaries.append(entry)
        by_policy[name] = entry

    return {
        "n_shifts": n_shifts,
        "seed": seed,
        "tardiness_cost_per_hour": tardiness_cost_per_hour,
        "setup_cost_per_10pct": setup_cost_per_10pct,
        "policies": summaries,
        "by_policy": by_policy,
    }
