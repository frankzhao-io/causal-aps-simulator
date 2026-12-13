# Causal APS Research Benchmark

> Generated on 2026-12-13 14:55 UTC via `uv run python scripts/run_benchmark.py` (runtime: 6.37s).

## 1. Observational Training & Selection Bias (`n = 5,000` shifts, `seed = 42`)

Supervisors in the historical logs react to high-stress shifts (order surges, urgent orders, machine breakdowns) by deploying setup-time reductions and switching away from FIFO. Naive OLS is therefore confounded upward, whereas `CausalForestDML` recovers the true negative (tardiness-reducing) causal effects:

| Estimator / Metric | Setup Reduction (per 10%) | EDD vs FIFO (h) | SPT vs FIFO (h) |
| --- | ---: | ---: | ---: |
| **Naive OLS (Biased)** | `+100.85 h` | `+28.81 h` | `+32.24 h` |
| **CausalForestDML (ATE)** | `-14.48 h` (95% CI: `[-34.86, +5.90]`) | `-29.75 h` | `-44.25 h` |

- **Selection-bias correlation** (`corr(order_surge_index, setup_time_reduction)`): `0.510`

## 2. Out-of-Sample Policy Evaluation (`n_shifts = 150`, paired `seed = 777`)

Each policy is evaluated on identical paired Job-Shop shift realizations:

| Policy | Mean Tardiness (h) | Std Error (h) | On-Time Rate | Net Hours Saved | Uplift (%) | Avg Setup Red. | Rule Mix (FIFO/EDD/SPT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline (FIFO, 0%)** | 156.14 | 19.50 | 60.42% | +0.00 | +0.00% | 0% | 150 / 0 / 0 |
| **Always-EDD (20%)** | 110.96 | 15.74 | 67.50% | +45.18 | +28.94% | 20% | 0 / 150 / 0 |
| **Always-SPT (20%)** | 97.04 | 11.69 | 83.08% | +59.10 | +37.85% | 20% | 0 / 0 / 150 |
| **Naive-OLS Policy** | 156.14 | 19.50 | 60.42% | +0.00 | +0.00% | 0% | 150 / 0 / 0 |
| **Causal-CATE Policy** | 93.34 | 12.05 | 78.92% | +62.80 | +40.22% | 20% | 0 / 102 / 48 |

## 3. Key Findings

- **Naive-OLS Trap**: Misled by the positive observational slope (`+100.85 h` per 10% setup reduction), Naive-OLS avoids setup reduction (`0%`) and defaults to FIFO, achieving `156.14 h` mean tardiness (identical to Baseline).
- **Causal-CATE Uplift**: Using heterogeneous `CausalForestDML` CATEs to select the optimal dispatching rule per shift and apply `20%` setup reduction reduces mean tardiness to `93.34 h`, saving **`62.80 h/shift`** (`40.22%` uplift) over Baseline/Naive-OLS, and outperforming fixed `Always-EDD (20%)` (`110.96 h`) and `Always-SPT (20%)` (`97.04 h`).

## 4. Cost-Aware Policy Net ROI (`$120/h` tardiness, `$650` per 10% setup reduction)

| Policy | Mean Tardiness (h) | Tardiness Cost ($) | Setup Cost ($) | Net Savings vs Baseline ($/shift) | Avg Setup Red. | Rule Mix (FIFO/EDD/SPT) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline (FIFO, 0%)** | 156.14 | $18,736.51 | $0.00 | $+0.00 | 0.0% | 150 / 0 / 0 |
| **Always-20% (EDD)** | 110.96 | $13,315.05 | $1,300.00 | $+4,121.46 | 20.0% | 0 / 150 / 0 |
| **Always-30% (EDD)** | 100.36 | $12,043.66 | $1,950.00 | $+4,742.85 | 30.0% | 0 / 150 / 0 |
| **Causal-Cost-Aware Policy** | 88.14 | $10,576.30 | $1,040.00 | $+7,120.21 | 16.0% | 0 / 102 / 48 |

## 5. Multi-Stage Shifting Bottleneck (Stage 1 M1 -> Stage 2 Finishing M2, `m2_capacity_factor = 0.82`)

| Setup Reduction (M1) | Dispatching Rule | M1 Utilization | M2 Utilization | Active Bottleneck | Bottleneck Shifted? | Total Tardiness (h) |
| ---: | --- | ---: | ---: | --- | --- | ---: |
| 0% | FIFO | 76.3% | 71.9% | **M1** | No (Stays M1) | 95.05 |
| 10% | EDD | 74.2% | 71.9% | **M1** | No (Stays M1) | 47.02 |
| 20% | EDD | 72.0% | 71.9% | **M1** | No (Stays M1) | 35.86 |
| 30% | EDD | 70.0% | 71.9% | **M2** | Yes (M1 -> M2) | 33.78 |
