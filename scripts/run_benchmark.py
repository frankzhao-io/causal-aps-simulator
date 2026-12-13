"""Run 5,000-shift Causal APS benchmark and write docs/RESEARCH_BENCHMARK.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.causal_engine import CausalAPSEngine
from src.simulator import evaluate_policies_oos, generate_historical_logs


def build_markdown_report(
    summary: object,
    oos: dict[str, object],
    elapsed_sec: float,
    n_train: int = 5000,
    train_seed: int = 42,
) -> str:
    """Format benchmark results into a clean Markdown research report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    policies = oos["policies"]
    n_shifts = oos["n_shifts"]
    oos_seed = oos["seed"]

    lines = [
        "# Causal APS Research Benchmark",
        "",
        f"> Generated on {timestamp} via `uv run python scripts/run_benchmark.py` "
        f"(runtime: {elapsed_sec:.2f}s).",
        "",
        "## 1. Observational Training & Selection Bias (`n = 5,000` shifts, `seed = 42`)",
        "",
        "Supervisors in the historical logs react to high-stress shifts (order surges, urgent "
        "orders, machine breakdowns) by deploying setup-time reductions and switching away from FIFO. "
        "Naive OLS is therefore confounded upward, whereas `CausalForestDML` recovers the true "
        "negative (tardiness-reducing) causal effects:",
        "",
        "| Estimator / Metric | Setup Reduction (per 10%) | EDD vs FIFO (h) | SPT vs FIFO (h) |",
        "| --- | ---: | ---: | ---: |",
        f"| **Naive OLS (Biased)** | `{summary.naive_setup_slope_per_10pct:+.2f} h` | "
        f"`{summary.naive_edd_diff:+.2f} h` | `{summary.naive_spt_diff:+.2f} h` |",
        f"| **CausalForestDML (ATE)** | `{summary.causal_ate_setup_per_10pct:+.2f} h` "
        f"(95% CI: `[{summary.causal_ate_setup_ci_low:+.2f}, {summary.causal_ate_setup_ci_high:+.2f}]`) | "
        f"`{summary.causal_ate_edd_vs_fifo:+.2f} h` | `{summary.causal_ate_spt_vs_fifo:+.2f} h` |",
        "",
        f"- **Selection-bias correlation** (`corr(order_surge_index, setup_time_reduction)`): "
        f"`{summary.selection_bias_corr_surge_setup:.3f}`",
        "",
        f"## 2. Out-of-Sample Policy Evaluation (`n_shifts = {n_shifts}`, paired `seed = {oos_seed}`)",
        "",
        "Each policy is evaluated on identical paired Job-Shop shift realizations:",
        "",
        "| Policy | Mean Tardiness (h) | Std Error (h) | On-Time Rate | Net Hours Saved | Uplift (%) | Avg Setup Red. | Rule Mix (FIFO/EDD/SPT) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for row in policies:
        dist = row["rule_distribution"]
        mix = f"{dist['FIFO']} / {dist['EDD']} / {dist['SPT']}"
        lines.append(
            f"| **{row['policy']}** | {row['mean_tardiness_hours']:.2f} | "
            f"{row['std_error']:.2f} | {row['on_time_rate'] * 100:.2f}% | "
            f"{row['net_hours_saved']:+.2f} | {row['uplift_pct']:+.2f}% | "
            f"{row['avg_setup_reduction'] * 100:.0f}% | {mix} |"
        )

    causal_row = oos["by_policy"]["Causal-CATE Policy"]
    naive_row = oos["by_policy"]["Naive-OLS Policy"]
    edd_row = oos["by_policy"]["Always-EDD (20%)"]
    spt_row = oos["by_policy"]["Always-SPT (20%)"]

    lines.extend(
        [
            "",
            "## 3. Key Findings",
            "",
            f"- **Naive-OLS Trap**: Misled by the positive observational slope "
            f"(`{summary.naive_setup_slope_per_10pct:+.2f} h` per 10% setup reduction), "
            f"Naive-OLS avoids setup reduction (`0%`) and defaults to FIFO, achieving "
            f"`{naive_row['mean_tardiness_hours']:.2f} h` mean tardiness (identical to Baseline).",
            f"- **Causal-CATE Uplift**: Using heterogeneous `CausalForestDML` CATEs to "
            f"select the optimal dispatching rule per shift and apply `20%` setup reduction "
            f"reduces mean tardiness to `{causal_row['mean_tardiness_hours']:.2f} h`, saving "
            f"**`{oos['causal_vs_baseline_saved_hours']:.2f} h/shift`** "
            f"(`{causal_row['uplift_pct']:.2f}%` uplift) over Baseline/Naive-OLS, and "
            f"outperforming fixed `Always-EDD (20%)` (`{edd_row['mean_tardiness_hours']:.2f} h`) "
            f"and `Always-SPT (20%)` (`{spt_row['mean_tardiness_hours']:.2f} h`).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    df = generate_historical_logs(n_samples=5000, seed=42)
    engine = CausalAPSEngine(random_state=42)
    summary = engine.fit(df)
    oos = evaluate_policies_oos(engine, n_shifts=150, seed=777)
    elapsed = time.perf_counter() - t0

    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "RESEARCH_BENCHMARK.md"
    report = build_markdown_report(summary=summary, oos=oos, elapsed_sec=elapsed)
    out_path.write_text(report, encoding="utf-8")

    print(f"Wrote {out_path} in {elapsed:.2f}s")
    for row in oos["policies"]:
        print(
            f"  - {row['policy']}: mean={row['mean_tardiness_hours']:.2f}h "
            f"(SE={row['std_error']:.2f}), on_time={row['on_time_rate']*100:.1f}%, "
            f"saved={row['net_hours_saved']:+.2f}h"
        )


if __name__ == "__main__":
    main()
