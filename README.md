# Causal APS — 生產排程瓶頸歸因與反事實決策沙盤 (MVP)

結合 **作業研究排程模擬（Job-Shop Scheduling）** 與 **因果機器學習（EconML CausalForestDML）** 的全端決策模擬器。

---

## 🎯 核心問題：為什麼傳統 ML 在排程優化會誤判？
在真實工廠日誌中存在強烈的 **選擇偏誤（Selection Bias）**：只有在訂單暴增（`order_surge_index` 高）或急單湧入時，現場主管才會手動介入縮短換線時間（`setup_time_reduction`）或切換派工法則（`EDD` / `SPT`）。

* **傳統迴歸（Naive OLS）**：看到「換線縮短越多、延遲反而越高」的假性正相關（辛普森悖論）。
* **Causal ML（EconML `CausalForestDML`）**：控制混淆變數 $X$ 後，正確剝離出真實負向因果效應（ATE / CATE），並支援即時 What-If 反事實推演 $do(T)$。

---

## 🕸️ 結構因果模型 (SCM)
* **混淆變數 ($X$)**：`order_surge_index`、`urgent_order_ratio`、`machine_breakdown_prob`
* **干預變數 ($T$)**：`setup_time_reduction` (0%–30%)、`dispatching_rule` (`FIFO` / `EDD` / `SPT`)
* **中介變數 ($M$)**：`bottleneck_utilization`、`avg_queue_wait_time`
* **結果變數 ($Y$)**：`total_tardiness_hours`

---

## 🔬 研究驗證與基準測試 (Research Validation & Benchmarks)
本專案內建完整的因果推論驗證與反事實策略基準模組：

* **DoWhy 因果識別與反駁測試 (`src/research_eval.py`)**：針對 `setup_time_reduction -> total_tardiness_hours` 執行 `random_common_cause`、`placebo_treatment_refuter`（permutation）與 `data_subset_refuter`（80% 子抽樣）三項穩健性檢驗。
* **多估計器 ATE 比較 (`compare_ate_estimators`)**：對比 `Naive OLS`（受選擇偏誤誤導為正向）與 `LinearDML`、`CausalForestDML`、`DRLearner` 的點估計與 95% 信賴區間。
* **異質處理效應 CATE 子群分析 (`compute_cate_subgroups`)**：依 `order_surge_index`（Low / Medium / High）與 `urgent_order_ratio` 區間拆解不同營運負荷下的邊際因果效應，並透過 `recommend_optimal_policy` 給出最佳干預組合。
* **樣本外策略提升評估 (`evaluate_policies_oos`)**：在配對 Job-Shop 班次上比較 `Baseline (FIFO, 0%)`、`Always-EDD (20%)`、`Always-SPT (20%)`、`Naive-OLS Policy` 與 `Causal-CATE Policy` 的平均延遲時數、準時率與淨節省工時。
* **雙軌甘特圖反事實對照 (`/api/gantt`)**：即時視覺化基線與反事實干預下的機台排程甘特圖差異。
* **未觀測混淆因子敏感度分析 (`run_sensitivity_analysis`)**：使用 DoWhy `add_unobserved_common_cause` 掃描干擾強度網格，驗證因果結論之穩健門檻（`robustness_threshold`）。
* **多階段瓶頸轉移模擬 (`simulate_multistage_shift` / `POST /api/multistage`)**：模擬 M1 瓶頸機台 → M2 後段精加工的兩階段流程，即時偵測換線縮減後的瓶頸轉移現象（`M1 -> M2`）。
* **成本感知淨收益策略 (`evaluate_cost_aware_policies_oos`)**：結合延遲罰款節省與換線導入成本，透過 CATE 選出淨投資報酬率（Net ROI）最高的個人化干預組合。

---

## 🚀 快速開始 (Quick Start)

```bash
# 1. 安裝依賴 (uv)
uv sync

# 2. 執行測試
uv run pytest -v

# 3. 執行 5,000 班次因果基準報告 (產出 docs/RESEARCH_BENCHMARK.md)
uv run python scripts/run_benchmark.py

# 4. 啟動 FastAPI 決策沙盤
uv run uvicorn src.api:app --reload
```

啟動後打開 **[http://127.0.0.1:8000](http://127.0.0.1:8000)** 即可操作 What-If 反事實決策儀表板、雙軌甘特圖對照與因果驗證研究面板（`GET /api/research`）。

## 📄 授權
[MIT License](./LICENSE)
