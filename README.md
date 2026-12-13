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

## 🚀 快速開始 (Quick Start)

```bash
# 1. 安裝依賴 (uv)
uv sync

# 2. 執行測試
uv run pytest -v

# 3. 啟動 FastAPI 決策沙盤
uv run uvicorn src.api:app --reload
```

啟動後打開 **[http://127.0.0.1:8000](http://127.0.0.1:8000)** 即可操作 What-If 反事實決策儀表板。

## 📄 授權
[MIT License](./LICENSE)
