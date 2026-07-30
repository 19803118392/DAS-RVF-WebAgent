# 实验记录与结果模板

## 环境冻结

- RAGEN commit：`20daedc47558e000f7de912b060646bf2e8026bd`
- GPU 型号/数量：`[preflight 实测]`
- CUDA / Driver / PyTorch / vLLM：`[environment.lock.txt]`
- rollout shape：`8×16` 或 `4×8`，二者不得混表
- 训练 seed：42（单 seed 限制）
- 评测任务：固定 256 个 WebShop val tasks
- generation seeds：2024、2025、2026

## 启动门槛记录

| 检查 | 证据 | 结论 |
|---|---|---|
| 四模式 5-step smoke | `[日志路径]` | `[PASS/FAIL]` |
| Fixed 20-step pilot | `[日志路径]` | `[PASS/FAIL]` |
| DAS-RVF 5→20 恢复 | `[sidecar 和日志]` | `[PASS/FAIL]` |
| OOM / NaN / Inf | `[training_report]` | `[PASS/FAIL]` |
| 峰值显存余量 | `[实测 GiB]` | `[PASS/FAIL]` |
| 动态指标公式抽查 | `[step/手算]` | `[PASS/FAIL]` |

## 正式结果

下表只能由 `artifacts/evaluation/report/summary.csv` 填充。

| 方法 | Step | Success | Raw reward | Actions | Invalid | Ineffective | Timeout | Latency | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` |
| No Filter | 50/100 | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` |
| RAGEN Fixed | 50/100 | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` |
| Phase Anneal | 50/100 | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` |
| DAS-RVF | 50/100 | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` |

主要比较固定为 DAS-RVF step 100 减去 Fixed step 100：

- Success 差值：`[实测]`，95% CI `[实测, 实测]`
- Raw reward 差值：`[实测]`，95% CI `[实测, 实测]`
- 空更新次数差值：`[实测]`
- 梯度尖峰次数差值：`[实测]`
- 训练 GPU-hours / 峰值显存：`[实测]`

## 失败分析

失败类型由可复查的规则标注为：格式错误、无效点击、搜索循环、属性遗漏、过早购买、超时和其他。报告应给出各方法计数、至少 3 条代表轨迹，以及动态 top-p/方差分布与失败发生阶段的对应关系。启发式分类不是人工真值，抽样复核时需报告一致率。

若 DAS-RVF 没有提升，仍需保留结果，重点回答：EMA 是否被初值或单 seed 影响；信号是否长期集中导致过强过滤；有效 batch 数是否不足；Fixed 是否已处于合适 keep-mass；成功率、稳定性和 GPU-hours 是否存在 trade-off。禁止删除失败 run 或改写比较口径。

