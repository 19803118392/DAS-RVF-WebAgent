# 实验记录与结果模板

## 环境冻结

- RAGEN commit：`20daedc47558e000f7de912b060646bf2e8026bd`
- GPU 型号/数量：`1× NVIDIA GeForce RTX 4090（49140 MiB）`
- CUDA / Driver / PyTorch / vLLM：`CUDA 12.8 / 595.71.05 / 2.8.0+cu128 / 0.11.0`
- rollout shape：本机 smoke 为 LoRA-32 `4×4`；48GB pilot/full 为 `4×8`；80GB full-FT 为 `8×16`，不得混表
- 训练 seed：42（单 seed 限制）
- 评测任务：固定 256 个 WebShop val tasks
- generation seeds：2024、2025、2026

## 启动门槛记录

| 检查 | 证据 | 结论 |
|---|---|---|
| 四模式 5-step smoke | `logs/das_rvf_smoke/*-4x4-lora32-linear.log` 与四个 `global_step_5` | PASS（2026-07-30） |
| Fixed 20-step pilot | `[日志路径]` | `[PASS/FAIL]` |
| DAS-RVF 5→20 恢复 | `[sidecar 和日志]` | `[PASS/FAIL]` |
| OOM / NaN / Inf | 四份 LoRA-32 smoke 日志关键词核验 | PASS（仅 smoke 范围） |
| 峰值显存余量 | `[实测 GiB]` | `[PASS/FAIL]` |
| 动态指标公式抽查 | `[step/手算]` | `[PASS/FAIL]` |
| 项目目标 pytest | 安装脚本定义的 4 个测试文件 | PASS（40/40） |

## 本机 smoke 记录（2026-07-30）

配置：Qwen2.5-3B-Instruct、GRPO、LoRA rank 32、`4×4` rollout、5 steps、单张 RTX 4090。

| 模式 | 训练时间 | 验证时间 | 总计时 | 结果 |
|---|---:|---:|---:|---|
| No Filter | 230.49s | 25.12s | 317.70s | success / step-5 checkpoint |
| Fixed | 226.91s | 25.09s | 314.19s | success / step-5 checkpoint |
| Anneal | 186.75s | 25.08s | 298.37s | success / step-5 checkpoint |
| DAS-RVF Adaptive | 205.22s | 26.57s | 293.89s | success / step-5 checkpoint + state sidecar |

该 smoke 仅证明四模式训练、动态过滤、空 batch 防护、保存和验证链路连通；短轨迹的 success 为 0，不能作为算法效果结论。pilot、正式训练和 256-task 多 seed 评测仍未完成。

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

