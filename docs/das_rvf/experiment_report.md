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
| 四模式 5-step smoke | `logs/das_rvf_smoke/*-4x4-lora32-linear.log`；验证后已清理可再生成的 smoke 权重 | PASS（2026-07-30） |
| Fixed 20-step pilot | `logs/das_rvf_pilot/*fixed*.log`、`global_step_20`、tracker=20 | PASS（2026-07-30） |
| DAS-RVF 5→20 恢复 | 日志明确加载模型与 `adaptive_filter_state.json`；最终 sidecar step=20 | PASS（2026-07-30） |
| OOM / NaN / Inf | `artifacts/training_report/pilot/resource_and_stability.json` | PASS（两条最终日志均为 false） |
| 峰值显存余量 | 训练中 `nvidia-smi` 观测峰值约 41666 MiB / 49140 MiB | PASS（约 7.3 GiB 设备余量） |
| 动态指标公式抽查 | sidecar：step 10 top-p 0.98；step 15 0.81658；step 20 0.81878 | PASS |
| 项目目标 pytest | 安装脚本定义的 5 个测试文件 | PASS（43/43） |
| 正式训练磁盘余量 | `DAS_RVF_MEMORY_PROFILE=48gb bash scripts/das_rvf/preflight.sh` | PASS（清理后可用 183 GiB；门槛 100 GiB） |

## 本机 smoke 记录（2026-07-30）

配置：Qwen2.5-3B-Instruct、GRPO、LoRA rank 32、`4×4` rollout、5 steps、单张 RTX 4090。

| 模式 | 训练时间 | 验证时间 | 总计时 | 结果 |
|---|---:|---:|---:|---|
| No Filter | 230.49s | 25.12s | 317.70s | success / step-5 checkpoint |
| Fixed | 226.91s | 25.09s | 314.19s | success / step-5 checkpoint |
| Anneal | 186.75s | 25.08s | 298.37s | success / step-5 checkpoint |
| DAS-RVF Adaptive | 205.22s | 26.57s | 293.89s | success / step-5 checkpoint + state sidecar |

该 smoke 仅证明四模式训练、动态过滤、空 batch 防护、保存和验证链路连通；短轨迹的 success 为 0，不能作为算法效果结论。正式训练和 256-task 多 seed 评测仍未完成。

## 48GB pilot 记录（2026-07-30）

配置：Qwen2.5-3B-Instruct、GRPO、LoRA rank 32、`4×8` rollout、最多 6 个动作、每步 100 tokens、PPO mini-batch 8、64 个验证环境。Fixed 与 DAS-RVF 均先保存 step 5，再通过自动恢复到 step 20；40/48GB full 使用相同训练资源 envelope。

| 模式 | Step 20 checkpoint | 最终验证 Success | 最终验证 Raw reward | 结果 |
|---|---:|---:|---:|---|
| Fixed | tracker=20 / 13.83GB | 1/64（1.5625%） | 0.20122 | success |
| DAS-RVF | tracker=20 / 13.83GB + sidecar | 0/64（0%） | 0.22099 | success |

DAS-RVF sidecar 从 step 10 的 `last_top_p=0.98, ema_support=0.08593` 恢复；step 15 为 `last_top_p=0.81658`，step 20 为 `last_top_p=0.81878, ema_support=0.13039`，证明预热后动态 keep-mass 与状态续训生效。

pilot 暴露并修复了两个工程边界：一是 48GB 上长轨迹非空更新 OOM，因此 pilot 使用上述受控资源配置；二是最终筛选为空时原循环会跳过验证和 checkpoint，现已让空批作为合法 no-op step 仍执行周期性边界动作，并增加回归测试。最终 Adaptive step 20 正是空批，仍成功完成 78.57 秒验证并落盘，构成该修复的集成证据。

本表是连通性和恢复性验证，不是算法效果比较：只有 64 个验证任务、单 seed，且补跑阶段的采样器没有 dataloader state。最终日志分析仅包含最后一次补跑，观察到 Adaptive 3 个、Fixed 2 个 grad norm 样本；无 OOM/NaN/Inf，Adaptive 的 1 个“梯度尖峰”基于极小样本的 median/MAD 阈值，不足以形成稳定性结论。

训练逻辑与资源准入均已 PASS。验证后删除四组 smoke 权重、Fixed/Adaptive 的 pilot step 10/15 和运行缓存，仅保留两种 pilot 的 step 5/20、tracker、日志与分析产物；项目由 158GB 降至 53GB，工作盘可用空间增至 183 GiB。48GB preflight 已重新通过，可以启动 `full`；正式运行期间仍需按方法归档 step 50/100 并持续监控磁盘余量。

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
