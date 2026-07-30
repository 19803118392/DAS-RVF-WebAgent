# 简历与面试材料

## 简历占位表述

> 基于 RAGEN/veRL 在 WebShop 环境完成 Qwen2.5-3B 多轮购物智能体 GRPO 后训练，复现奖励方差 SNR rollout 过滤；设计阶段—信号分布感知的动态 keep-mass 控制器，在 256 个固定任务和 3 个推理 seed 上将成功率提升 `[paired bootstrap 实测]`、空更新次数降低 `[实测]`，并完成消融、严格断点恢复与失败轨迹分析。

只有 `paired_bootstrap.json`、训练日志和资源报告都生成后，才可替换占位符。如果置信区间跨 0，表述应改为“成功率差值 `[实测]`（95% CI `[实测]`），并将 `[稳定性指标]` 改善 `[实测]`”，不能写成确定提升。

## STAR 讲法

**S（背景）**：多轮 Web Agent 的稀疏奖励使很多 rollout group 内奖励完全相同，直接用于 GRPO 会产生低信噪比或空更新；固定过滤又不能适应训练不同阶段。

**T（任务）**：在单卡 80GB、100 steps 和单训练 seed 的现实预算下，复现 RAGEN 固定过滤，设计兼容的动态策略，并建立业务指标、统计检验和可恢复训练链路。

**A（行动）**：保留 RAGEN 的 std 排序口径，以 population reward variance 构造有效支持率；用 EMA 联合阶段退火控制 top-p；对全零 batch 跳过更新；将控制器状态与模型 step 严格绑定；固定 256 个任务和三个 generation seed；按任务聚合后做 paired bootstrap；对轨迹标注无效点击、循环、属性遗漏和超时。

**R（结果）**：填写 success/reward 差值及 CI、空更新/梯度尖峰、GPU-hours/峰值显存和失败案例结论。若算法未提升，结果是定位失败条件和稳定性 trade-off，而不是虚构正向百分比。

## 高频面试问答

### 为什么 support 用 participation ratio 形式？

它同时看总方差信号和信号在 group 间的集中程度，并归一到近似 `[1/N, 1]`。同样的总方差如果只来自少数组，说明可学习信号覆盖窄，应更保守地保留高信号组；如果覆盖广，可以保留更多探索样本。

### 为什么 support 用 variance，而排序沿用 std？

variance 是方案定义的信号能量，适合二次 participation ratio；排序保留 std 是为了让 Fixed 与 RAGEN 基线完全同口径，使性能差异主要来自动态 keep-mass，而不是同时更换排序指标。

### 为什么全零 batch 不保留？

组内完全同奖励时，GRPO 的相对优势没有有效排序信号。强行更新只增加数值和策略漂移风险。项目沿用空更新和连续 5 次提前停止，并记录空更新频率作为稳定性指标。

### 为什么需要额外 state sidecar？

EMA 是策略的一部分。只恢复模型而重置 EMA，会让相同 checkpoint 在抢占前后产生不同 top-p。sidecar 使用版本和 global step 严格校验，缺失即失败，避免静默不可复现。

### 为什么只用一个训练 seed 还能做 bootstrap？

bootstrap 量化的是固定训练模型在任务集合上的评测不确定性，不能替代训练 seed 方差。报告会明确这是单训练 seed，三个 generation seed 先在 task 内聚合，再对配对任务重采样，避免把解码样本误当独立任务。

### 业务指标为什么不只看 success？

购物智能体还关心完成成本和可用性：动作轮数、无效/无效用动作、超时、时延和 token 直接影响用户体验与推理成本。失败轨迹分类能把总成功率变化映射到可执行的策略问题。

### 如何定义梯度尖峰？

同一 run 的 `grad_norm > median + 3×MAD`。MAD 对极端值更稳健，脚本保存中位数、MAD、阈值和尖峰次数，避免事后人工挑阈值。

### 如果 DAS-RVF 不提升怎么办？

先检查实际 top-p、有效 batch 数和方差覆盖，再看失败类型与训练稳定性。可能是 Fixed 0.9 已足够、EMA 初值偏保守、100 steps 太短或单 seed 偶然性。负结果也应作为消融结论保留，并提出多训练 seed、EMA bias correction 或基于目标有效 batch 数的下一步。

## 代码讲解路线

面试现场按五分钟顺序讲：先看 `AdaptiveKeepMassController.update` 的公式和全零分支；再看 `RewardRolloutFilter.filter` 如何只覆盖本步 value；然后看 trainer 的 sidecar 原子保存与严格恢复；接着看 WebShop task/env seed 元数据；最后看 task-level paired bootstrap。这样能同时体现 RL 算法、工程可靠性和业务评测能力。
