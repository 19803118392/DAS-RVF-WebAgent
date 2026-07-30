# 动态奖励方差过滤设计

## 控制信号

每个训练 step 有 N 个 rollout group，每组包含 K 条轨迹。组内奖励使用 population variance：

```text
v_i = Var(r_i, unbiased=False)
support = (Σv_i)² / (N·Σv_i² + eps)
ema = β·ema_prev + (1-β)·support
```

当方差信号均匀分布到所有组时，support 接近 1；当信号只集中在一个组时，support 接近 1/N。状态初始值为 0，默认 β=0.9。全零方差 batch 不更新 EMA，选择集合为空，并进入训练器已有的空更新路径；连续 5 次空更新提前停止。NaN/Inf 方差直接报错。

## 阶段上限和 keep-mass

第 1–10 步的阶段上限为 0.98。第 11–60 步从 0.98 线性降到 0.80，第 60 步及之后为 0.80。`anneal` 直接使用阶段上限；`signal` 在预热后使用：

```text
top_p = 0.80 + (phase_cap - 0.80) · ema
```

信号越集中，keep-mass 越接近 0.80；信号覆盖越广，keep-mass 越接近当前阶段上限。

控制器只决定本步 top-p 数值。组排序和累计选择仍复用 RAGEN 原实现的 group reward std、linear score-sum 规则和 `selection_eps`，因此 Fixed 基线口径不变。关闭自适应后，`global_step` 被忽略，既有选择索引、batch 内容和指标 key 不变。

## 状态一致性

每个自适应 checkpoint 根目录保存 `adaptive_filter_state.json`：

```json
{
  "version": 1,
  "global_step": 50,
  "ema_support": 0.0,
  "last_top_p": 0.0,
  "valid_signal_batches": 0,
  "zero_variance_batches": 0
}
```

文件先写临时文件、`fsync`，再原子替换。自适应恢复时必须存在 sidecar，版本和 trainer global step 必须完全匹配。这样避免云服务器抢占后“模型恢复了、控制器却重新预热”的静默实验污染。

## 关键代码

- `ragen/trainer/rollout_filter.py`：配置、控制器、动态过滤和状态序列化。
- `ragen/trainer/agent_trainer.py`：global step 接入、sidecar 保存/恢复、空更新累计与动态日志。
- `scripts/runs/run_webshop_small_combos.sh`：四模式参数矩阵。
- `ragen/env/webshop/env.py`、`ragen/llm_agent/es_manager.py`：稳定 task id、env seed、truncated/timeout。
- `ragen/evaluation/webshop_business.py`：JSONL 与失败类型。
- `scripts/das_rvf/analyze_webshop_eval.py`：task-level paired bootstrap 和轨迹报告。

## 已覆盖的边界

CPU 单测覆盖预热、退火中点和端点、集中/分散信号、全零方差、非法配置、state round-trip 与 step mismatch。上游依赖完整的 Linux 环境还需运行 `tests/test_rollout_filter.py`，验证关闭自适应时的 exact compatibility 和实际 DataProto mask。
