# DAS-RVF WebAgent

面向 Agent+RL 业务算法岗的 WebShop 多轮购物智能体项目。项目基于冻结的 RAGEN/veRL commit `20daedc47558e000f7de912b060646bf2e8026bd`，复现 Qwen2.5-3B-Instruct 的多轮 GRPO 与 RAGEN reward-variance rollout filtering，并新增阶段—信号分布感知的动态 keep-mass 控制器。

## 工作边界

上游工作包括 RAGEN 的多轮 rollout/GRPO 训练、WebShop 接入、固定 reward-variance 排序与过滤、空 batch 跳过，以及 veRL/vLLM 训练基础设施。个人新增工作包括 `AdaptiveKeepMassController`、严格状态 sidecar、四模式入口、稳定 task/seed 标识、业务 JSONL、失败分类、配对 bootstrap、资源稳定性分析和分阶段云端执行脚本。

本项目不移植 SPA 的旧 TRL/PPO 代码，不训练 Progress Estimator，也不宣称复现 RAGEN-2 的全部规模。训练仅使用一个 seed，正式报告必须明确此限制。任何提升数字只能来自本仓库保存的 JSONL 和分析产物。

## 快速执行

服务器预期为 Linux、单张 40/48GB 或 80GB GPU、至少 64GB RAM 和 200GB 磁盘；运行器会按显存 profile 选择 LoRA 或全参数训练。克隆后确认 commit，再执行：

```bash
bash scripts/setup_das_rvf_cloud.sh
bash scripts/runs/run_das_rvf_webshop.sh smoke --gpus 0
bash scripts/runs/run_das_rvf_webshop.sh pilot --gpus 0
bash scripts/runs/run_das_rvf_webshop.sh full --gpus 0
bash scripts/runs/eval_das_rvf_webshop.sh
```

`smoke` 在隔离目录对四种模式各训练 5 steps；`pilot` 在另一个隔离目录先训练 Fixed 与 DAS-RVF 到 step 5，再严格恢复到 step 20；`full` 从基础模型独立启动四组 100-step 正式实验，并在 step 50/100 保存。相同目录中的续训会由 RAGEN 的自动恢复逻辑加载；自适应模式缺少或不匹配 `adaptive_filter_state.json` 时直接失败。

40/48GB 显存使用 LoRA-32 配置；80GB profile 默认全参数训练（LoRA rank 0）：

```bash
export DAS_RVF_MEMORY_PROFILE=48gb
bash scripts/runs/run_das_rvf_webshop.sh smoke --gpus 0
```

40/48GB profile 的 pilot/full rollout shape 为 `4×8`。为保证 RTX 4090 上的非空反向传播有显存余量，二者默认最多 6 个动作、每步 100 tokens、rollout response length 200、PPO mini-batch 8，并关闭高开销 collapse 诊断；pilot 另使用 64 个验证环境。80GB full 保持 12-turn、PPO mini-batch 16 配置。smoke 为缩短连通性验证，默认使用 `4×4`、最多 2 个动作和 16 个验证环境。产物名包含 `lora32` 与实际 shape，不得和 `8×16` 全参数结果混表。

若模型已下载到工作盘缓存，离线执行时需显式指向同一缓存，避免新 shell 回退到不完整的默认缓存：

```bash
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
```

## 四种方法

| 名称 | 零方差组 | keep-mass | 自适应状态 |
|---|---:|---:|---:|
| `nofilter` | 保留 | 1.0 | 关闭 |
| `fixed` | 排除 | 0.9 | 关闭 |
| `anneal` | 排除 | 0.98→0.80 | 仅阶段退火 |
| `adaptive` | 排除 | 阶段上限 + support EMA | 完整 DAS-RVF |

旧参数 `filter` 是 `fixed` 的别名。训练默认 seed 42、`8×16` rollout、`max_turn=12`、micro-batch 1、PPO mini-batch 16、vLLM 显存比例 0.3、100 steps、每 50 steps 保存。

## 验收门槛

在启动正式训练前，必须同时满足：四模式 5-step 无 OOM/NaN/Inf；Fixed 和 DAS-RVF 20-step pilot 完成；DAS-RVF 5→20 state sidecar 严格恢复；GPU 峰值显存有余量；动态 top-p、phase cap、support 和 EMA 与公式一致；安装脚本列出的项目目标 pytest（43 项）通过。任何一项失败都停止正式训练并保留日志。

仓库包含 veRL、Kimina 等上游子模块的独立测试；裸跑 `pytest` 会收集 Megatron、SGLang、NPU、Lean 等未安装的可选栈。验收范围以 `scripts/setup_das_rvf_cloud.sh` 显式列出的五个项目测试文件为准。

正式评测覆盖未训练模型及 step 50/100，使用固定 256 个验证任务和 generation seed `2024/2025/2026`。环境 seed 由 `seed.val` 控制，解码 seed 由 `rollout.val_kwargs.seed` 控制。分析先按 task 聚合三个解码 seed，再执行 10,000 次 paired bootstrap，主比较为 DAS-RVF 与 Fixed 的成功率和 raw reward 差值。

生成文件默认位于被忽略的 `artifacts/`：

- `environment/environment.lock.txt`：commit、CUDA、PyTorch/vLLM、GPU 和 pip freeze。
- `evaluation/raw/*.jsonl`：逐任务业务指标和轨迹。
- `evaluation/report/summary.csv`、`paired_bootstrap.json`、`failure_trajectories.html`、`success_rate.svg`。
- `training_report/`：动态控制器曲线、GPU-hours、峰值显存、梯度尖峰和 NaN/OOM 检查。

训练日志分析示例：

```bash
python scripts/das_rvf/analyze_training_logs.py \
  logs/das_rvf_full/*.log \
  --output-dir artifacts/training_report
```

算法细节见 [algorithm.md](algorithm.md)，实验记录模板见 [experiment_report.md](experiment_report.md)，简历与面试材料见 [resume_and_interview.md](resume_and_interview.md)。
