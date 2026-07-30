#!/usr/bin/env bash
# Evaluate base, step 50, and step 100 on 256 tasks x three decoding seeds.

set -euo pipefail

CHECKPOINT_ROOT="${1:-model_saving/das_rvf_full/Qwen2.5-3B-Instruct/GRPO}"
GPU_ID="${DAS_RVF_EVAL_GPU:-0}"
PROFILE="${DAS_RVF_MEMORY_PROFILE:-80gb}"
if [ "$PROFILE" = "80gb" ]; then
    SHAPE="8x16"
else
    SHAPE="4x8"
fi

METHODS=(nofilter fixed anneal adaptive)
STEPS=(50 100)
GENERATION_SEEDS=(2024 2025 2026)
OUT_DIR="artifacts/evaluation/raw"
mkdir -p "$OUT_DIR"

evaluate_one() {
    local method=$1
    local step=$2
    local generation_seed=$3
    local resume_mode=$4
    local resume_path=$5
    local output_name="${method}_step${step}_seed${generation_seed}"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python -m ragen.llm_agent.ap_webshop \
        --config-name eval_webshop \
        system.CUDA_VISIBLE_DEVICES="'${GPU_ID}'" \
        trainer.experiment_name="$output_name" \
        trainer.resume_mode="$resume_mode" \
        trainer.resume_from_path="$resume_path" \
        actor_rollout_ref.rollout.val_kwargs.seed="$generation_seed" \
        output.filename="${output_name}.pkl" \
        output.business_jsonl.method="$method" \
        output.business_jsonl.checkpoint_step="$step" \
        output.business_jsonl.filename="${output_name}.jsonl"

    local jsonl_path="${OUT_DIR}/${output_name}.jsonl"
    [ -f "$jsonl_path" ] || { echo "Missing ${jsonl_path}" >&2; return 1; }
    local rows
    rows=$(wc -l < "$jsonl_path")
    [ "$rows" -eq 256 ] || {
        echo "Expected 256 rows in ${jsonl_path}, found ${rows}" >&2
        return 1
    }
}

for generation_seed in "${GENERATION_SEEDS[@]}"; do
    evaluate_one base 0 "$generation_seed" disabled null
done

for method in "${METHODS[@]}"; do
    run_name="webshop-GRPO-${method}-Qwen2.5-3B-Instruct-${SHAPE}-linear"
    for step in "${STEPS[@]}"; do
        checkpoint="${CHECKPOINT_ROOT}/${method}/${run_name}/global_step_${step}"
        [ -d "$checkpoint" ] || {
            echo "Missing checkpoint: ${checkpoint}" >&2
            exit 1
        }
        for generation_seed in "${GENERATION_SEEDS[@]}"; do
            evaluate_one "$method" "$step" "$generation_seed" resume_path "$checkpoint"
        done
    done
done

python scripts/das_rvf/analyze_webshop_eval.py \
    --input-dir "$OUT_DIR" \
    --output-dir artifacts/evaluation/report \
    --candidate adaptive \
    --reference fixed \
    --checkpoint-step 100 \
    --bootstrap 10000 \
    --seed 2026
