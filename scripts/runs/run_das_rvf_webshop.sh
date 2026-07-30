#!/usr/bin/env bash
# DAS-RVF staged runner: preflight -> smoke -> pilot/resume -> full.

set -euo pipefail

STAGE="${1:-smoke}"
if [ "$#" -gt 0 ]; then
    shift
fi

PROFILE="${DAS_RVF_MEMORY_PROFILE:-80gb}"
case "$PROFILE" in
    80gb)
        NUM_GROUPS=8
        DAS_RVF_LORA_RANK="${DAS_RVF_LORA_RANK:-0}"
        GROUP_SIZE=16
        ;;
    48gb|40gb)
        NUM_GROUPS=4
        DAS_RVF_LORA_RANK="${DAS_RVF_LORA_RANK:-32}"
        GROUP_SIZE=8
        ;;
    *)
        echo "Unknown DAS_RVF_MEMORY_PROFILE=${PROFILE}; use 80gb, 48gb, or 40gb." >&2
        exit 2
        ;;
esac
export DAS_RVF_LORA_RANK

if [ "$STAGE" = "smoke" ]; then
    NUM_GROUPS="${DAS_RVF_SMOKE_NUM_GROUPS:-4}"
    GROUP_SIZE="${DAS_RVF_SMOKE_GROUP_SIZE:-4}"
fi

COMMON=(
    --combos 2
    --gpus "${DAS_RVF_GPU:-0}"
    --num-groups "$NUM_GROUPS"
    --group-size "$GROUP_SIZE"
    "$@"
)

run_stage() {
    local steps=$1
    local save_freq=$2
    local filters=$3
    local namespace=$4
    DAS_RVF_RUN_NAMESPACE="$namespace" bash scripts/runs/run_webshop_small_combos.sh \
        --steps "$steps" \
        --save-freq "$save_freq" \
        --filters "$filters" \
        "${COMMON[@]}"
}

case "$STAGE" in
    preflight)
        bash scripts/das_rvf/preflight.sh
        ;;
    smoke)
        bash scripts/das_rvf/preflight.sh
        export DAS_RVF_VAL_ENV_GROUPS="${DAS_RVF_SMOKE_VAL_ENV_GROUPS:-16}"
        export DAS_RVF_VAL_BEFORE_TRAIN="${DAS_RVF_SMOKE_VAL_BEFORE_TRAIN:-False}"
        export DAS_RVF_MAX_ACTIONS_PER_TRAJ="${DAS_RVF_SMOKE_MAX_ACTIONS_PER_TRAJ:-2}"
        export DAS_RVF_ROLLOUT_RESPONSE_LENGTH="${DAS_RVF_SMOKE_RESPONSE_LENGTH:-100}"
        export DAS_RVF_MAX_TOKENS_PER_ACTION="${DAS_RVF_SMOKE_MAX_TOKENS_PER_ACTION:-100}"
        export DAS_RVF_PPO_MINI_BATCH_SIZE="${DAS_RVF_SMOKE_PPO_MINI_BATCH_SIZE:-4}"
        export DAS_RVF_COLLAPSE_FIRST_TURN_ENABLED=false
        export DAS_RVF_COLLAPSE_MULTI_TURN_ENABLED=false
        export DAS_RVF_TRAINER_LOGGER="${DAS_RVF_SMOKE_TRAINER_LOGGER:-['console']}"
        run_stage 5 5 nofilter,fixed,anneal,adaptive das_rvf_smoke
        ;;
    pilot)
        # Pilot has an isolated namespace: create step 5, then strictly resume
        # the same Fixed and DAS-RVF runs to step 20.
        export DAS_RVF_VAL_ENV_GROUPS="${DAS_RVF_PILOT_VAL_ENV_GROUPS:-64}"
        export DAS_RVF_VAL_BEFORE_TRAIN="${DAS_RVF_PILOT_VAL_BEFORE_TRAIN:-False}"
        export DAS_RVF_MAX_ACTIONS_PER_TRAJ="${DAS_RVF_PILOT_MAX_ACTIONS_PER_TRAJ:-6}"
        export DAS_RVF_ROLLOUT_RESPONSE_LENGTH="${DAS_RVF_PILOT_RESPONSE_LENGTH:-200}"
        export DAS_RVF_MAX_TOKENS_PER_ACTION="${DAS_RVF_PILOT_MAX_TOKENS_PER_ACTION:-100}"
        export DAS_RVF_PPO_MINI_BATCH_SIZE="${DAS_RVF_PILOT_PPO_MINI_BATCH_SIZE:-8}"
        export DAS_RVF_COLLAPSE_FIRST_TURN_ENABLED="${DAS_RVF_PILOT_COLLAPSE_FIRST_TURN_ENABLED:-false}"
        export DAS_RVF_COLLAPSE_MULTI_TURN_ENABLED="${DAS_RVF_PILOT_COLLAPSE_MULTI_TURN_ENABLED:-false}"
        run_stage 5 5 fixed,adaptive das_rvf_pilot
        run_stage 20 5 fixed,adaptive das_rvf_pilot
        ;;
    full)
        # Formal runs are independent from smoke/pilot checkpoints.
        # The 40/48GB profile uses the same resource envelope validated by the
        # pilot; the original 12-turn/mini-batch-16 shape OOMs on a 48GB GPU.
        if [ "$PROFILE" = "48gb" ] || [ "$PROFILE" = "40gb" ]; then
            export DAS_RVF_MAX_ACTIONS_PER_TRAJ="${DAS_RVF_FULL_MAX_ACTIONS_PER_TRAJ:-6}"
            export DAS_RVF_ROLLOUT_RESPONSE_LENGTH="${DAS_RVF_FULL_RESPONSE_LENGTH:-200}"
            export DAS_RVF_MAX_TOKENS_PER_ACTION="${DAS_RVF_FULL_MAX_TOKENS_PER_ACTION:-100}"
            export DAS_RVF_PPO_MINI_BATCH_SIZE="${DAS_RVF_FULL_PPO_MINI_BATCH_SIZE:-8}"
            export DAS_RVF_COLLAPSE_FIRST_TURN_ENABLED="${DAS_RVF_FULL_COLLAPSE_FIRST_TURN_ENABLED:-false}"
            export DAS_RVF_COLLAPSE_MULTI_TURN_ENABLED="${DAS_RVF_FULL_COLLAPSE_MULTI_TURN_ENABLED:-false}"
        fi
        run_stage 100 50 nofilter,fixed,anneal,adaptive das_rvf_full
        ;;
    nofilter|fixed|filter|anneal|adaptive)
        run_stage "${DAS_RVF_STEPS:-100}" "${DAS_RVF_SAVE_FREQ:-50}" "$STAGE" "${DAS_RVF_RUN_NAMESPACE:-das_rvf_custom}"
        ;;
    *)
        echo "Usage: $0 {preflight|smoke|pilot|full|nofilter|fixed|filter|anneal|adaptive} [runner args]" >&2
        exit 2
        ;;
esac
