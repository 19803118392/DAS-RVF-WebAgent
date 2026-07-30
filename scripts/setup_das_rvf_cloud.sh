#!/usr/bin/env bash
# Reproducible single-node setup for the frozen DAS-RVF RAGEN commit.

set -euo pipefail

EXPECTED_COMMIT="20daedc47558e000f7de912b060646bf2e8026bd"
if ! git merge-base --is-ancestor "$EXPECTED_COMMIT" HEAD; then
    echo "This branch must descend from frozen RAGEN commit ${EXPECTED_COMMIT}." >&2
    exit 1
fi

if [ "${DAS_RVF_SKIP_BASE_SETUP:-0}" != "1" ]; then
    bash scripts/setup_ragen.sh
fi

eval "$(conda shell.bash hook)"
conda activate ragen
python -m pip install pytest
bash scripts/setup_webshop.sh

python -m pytest \
    tests/test_adaptive_keep_mass_controller.py \
    tests/test_rollout_filter.py \
    tests/test_das_rvf_analysis.py \
    tests/test_webshop_business.py \
    tests/test_empty_filtered_step_checkpoint.py \
    -q

bash scripts/das_rvf/preflight.sh
echo "DAS-RVF cloud environment is ready. Next: bash scripts/runs/run_das_rvf_webshop.sh smoke --gpus 0"
