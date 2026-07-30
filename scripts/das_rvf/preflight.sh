#!/usr/bin/env bash
# Fail-fast cloud checks and an auditable environment snapshot.

set -euo pipefail

EXPECTED_COMMIT="20daedc47558e000f7de912b060646bf2e8026bd"
PROFILE="${DAS_RVF_MEMORY_PROFILE:-80gb}"
OUT_DIR="${DAS_RVF_ARTIFACT_DIR:-artifacts}/environment"
mkdir -p "$OUT_DIR"

fail() {
    echo "[preflight] ERROR: $*" >&2
    exit 1
}

git merge-base --is-ancestor "$EXPECTED_COMMIT" HEAD || \
    fail "the DAS-RVF branch must descend from frozen RAGEN commit ${EXPECTED_COMMIT}"
command -v python >/dev/null || fail "python is not on PATH"
command -v nvidia-smi >/dev/null || fail "nvidia-smi is unavailable"
[ -d verl ] && [ -n "$(find verl -mindepth 1 -maxdepth 1 -print -quit)" ] || \
    fail "verl submodule is not initialized; run scripts/setup_ragen_old.sh"
[ -d external/webshop-minimal ] && \
    [ -n "$(find external/webshop-minimal -type f -print -quit)" ] || \
    fail "WebShop is not initialized; run scripts/setup_webshop.sh"

GPU_ID="${DAS_RVF_GPU:-0}"
GPU_ID="${GPU_ID%%,*}"
GPU_MEMORY_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPU_ID" | head -1 | tr -d ' ')
case "$PROFILE" in
    80gb) MIN_GPU_MIB=75000 ;;
    48gb) MIN_GPU_MIB=45000 ;;
    40gb) MIN_GPU_MIB=38000 ;;
    *) fail "unknown DAS_RVF_MEMORY_PROFILE=${PROFILE}" ;;
esac
[ "$GPU_MEMORY_MIB" -ge "$MIN_GPU_MIB" ] || \
    fail "GPU has ${GPU_MEMORY_MIB} MiB, profile ${PROFILE} requires at least ${MIN_GPU_MIB} MiB"

RAM_GIB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
[ "$RAM_GIB" -ge 60 ] || fail "host RAM is ${RAM_GIB} GiB; at least 64 GiB nominal is required"
DISK_GIB=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1024/1024}')
DISK_TOTAL_GIB=$(df -Pk . | awk 'NR==2 {printf "%d", $2/1024/1024}')
[ "$DISK_TOTAL_GIB" -ge 190 ] || fail "workspace filesystem is ${DISK_TOTAL_GIB} GiB; at least 200 GB nominal is required"
[ "$DISK_GIB" -ge 100 ] || fail "only ${DISK_GIB} GiB disk remains; keep at least 100 GiB free"

python - <<'PY'
import importlib
import sys

required = ["torch", "tensordict", "ray", "vllm", "transformers", "verl", "ragen"]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name}: {exc}")
if missing:
    raise SystemExit("missing/broken Python dependencies:\n" + "\n".join(missing))

import torch
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is false")
print(f"python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda}")
PY

LOCK_FILE="$OUT_DIR/environment.lock.txt"
{
    echo "captured_at=$(date --iso-8601=seconds)"
    echo "upstream_base_commit=${EXPECTED_COMMIT}"
    echo "implementation_commit=$(git rev-parse HEAD)"
    echo "profile=${PROFILE}"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -srmo)"
    echo "ram_gib=${RAM_GIB}"
    echo "disk_free_gib=${DISK_GIB}"
    echo "disk_total_gib=${DISK_TOTAL_GIB}"
    echo "--- git status ---"
    git status --short
    echo "--- nvidia-smi ---"
    nvidia-smi
    echo "--- nvcc ---"
    nvcc --version 2>&1 || true
    echo "--- python ---"
    python --version
    echo "--- pip freeze ---"
    python -m pip freeze
} > "$LOCK_FILE"

echo "[preflight] PASS; environment snapshot: ${LOCK_FILE}"
