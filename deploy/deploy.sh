#!/usr/bin/env bash
# Create the two layouts being compared, with identical settings apart from the
# layout itself. Every endpoint uses the same base model, GPU, worker limits and
# idle timeout; only the adapter list differs. That is what keeps the comparison
# honest.
#
#   export RUNPOD_API_KEY=...        # creates and manages resources
#   export HF_USER=your-hf-username  # where the adapters were uploaded
#   export VLLM_HUB_ID=...           # the vLLM worker listing from the Hub
#
#   bash deploy/deploy.sh shared     # one endpoint, all three adapters
#   bash deploy/deploy.sh separate   # one endpoint per adapter
#
# Deploying from a Hub ID means the GPU type and container disk come from the
# Hub release, so they are identical for every endpoint created here.

set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
ADAPTERS="${ADAPTERS:-extract sql route}"
ADAPTER_PREFIX="${ADAPTER_PREFIX:-qwen15-lora}"
MAX_WORKERS="${MAX_WORKERS:-3}"
MIN_WORKERS="${MIN_WORKERS:-0}"
IDLE_TIMEOUT="${IDLE_TIMEOUT:-5}"

require() {
  if [ -z "${!1:-}" ]; then
    echo "error: $1 is not set" >&2
    exit 1
  fi
}

require RUNPOD_API_KEY
require HF_USER
require VLLM_HUB_ID

# Space-separated "name=repo" pairs. The name is what appears in a request's
# model field, so it is the handle the benchmark uses to pick an adapter.
lora_spec() {
  local spec=""
  for adapter in $1; do
    spec="${spec}${spec:+,}${adapter}=${HF_USER}/${ADAPTER_PREFIX}-${adapter}"
  done
  echo "$spec"
}

create_endpoint() {
  local name="$1"
  local adapters="$2"
  echo "creating endpoint ${name} with adapters: ${adapters}"
  runpodctl create endpoint \
    --name "${name}" \
    --hubId "${VLLM_HUB_ID}" \
    --workersMax "${MAX_WORKERS}" \
    --workersMin "${MIN_WORKERS}" \
    --idleTimeout "${IDLE_TIMEOUT}" \
    --env "MODEL_NAME=${BASE_MODEL}" \
    --env "ENABLE_LORA=true" \
    --env "LORA_MODULES=$(lora_spec "${adapters}")"
}

case "${1:-shared}" in
  shared)
    create_endpoint "lora-shared" "${ADAPTERS}"
    ;;
  separate)
    for adapter in ${ADAPTERS}; do
      create_endpoint "lora-${adapter}" "${adapter}"
    done
    ;;
  *)
    echo "usage: bash deploy/deploy.sh [shared|separate]" >&2
    exit 1
    ;;
esac

echo
echo "Save the endpoint IDs that were printed above, then confirm each one"
echo "registered its adapters before measuring anything:"
echo "  python deploy/check_adapters.py --endpoint <ENDPOINT_ID>"
