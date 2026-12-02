#!/usr/bin/env bash
# Point 4, long documents: the configurations that `run_point.sh long` does not cover.
#
#   bash harness/sprint/run_long_full.sh smoke     # 4K documents, 1 per task, about 15 minutes
#   nohup bash harness/sprint/run_long_full.sh > long_full.log 2>&1 &
#
# Same documents as the first long-document run (32K and 64K, 20 per task, four tasks). Adds:
#   - RestoreKV and KVzip packed to 4 bits at a 10% byte budget (the best configurations of point 1)
#   - TurboQuant MSE 3-bit
#   - TriAttention with its original calibration (the first run used the train-split calibration)
#   - ResidualKV, through its own runner
# Results go to results/long_full. Every run saves after each document and skips what is already
# saved, so after a stop run the same command again. A method that runs out of memory at 64K is
# recorded as such and the script moves on.
set -u
cd "$(dirname "$0")/../.."

SMOKE="${1:-}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
TASKS=single,multikey,multivalue,multiquery
OUT=results/long_full
LENGTHS="32768 65536"
LIMIT=""
if [ "$SMOKE" = "smoke" ]; then LENGTHS="4096"; OUT=results/smoke/long_full; LIMIT="--per-task 1"; fi
FAILED=0

run() {
    echo "=== $(date '+%a %H:%M') python $*"
    python "$@" || { echo "!!! FAILED: python $*"; FAILED=$((FAILED + 1)); }
}
long() {   # long <length> <args...>
    local length="$1"; shift
    run harness/run_needles.py --model "$MODEL" --length "$length" --tasks "$TASKS" $LIMIT --output-dir "$OUT" "$@"
}

python - <<'PY'
from importlib.metadata import version
import torch
print("torch", torch.__version__, "| transformers", version("transformers"), "| kvpress", version("kvpress"),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if not torch.__version__.startswith("2.7.1"):
    print("!!! torch is not 2.7.1. Timing will not match the team's other runs. Stop and reinstall with the pinned line.")
PY

for length in $LENGTHS; do
    [ -f "data/needles/needles_${length}.jsonl" ] || run harness/needles.py --length "$length" --tokenizer "$MODEL"
    long "$length" --press restorekv --pack-bits 4 --memory-budget 0.1 --chunk-prefill 8192
    long "$length" --press kvzip --pack-bits 4 --memory-budget 0.1 --chunk-prefill 8192
    long "$length" --press turboquant_mse_3bit
    long "$length" --press triattention --compression-ratio 0.9 --out-tag _oldcal
    run members/charvee/run_residualkv_needles.py --model "$MODEL" --length "$length" --tasks "$TASKS" $LIMIT \
        --output-dir "$OUT"
done

echo "=== $(date '+%a %H:%M') finished: long_full ${SMOKE} with $FAILED failed run(s)"
sha256sum data/needles/needles_*.jsonl 2>/dev/null | cut -c1-16,65-
