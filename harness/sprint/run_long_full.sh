#!/usr/bin/env bash
# Point 4, long documents: the configurations that `run_point.sh long` does not cover.
#
#   bash harness/sprint/run_long_full.sh smoke     # 4K documents, 1 per task, about 15 minutes
#   nohup bash harness/sprint/run_long_full.sh > long_full.log 2>&1 &      # about 11 hours
#   nohup bash harness/sprint/run_long_full.sh core > long_core.log 2>&1 & # about 4 hours: only the two
#                                                                          # 4-bit hybrids, 64K first
#
# Same documents as the first long-document run (32K and 64K, 20 per task, four tasks). Adds:
#   - RestoreKV and KVzip packed to 4 bits at a 10% byte budget (the best configurations of point 1)
#   - TurboQuant MSE 3-bit
#   - TriAttention with its original calibration (the first run used the train-split calibration)
#   - ResidualKV, through its own runner
# After those, three smaller questions the first run left open (skipped in smoke mode):
#   - How long a document does RDKV fit? It crashed at 64K, so 48K is tried.
#   - Does more memory repair the loss at 64K? RestoreKV keeping 25% instead of 10%.
#   - Is TriAttention's loss on retrieval a property of calibrating on natural text, or of the one sample
#     used? A second calibration on different train-split documents, then the 800 records at ratio 0.9
#     and the 32K documents.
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
# core: the rows the long-document table cannot do without, a method that keeps its score and really
# frees memory at 64K. The longer length runs first, so a stop still leaves the 64K rows.
if [ "$SMOKE" = "core" ]; then LENGTHS="65536 32768"; fi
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
    [ "$SMOKE" = "core" ] && continue
    long "$length" --press turboquant_mse_3bit
    long "$length" --press triattention --compression-ratio 0.9 --out-tag _oldcal
    run members/charvee/run_residualkv_needles.py --model "$MODEL" --length "$length" --tasks "$TASKS" $LIMIT \
        --output-dir "$OUT"
done

if [ "$SMOKE" != "smoke" ] && [ "$SMOKE" != "core" ]; then
    # RDKV at 48K
    [ -f data/needles/needles_49152.jsonl ] || run harness/needles.py --length 49152 --tokenizer "$MODEL"
    long 49152 --press rdkv --compression-ratio 0.9
    long 49152 --press none --chunk-prefill 8192
    # RestoreKV keeping 25%
    for length in $LENGTHS; do
        long "$length" --press restorekv --compression-ratio 0.75 --chunk-prefill 8192
    done
    # TriAttention calibrated on a second sample of train-split documents
    STATS_B=members/samruddhi/calibration/llama31_8b_stats_trainsplit_b.pt
    [ -f "$STATS_B" ] || run members/samruddhi/calibrate_triattention.py --skip-documents 6 --output "$STATS_B"
    run harness/run_longbench.py --model "$MODEL" --press triattention --compression-ratio 0.9 \
        --triattention-stats "$STATS_B" --output-dir results/triattention/longbench_trainsplit_calibration_b
    long 32768 --press triattention --compression-ratio 0.9 --triattention-stats "$STATS_B" --out-tag _calb
fi

echo "=== $(date '+%a %H:%M') finished: long_full ${SMOKE} with $FAILED failed run(s)"
sha256sum data/needles/needles_*.jsonl 2>/dev/null | cut -c1-16,65-
