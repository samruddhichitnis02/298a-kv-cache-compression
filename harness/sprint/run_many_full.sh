#!/usr/bin/env bash
# Point 4, many questions: the full version. One session, 50 documents per length, every method.
#
#   bash harness/sprint/run_many_full.sh smoke     # 2 documents at 16K, about 15 minutes
#   nohup bash harness/sprint/run_many_full.sh > many_full.log 2>&1 &
#
# Compared with `run_point.sh many` this has 50 documents per length instead of 20, and adds the 4-bit
# hybrids at a 10% byte budget, TurboQuant, ResidualKV, and TriAttention with both calibrations.
# Results go to results/many_full, documents to data/needles_many. Every run saves after each document
# and skips what is already saved, so after a stop run the same command again.
set -u
cd "$(dirname "$0")/../.."

SMOKE="${1:-}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
DOCS="${DOCS:-50}"
DATA=data/needles_many
OUT=results/many_full
RECAL=members/samruddhi/calibration/llama31_8b_stats_trainsplit.pt
LENGTHS="16384 32768"
LIMIT=""
if [ "$SMOKE" = "smoke" ]; then LENGTHS="16384"; OUT=results/smoke/many_full; LIMIT="--per-task 2"; fi
FAILED=0

run() {
    echo "=== $(date '+%a %H:%M') python $*"
    python "$@" || { echo "!!! FAILED: python $*"; FAILED=$((FAILED + 1)); }
}
many() {   # many <length> <args...>
    local length="$1"; shift
    run harness/run_needles.py --model "$MODEL" --length "$length" --data-dir "$DATA" --tasks many $LIMIT \
        --output-dir "$OUT" "$@"
}

python - <<'PY'
from importlib.metadata import version
import torch
print("torch", torch.__version__, "| transformers", version("transformers"), "| kvpress", version("kvpress"),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if not torch.__version__.startswith("2.7.1"):
    print("!!! torch is not 2.7.1. Timing will not match the team's other runs. Stop and reinstall with the pinned line.")
PY
[ -f "$RECAL" ] || echo "!!! $RECAL is missing: git pull first. The recalibrated TriAttention run will fail."

for length in $LENGTHS; do
    [ -f "$DATA/needles_${length}.jsonl" ] || run harness/needles.py --length "$length" --tasks many \
        --per-task "$DOCS" --tokenizer "$MODEL" --out-dir "$DATA"

    many "$length" --press none
    for press in restorekv kvzip snapkv rdkv; do
        many "$length" --press "$press" --compression-ratio 0.9
    done
    # TriAttention with the train-split calibration (the main setup), then with the original one.
    many "$length" --press triattention --compression-ratio 0.9 --triattention-stats "$RECAL"
    many "$length" --press triattention --compression-ratio 0.9 --out-tag _oldcal
    # A question-aware method: compress with the first question, then answer all 16.
    many "$length" --press snapkv --compression-ratio 0.9 --compress-with-first-question
    # The best configurations of point 1: packed to 10% of the document cache in measured bytes.
    many "$length" --press restorekv --pack-bits 4 --memory-budget 0.1
    many "$length" --press kvzip --pack-bits 4 --memory-budget 0.1
    # Quantization without eviction.
    many "$length" --press turboquant_mse_3bit
    # ResidualKV runs on the authors' code.
    run members/charvee/run_residualkv_needles.py --model "$MODEL" --length "$length" --data-dir "$DATA" \
        --tasks many $LIMIT --output-dir "$OUT"
done

echo "=== $(date '+%a %H:%M') finished: many_full ${SMOKE} with $FAILED failed run(s)"
sha256sum "$DATA"/needles_*.jsonl 2>/dev/null
