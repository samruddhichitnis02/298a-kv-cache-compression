#!/usr/bin/env bash
# Point 4, many questions: two follow-ups to the 50-document run (results/many_full). One session.
#
#   bash harness/sprint/run_many_extra.sh smoke 2>&1 | tee many_extra_smoke.log    # about 35 minutes
#   nohup bash harness/sprint/run_many_extra.sh > many_extra.log 2>&1 &            # about 10 hours
#
# 1. Real documents (results/many_real). LongBench's NarrativeQA and QMSum ask several questions about one
#    story or meeting: 53 documents, 378 questions. Each document is compressed once and all its questions
#    are answered from that cache, scored with the task's LongBench metric. Every method.
# 2. Smaller budgets on the needle documents (results/many_budget). At a 10% budget the 4-bit hybrids score
#    as high as the full cache, so the test cannot tell them apart. This goes down to 5% and 2.5%, with
#    eviction only at 5% for comparison, on the same 50 documents as results/many_full.
#
# Every run saves after each document and skips what is already saved, so after a stop run the same
# command again.
set -u
cd "$(dirname "$0")/../.."

SMOKE="${1:-}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
DOCS="${DOCS:-50}"
NEEDLES=data/needles_many
REAL=data/real_many
OUT_REAL=results/many_real
OUT_BUDGET=results/many_budget
RECAL=members/samruddhi/calibration/llama31_8b_stats_trainsplit.pt
REAL_TASKS=narrativeqa,qmsum
LENGTHS="16384 32768"
LIMIT=""
if [ "$SMOKE" = "smoke" ]; then
    LENGTHS="16384"; OUT_REAL=results/smoke/many_real; OUT_BUDGET=results/smoke/many_budget
    LIMIT="--per-task 1"; LIMIT_NEEDLES="--per-task 2"
fi
FAILED=0

run() {
    echo "=== $(date '+%a %H:%M') python $*"
    python "$@" || { echo "!!! FAILED: python $*"; FAILED=$((FAILED + 1)); }
}
real() {   # real <args...>
    run harness/run_needles.py --model "$MODEL" --length 32768 --data-dir "$REAL" --tasks "$REAL_TASKS" $LIMIT \
        --output-dir "$OUT_REAL" "$@"
}
budget() {   # budget <length> <args...>
    local length="$1"; shift
    run harness/run_needles.py --model "$MODEL" --length "$length" --data-dir "$NEEDLES" --tasks many \
        ${LIMIT_NEEDLES:-} --output-dir "$OUT_BUDGET" "$@"
}

python - <<'PY'
from importlib.metadata import version
import torch
print("torch", torch.__version__, "| transformers", version("transformers"), "| kvpress", version("kvpress"),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if not torch.__version__.startswith("2.7.1"):
    print("!!! torch is not 2.7.1. Timing will not match the team's other runs. Stop and reinstall with the pinned line.")
PY
[ -f "$RECAL" ] || echo "!!! $RECAL is missing: git pull first. The TriAttention run will fail."

# ---- 1. real documents ----
run harness/real_many.py --out-dir "$REAL"
real --press none
for press in restorekv kvzip snapkv rdkv; do
    real --press "$press" --compression-ratio 0.9
done
real --press triattention --compression-ratio 0.9 --triattention-stats "$RECAL"
# A question-aware method: compress with the first question, then answer the others too.
real --press snapkv --compression-ratio 0.9 --compress-with-first-question
real --press restorekv --pack-bits 4 --memory-budget 0.1
real --press kvzip --pack-bits 4 --memory-budget 0.1
real --press turboquant_mse_3bit
run members/charvee/run_residualkv_needles.py --model "$MODEL" --length 32768 --data-dir "$REAL" \
    --tasks "$REAL_TASKS" $LIMIT --output-dir "$OUT_REAL"

# ---- 2. smaller budgets on the needle documents ----
for length in $LENGTHS; do
    [ -f "$NEEDLES/needles_${length}.jsonl" ] || run harness/needles.py --length "$length" --tasks many \
        --per-task "$DOCS" --tokenizer "$MODEL" --out-dir "$NEEDLES"
    for press in restorekv kvzip; do
        budget "$length" --press "$press" --pack-bits 4 --memory-budget 0.05
        budget "$length" --press "$press" --pack-bits 4 --memory-budget 0.025
        budget "$length" --press "$press" --pack-bits 2 --memory-budget 0.05
        budget "$length" --press "$press" --compression-ratio 0.95
    done
done

echo "=== $(date '+%a %H:%M') finished: many_extra ${SMOKE} with $FAILED failed run(s)"
sha256sum "$NEEDLES"/needles_*.jsonl "$REAL"/needles_*.jsonl 2>/dev/null
# The needle documents must be the ones results/many_full used, or the rows cannot be compared.
grep -q 1c514598f9ffb010 <(sha256sum "$NEEDLES/needles_16384.jsonl" 2>/dev/null) \
    || echo "!!! $NEEDLES/needles_16384.jsonl is not the file the 50-document run used (sha256 1c514598f9ffb010...)"
if [ -f "$NEEDLES/needles_32768.jsonl" ]; then
    grep -q 8970131f43c39cf4 <(sha256sum "$NEEDLES/needles_32768.jsonl") \
        || echo "!!! $NEEDLES/needles_32768.jsonl is not the file the 50-document run used (sha256 8970131f43c39cf4...)"
fi
