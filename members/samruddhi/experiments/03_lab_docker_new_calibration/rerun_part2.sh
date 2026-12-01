#!/usr/bin/env bash
# Part 2 of the TriAttention rerun: the four ratios with the train-split calibration.
cd /app/298a-kv-cache-compression
for r in 0.75 0.8 0.9 0.95; do
    echo "=== $(date '+%a %H:%M') ratio $r"
    python harness/run_longbench.py --press triattention --compression-ratio $r \
        --triattention-stats members/samruddhi/calibration/llama31_8b_stats_trainsplit.pt \
        --output-dir results/triattention/longbench_trainsplit_calibration || echo "!!! FAILED ratio $r"
done
echo "=== $(date '+%a %H:%M') ALL_DONE"
