# Point 4: long documents

From the result files in `results/long`.

| Length | Method | Documents | Out of memory | Score | Against full cache | Peak GPU (GB) |
|---|---|---|---|---|---|---|
| 32768 | Full cache | 80 | 0 | 98.8 | +0.0 | 22.5 |
| 32768 | KVzip | 80 | 0 | 94.4 | -4.4 | 22.5 |
| 32768 | RDKV | 80 | 0 | 61.9 | -36.9 | 24.4 |
| 32768 | RestoreKV | 80 | 0 | 97.5 | -1.2 | 22.5 |
| 32768 | SnapKV | 80 | 0 | 15.6 | -83.1 | 20.4 |
| 32768 | TriAttention | 80 | 0 | 5.3 | -93.4 | 20.4 |
| 65536 | Full cache | 80 | 0 | 99.4 | +0.0 | 28.7 |
| 65536 | KVzip | 80 | 0 | 87.5 | -11.9 | 28.7 |
| 65536 | RestoreKV | 80 | 0 | 91.2 | -8.1 | 28.7 |
| 65536 | SnapKV | 80 | 0 | 15.9 | -83.4 | 24.7 |
| 65536 | TriAttention | 80 | 0 | 14.7 | -84.7 | 24.7 |

