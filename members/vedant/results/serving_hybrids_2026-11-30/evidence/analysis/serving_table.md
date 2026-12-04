# Serving measurements

Status: ready_for_review. 100 records per method.

| Method | Complete / expected | OOM | Prefill s | Pack s | TTFT s | Decode tok/s | Resident cache GB | Peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| full | 100/100 | 0 | 1.113 | 0.000 | 1.188 | 42.658 | 1.501 | 24.086 |
| kvzip_pack4 | 100/100 | 0 | 5.260 | 0.089 | 5.470 | 14.523 | 0.150 | 24.086 |
| none_pack4 | 100/100 | 0 | 1.114 | 0.094 | 1.330 | 15.415 | 0.469 | 24.086 |
| snapkv_pack2 | 100/100 | 0 | 1.161 | 0.077 | 1.334 | 17.634 | 0.150 | 22.126 |
| rdkv_packed | 100/100 | 0 | 3.506 | 0.000 | 3.591 | 30.313 | 1.501 | 24.217 |

Each cell averages per-record medians; failures remain in the coverage and quality accounting.
Resident cache bytes and codec forecasts are different quantities. Capacity is not measured concurrency.

- full: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.0, 'ci95_s': [0.0, 0.0], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- kvzip_pack4: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 4.147007743239774, 'ci95_s': [3.427550054359599, 4.905963159229104], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- none_pack4: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.0007138791599936667, 'ci95_s': [-0.0003680129001077148, 0.0020463995901081945], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- snapkv_pack2: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.048049579409744185, 'ci95_s': [0.04287494148036785, 0.05351713093969011], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- rdkv_packed: packed codec is measured during prefill; BF16 reconstructed cache remains resident. Paired prefill overhead: {'mean_s': 2.3934206182397246, 'ci95_s': [2.3364473503096086, 2.445993684939749], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
