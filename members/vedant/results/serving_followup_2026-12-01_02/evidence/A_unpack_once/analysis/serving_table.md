# Serving measurements

Status: ready_for_review. 100 records per method.

| Method | Complete / expected | OOM | Prefill s | Pack s | TTFT s | Decode tok/s | Resident cache GB | Peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| full | 100/100 | 0 | 1.112 | 0.000 | 1.188 | 41.427 | 1.501 | 24.086 |
| kvzip_pack4_hold | 100/100 | 0 | 5.324 | 0.087 | 5.531 | 29.025 | 0.150 | 24.086 |
| none_pack4_hold | 100/100 | 0 | 1.113 | 0.095 | 1.333 | 41.388 | 0.469 | 24.086 |
| snapkv_pack2_hold | 100/100 | 0 | 1.163 | 0.081 | 1.340 | 43.140 | 0.150 | 22.126 |
| restorekv_pack4_hold | 100/100 | 0 | 5.392 | 0.088 | 5.601 | 28.021 | 0.150 | 24.128 |

Each cell averages per-record medians; failures remain in the coverage and quality accounting.
Resident cache bytes and codec forecasts are different quantities. Capacity is not measured concurrency.

- full: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.0, 'ci95_s': [0.0, 0.0], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- kvzip_pack4_hold: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 4.2117088491682075, 'ci95_s': [3.4933388039776765, 4.972367015127238], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- none_pack4_hold: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.0009321715691476129, 'ci95_s': [-0.00031727695110021157, 0.0024616414385673123], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- snapkv_pack2_hold: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.051050029359175825, 'ci95_s': [0.04560953268810408, 0.057097540928807575], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- restorekv_pack4_hold: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 4.279474721688457, 'ci95_s': [3.5562026901886568, 5.042871263929118], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
