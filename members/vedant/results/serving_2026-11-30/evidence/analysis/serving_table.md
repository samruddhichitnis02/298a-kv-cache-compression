# Serving measurements

Status: incomplete_or_requires_review. 100 records per method.

| Method | Complete / expected | OOM | Prefill s | Pack s | TTFT s | Decode tok/s | Resident cache GB | Peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| full | 100/100 | 0 | 1.116 | 0.000 | 1.192 | 41.721 | 1.501 | 24.086 |
| snapkv | 100/100 | 0 | 1.158 | 0.000 | 1.201 | 44.428 | 0.150 | 20.309 |
| kvzip | 100/100 | 0 | 5.283 | 0.000 | 5.396 | 19.333 | 1.665 | 24.086 |
| restorekv | 100/100 | 0 | 5.349 | 0.000 | 5.455 | 19.161 | 1.502 | 24.128 |
| rdkv | 100/100 | 0 | 2.248 | 0.000 | 2.340 | 28.097 | 1.501 | 24.217 |
| triattention | 100/100 | 0 | 4.818 | 0.000 | 4.857 | 48.868 | 0.150 | 20.310 |
| restorekv_pack4 | 100/100 | 0 | 5.330 | 0.086 | 5.539 | 14.224 | 0.150 | 24.128 |
| turboquant_mse_3bit | 100/100 | 0 | 1.652 | 0.000 | 1.727 | 43.463 | 1.501 | 24.086 |

Each cell averages per-record medians; failures remain in the coverage and quality accounting.
Resident cache bytes and codec forecasts are different quantities. Capacity is not measured concurrency.

- full: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.0, 'ci95_s': [0.0, 0.0], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- snapkv: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 0.04197772462002376, 'ci95_s': [0.03691013166002904, 0.04745778751997932], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- kvzip: hidden tokens remain resident. Paired prefill overhead: {'mean_s': 4.166730935019973, 'ci95_s': [3.449516306500004, 4.923694898479953], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- restorekv: hidden tokens remain resident. Paired prefill overhead: {'mean_s': 4.233274816559993, 'ci95_s': [3.50997944868996, 4.995832596369933], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- rdkv: hidden tokens remain resident. Paired prefill overhead: {'mean_s': 1.1318949686800306, 'ci95_s': [1.0765006881100363, 1.19100293512995], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- triattention: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 3.7024594542001115, 'ci95_s': [3.2354816256901087, 4.156996640399984], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- restorekv_pack4: retained cache storage measured, including metadata. Paired prefill overhead: {'mean_s': 4.213996268190098, 'ci95_s': [3.491983006160117, 4.977011114109905], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.
- turboquant_mse_3bit: BF16 reconstructed cache retained; codec size is a forecast, not retained packed storage. Paired prefill overhead: {'mean_s': 0.536313326839977, 'ci95_s': [0.4675468643798877, 0.6048610378295917], 'paired_records': 100, 'resampling_unit': 'record', 'bootstrap_samples': 2000}.

Review items:
- triattention: provisional calibration; obtain team approval before final reporting
