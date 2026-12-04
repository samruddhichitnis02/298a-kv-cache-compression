# Upstream review before the RestoreKV correction

Checked GitHub at the user's request during the December 3 lab work. Fetched each branch into a separate tracking ref; no main branch was merged or checked out over the acquisition sources.

- Canonical team `main`: [`818814108671dd339f35ba20680c9694e2850c4c`](https://github.com/samruddhichitnis02/298a-kv-cache-compression/commit/818814108671dd339f35ba20680c9694e2850c4c), latest commit about long-document results. It does not yet contain `harness/capacity.py` or `members/vedant/serving/`; the relevant PRs remain open.
- The originally linked `aneessaheba` repo's `main` is older: `0a1460db0553703317fc93357598a2a6142eb983`.
- [PR #132](https://github.com/samruddhichitnis02/298a-kv-cache-compression/pull/132) now points to `89d186a2fb7eec7a3f1dadee7851bc4c48ba0b58`. Its capacity update adds a free-memory/headroom stop and per-session checkpoints. It does not include the nested tokenizer pin or the RestoreKV adapter device preparation required by this lab run.
- The newer upstream capacity stop is a different measurement policy from allocator-limited OOM at 90%. The existing four successful cases use the latter. The continuation preserves that policy; it does not splice results obtained under the newer stop into the same cohort.
- Main's new requirements file matches the lab's Torch 2.7.1 / Transformers 5.2.0 / kvpress 0.5.5 versions. No package replacement is needed for this correction.

The RestoreKV correction follows the already executed A runner: initialize the press/adapter, move model parameters to the original CUDA device, then capture model memory and build document caches. The shared capacity script remains unchanged. Its failure was in model/adapter preparation, not missing main-branch results or model weights.
