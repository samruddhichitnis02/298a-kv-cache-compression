# Local validation — November 25, 2026

120 tests passed; zero failures, errors or skips. See `local_test_results.xml` and `local_validation.json` for the reproducible command, environment and source hashes. Of these, 26 are new serving-audit tests; the remainder cover the existing shared serving/tools and TurboQuant suites.

The new tests exercise native tiny Llama prefill/decoding, four-bit and lossless packed decoding, actual SnapKV/RDKV/TurboQuant presses on a tiny model, BF16 TurboQuant reconstruction probes, immediate EOS, cache cleanup on exceptions, underlying storage/view accounting, packed metadata, strict resume, capacity using resident rather than forecast bytes, paired intervals, partial/mixed/invalid analysis rejection, no-install preflight, and queue failure/archiving behavior. Test-only synthetic rows and mocked queue processes are confined to temporary directories; none are presented as experiment results.

The frozen data hash was verified: 800 development records with all 100 timing IDs present. The smoke selector returns qasper and lcc. The timing subset spans 16 tasks and prompts up to 32,000 tokens. All Python files compile, the launcher passes Bash syntax checks, and runner/controller command-line imports succeed.

Local runtime: Python 3.12, Transformers 5.2.0, kvpress 0.5.5, tokenizers 0.22.2, CPU Torch 2.14.1. This does not validate the lab's Torch build or CUDA kernels. No 8B GPU measurements or production serving claims have been generated. Two non-failing warnings are documented in the JSON record; neither requires changing the lab environment.

The shared `harness/` and method implementations were not edited. The additions are under `members/vedant/serving/`, plus a root Git ignore entry for the runtime queue lock. GitHub has not been updated by this local preparation.

The current repo provides the older TriAttention calibration file. The launcher forces an explicit file/label choice and hashes it; a provisional choice is flagged in the final analysis. The owner should approve or replace it before final reporting. The supplied model/calibration/worker smokes must still run on the reserved RTX 5090.
