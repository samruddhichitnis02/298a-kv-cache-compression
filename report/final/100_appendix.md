# Appendix A: Code and Data

The code, the result files and the sources of this report are larger than 3 MB, so they are provided as a repository.

| **Item** | **Location** |
|----|----|
| Code, result files and report sources | <https://github.com/aneessaheba/298a-kv-cache-compression>, branch main as of December 7, 2026. Report sources are in report/final, assembled by report/build_final_report.py |
| Task tracking | <https://linear.app/samruddhi-chitnis/project/kv-cache-optimization-team-6-b53104cbb094> |
| Raw data | LongBench v1, public release on Hugging Face (zai-org/LongBench); downloaded by the scripts in Data_pipeline |
| Processed data and splits | Rebuilt from the raw archive by the steps below; split ID lists, the manifest and checksums are in Data_pipeline/processed_longbench |
| Cloud warehouse | Snowflake database TEAM6, schema LONGBENCH; loaded by the Airflow DAG in Data_pipeline/airflow |
| Model weights | meta-llama/Llama-3.1-8B-Instruct on Hugging Face, under the Llama 3.1 Community License |

**Where things are in the repository.**

| **Folder** | **Content** |
|----|----|
| Data_pipeline | Extraction, cleaning, transformation, splits, warehouse, Airflow DAG |
| harness | Shared loader, scorer, runners, packed cache store, serving driver, adaptive rule |
| members | Each member's method code, run scripts and logs |
| results | One result file per run, and the scripts that regenerate the comparison tables |
| report | The sections and figures of this report and the script that assembles it |

**To rebuild the processed data.** (1) Run Data_pipeline/Scripts/02_LongBench_Data_Preprocessing.ipynb, which downloads LongBench, cleans it, builds the prompts and writes the processed file. (2) Run `python Data_pipeline/Scripts/03_make_test_split.py` to write the split ID lists. (3) Run `python Data_pipeline/Scripts/04_build_warehouse.py` to build the local warehouse and run the 94 checks. The checksum of the validation file is compared with the value pinned in the manifest. The Airflow DAG in Data_pipeline/airflow runs the same steps and loads Snowflake.

**To reproduce a table.** Clone the repository and run `python results/comparison/compare_methods.py`; it reads the stored result files and rewrites the comparison tables of Section 4.7. Running a method again needs a GPU with 32 GB and access to the model weights; `harness/TOOLS.md` gives one command per experiment.
