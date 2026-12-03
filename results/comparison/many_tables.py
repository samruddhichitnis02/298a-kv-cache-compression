"""Tables for review point 4: many questions from one compressed cache.

    python results/comparison/many_tables.py

Reads results/many_full (50 needle documents, 16 questions each, at 16K and 32K tokens), results/many_budget
(the same documents at smaller byte budgets) and results/many_real (53 LongBench documents that come with
4 to 15 questions each), and writes results/comparison/MANY.md. Differences are paired over documents, with
a 95% bootstrap interval (4,000 resamples, fixed seed; for the real documents resampled within each task).
"""

import json
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL = "Llama-3.1-8B-Instruct_"
LENGTHS = (16384, 32768)
REAL_TASKS = ("narrativeqa", "qmsum")
# name in the file, label, how the memory figure is to be read
NEEDLE_ROWS = [
    ("none_0.0", "Full cache"),
    ("restorekv_budget0.1_pack4", "RestoreKV, evict + 4-bit, 10% budget"),
    ("kvzip_budget0.1_pack4", "KVzip, evict + 4-bit, 10% budget"),
    ("turboquant_mse_3bit_0.0", "TurboQuant, MSE 3-bit"),
    ("restorekv_0.9", "RestoreKV, ratio 0.9"),
    ("kvzip_0.9", "KVzip, ratio 0.9"),
    ("residualkv_0.9", "ResidualKV, ratio 0.9"),
    ("snapkv_0.9_firstq", "SnapKV, compressed with the first question"),
    ("rdkv_0.9", "RDKV, ratio 0.9"),
    ("triattention_0.9_oldcal", "TriAttention, original calibration"),
    ("snapkv_0.9", "SnapKV, ratio 0.9"),
    ("triattention_0.9", "TriAttention, train-split calibration"),
]
REAL_ROWS = [row for row in NEEDLE_ROWS if row[0] != "triattention_0.9_oldcal"]
BUDGET_ROWS = [("budget0.1_pack4", "4-bit, 10%"), ("budget0.05_pack4", "4-bit, 5%"), ("budget0.025_pack4", "4-bit, 2.5%"),
               ("budget0.05_pack2", "2-bit, 5%"), ("0.95", "Eviction only, 5%")]
# Memory the run really held for the document. These runs apply their compression to a cache that stays at
# full size: KVzip, RestoreKV and RDKV hide pairs with masks, TurboQuant keeps a decoded copy.
SIMULATED = {"restorekv_0.9", "kvzip_0.9", "rdkv_0.9", "restorekv_0.95", "kvzip_0.95", "turboquant_mse_3bit_0.0"}
# Earlier runs with one question per document, for the cross-check on the real documents.
PER_RECORD = {
    "none_0.0": "results/longbench/Llama-3.1-8B-Instruct_none_0.0.jsonl",
    "restorekv_0.9": "results/restorekv/longbench/Llama-3.1-8B-Instruct_restorekv_0.9.jsonl",
    "kvzip_0.9": "results/restorekv/longbench/Llama-3.1-8B-Instruct_kvzip_0.9.jsonl",
    "snapkv_0.9": "results/restorekv/longbench/Llama-3.1-8B-Instruct_snapkv_0.9.jsonl",
    "rdkv_0.9": "results/rdkv/longbench/Llama-3.1-8B-Instruct_rdkv_0.9.jsonl",
    "triattention_0.9": "results/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_0.9.jsonl",
    "turboquant_mse_3bit_0.0": "members/vedant/results/sem1/fixed/Llama-3.1-8B-Instruct_turboquant_mse_3bit_0.0.jsonl",
    "residualkv_0.9": "results/residualkv/longbench/Llama-3.1-8B-Instruct_residualkv_0.9.jsonl",
}


def mean(values):
    return sum(values) / len(values)


def load(folder, name):
    rows = [json.loads(line) for line in open(REPO / "results" / folder / f"{MODEL}{name}.jsonl") if line.strip()]
    assert not any(r["oom"] for r in rows), name
    return {r["id"]: r for r in rows}


def doc_score(row):
    return mean(row["scores"])


def interval(groups, resamples=4000):
    """Mean over groups of the mean difference, x100, with a 95% interval; documents are resampled within a group."""
    estimate = lambda g: 100 * mean([mean(v) for v in g.values()])   # noqa: E731
    rng = random.Random(0)
    draws = sorted(estimate({k: [rng.choice(v) for _ in v] for k, v in groups.items()}) for _ in range(resamples))
    return estimate(groups), draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]


def paired(a, b, by_task=False):
    assert set(a) == set(b)
    groups = defaultdict(list)
    for key in a:
        groups[a[key]["task"] if by_task else "all"].append(doc_score(a[key]) - doc_score(b[key]))
    return interval(groups)


def signed(triple):
    return f"{triple[0]:+.1f} ({triple[1]:+.1f} to {triple[2]:+.1f})"


def share(run, name):
    """Memory held for the document, as a share of the full document cache."""
    if name in SIMULATED:
        return "100% (nothing freed)"
    value = 100 * mean([r["document_cache_share_measured"] for r in run.values()])
    return f"{value:.1f}%"


def seconds(row, count):
    return (row["prefill_s"] + row["pack_s"] + sum(q["first_token_s"] + q["decode_s"]
                                                  for q in row["question_timings"][:count])) / count


def needles(md):
    for length in LENGTHS:
        runs = {name: load("many_full", f"{length}_{name}") for name, _ in NEEDLE_ROWS}
        full = runs["none_0.0"]
        assert all(set(r) == set(full) and all(len(x["scores"]) == 16 for x in r.values()) for r in runs.values())
        md += [f"### {length:,} tokens, {len(full)} documents, 16 questions each", "",
               "| Configuration | Memory held | Score, 16 questions | Minus full cache | First question | "
               "Documents with all 16 right | Seconds per question, 1 / 16 asked |", "|---|---|---|---|---|---|---|"]
        for name, label in NEEDLE_ROWS:
            run = runs[name]
            score = 100 * mean([doc_score(r) for r in run.values()])
            first = 100 * mean([r["scores"][0] for r in run.values()])
            every = 100 * mean([min(r["scores"]) for r in run.values()])
            against = "" if name == "none_0.0" else signed(paired(run, full))
            md.append(f"| {label} | {share(run, name)} | {score:.1f} | {against} | {first:.0f} | {every:.0f}% | "
                      f"{mean([seconds(r, 1) for r in run.values()]):.2f} / {mean([seconds(r, 16) for r in run.values()]):.2f} |")
        md.append("")
    md += ["### Does the score fall as more questions are asked?", "",
           "Score on questions 1 to 8, then on questions 9 to 16.", "",
           "| Configuration | 16K | 32K |", "|---|---|---|"]
    for name, label in NEEDLE_ROWS[:7]:
        cells = []
        for length in LENGTHS:
            run = load("many_full", f"{length}_{name}").values()
            cells.append(f"{100 * mean([mean(r['scores'][:8]) for r in run]):.1f} → {100 * mean([mean(r['scores'][8:]) for r in run]):.1f}")
        md.append(f"| {label} | {' | '.join(cells)} |")
    md += ["", "### A cache compressed for one question", "",
           "SnapKV with the first question appended before compressing, against SnapKV compressed without any question.", "",
           "| Length | Compressed with question 1: on question 1 | on questions 2 to 16 | Compressed without a question: all 16 |",
           "|---|---|---|---|"]
    for length in LENGTHS:
        aware = load("many_full", f"{length}_snapkv_0.9_firstq").values()
        blind = load("many_full", f"{length}_snapkv_0.9").values()
        md.append(f"| {length:,} | {100 * mean([r['scores'][0] for r in aware]):.0f} | "
                  f"{100 * mean([mean(r['scores'][1:]) for r in aware]):.1f} | {100 * mean([doc_score(r) for r in blind]):.1f} |")
    md.append("")


def budgets(md):
    md += ["## Smaller byte budgets on the needle documents", "",
           "Points against the full cache on the same 50 documents, at 16K / 32K tokens. The budget is the measured "
           "share of the full document cache; eviction only at 5% is ratio 0.95 at 16 bits.", "",
           "| Setting | RestoreKV | KVzip | RestoreKV minus KVzip |", "|---|---|---|---|"]
    gains = []
    for tag, label in BUDGET_ROWS:
        cells = {"restorekv": [], "kvzip": [], "gap": []}
        for length in LENGTHS:
            full = load("many_full", f"{length}_none_0.0")
            runs = {press: load("many_full" if tag == "budget0.1_pack4" else "many_budget", f"{length}_{press}_{tag}")
                    for press in ("restorekv", "kvzip")}
            for press, run in runs.items():
                if "pack" in tag:
                    measured = mean([r["document_cache_share_measured"] for r in run.values()])
                    assert abs(measured - float(tag.split("_")[0].replace("budget", ""))) < 0.001, (press, tag, measured)
                cells[press].append(signed(paired(run, full)))
            cells["gap"].append(signed(paired(runs["restorekv"], runs["kvzip"])))
        md.append(f"| {label} | {' / '.join(cells['restorekv'])} | {' / '.join(cells['kvzip'])} | {' / '.join(cells['gap'])} |")
    md += ["", "The same 5% of bytes spent two ways: 4-bit minus eviction only.", "",
           "| Method | 16K | 32K |", "|---|---|---|"]
    for press, label in (("restorekv", "RestoreKV"), ("kvzip", "KVzip")):
        gains = [signed(paired(load("many_budget", f"{length}_{press}_budget0.05_pack4"),
                               load("many_budget", f"{length}_{press}_0.95"))) for length in LENGTHS]
        md.append(f"| {label} | {' | '.join(gains)} |")
    md.append("")


def real(md):
    runs = {name: load("many_real", f"32768_{name}") for name, _ in REAL_ROWS}
    full = runs["none_0.0"]
    questions = sum(len(r["scores"]) for r in full.values())
    counts = {task: sum(r["task"] == task for r in full.values()) for task in REAL_TASKS}
    md += ["## Real documents with several questions each", "",
           f"{len(full)} LongBench documents ({counts['narrativeqa']} NarrativeQA stories, {counts['qmsum']} QMSum meetings), "
           f"{questions} questions, 4 to 15 per document. Each document is compressed once and all its questions are "
           "answered from that cache. Scores are the tasks' LongBench metrics (F1 and ROUGE-L), averaged per document, "
           "then per task, then over the two tasks.", "",
           "| Configuration | Memory held | NarrativeQA | QMSum | Average | Minus full cache | Seconds per question |",
           "|---|---|---|---|---|---|---|"]
    table = []
    for name, label in REAL_ROWS:
        run = runs[name]
        assert set(run) == set(full) and all(len(run[k]["scores"]) == len(full[k]["scores"]) for k in full)
        tasks = [100 * mean([doc_score(r) for r in run.values() if r["task"] == task]) for task in REAL_TASKS]
        against = "" if name == "none_0.0" else signed(paired(run, full, by_task=True))
        per_question = mean([seconds(r, len(r["scores"])) for r in run.values()])
        table.append((-mean(tasks), f"| {label} | {share(run, name)} | {tasks[0]:.2f} | {tasks[1]:.2f} | {mean(tasks):.2f} | "
                                    f"{against} | {per_question:.2f} |"))
    md += [line for _, line in sorted(table)]

    def halves(run, first):
        parts = []
        for task in REAL_TASKS:
            rows = [r for r in run.values() if r["task"] == task]
            parts.append(mean([r["scores"][0] for r in rows]) if first else mean([mean(r["scores"][1:]) for r in rows]))
        return 100 * mean(parts)

    md += ["", "First question against the later ones:", "",
           "| Configuration | First question | Later questions |", "|---|---|---|"]
    for name in ("none_0.0", "snapkv_0.9_firstq", "snapkv_0.9", "restorekv_budget0.1_pack4", "kvzip_budget0.1_pack4"):
        md.append(f"| {dict(REAL_ROWS)[name]} | {halves(runs[name], True):.1f} | {halves(runs[name], False):.1f} |")

    md += ["", "### Check against the runs with one question per document", "",
           "Questions that are also in the 800-record validation runs, where every question had its own prefill and "
           "compression. Those runs were done earlier, by different team members.", "",
           "| Configuration | Questions | Identical answers | Score, reused cache | Score, one question per document |",
           "|---|---|---|---|---|"]
    for name, label in REAL_ROWS:
        if name not in PER_RECORD:
            continue
        earlier = {}
        for line in open(REPO / PER_RECORD[name]):
            row = json.loads(line)
            if "record_id" in row and not row.get("oom"):
                earlier[row["record_id"]] = row
        pairs = [(answer, score, earlier[rid]) for r in runs[name].values()
                 for rid, answer, score in zip(r["record_ids"], r["answers"], r["scores"]) if rid in earlier]
        same = sum(answer.strip() == old["prediction"].strip() for answer, _, old in pairs)
        md.append(f"| {label} | {len(pairs)} | {same} | {100 * mean([s for _, s, _ in pairs]):.2f} | "
                  f"{100 * mean([old['score'] for _, _, old in pairs]):.2f} |")
    md.append("")


def main():
    md = ["# Many questions from one compressed cache", "",
          "Generated by `results/comparison/many_tables.py` from `results/many_full`, `results/many_budget` and "
          "`results/many_real`. Llama-3.1-8B-Instruct on an RTX 5090. Every document is compressed once, before any "
          "question, and every question is answered from that cache. Intervals are 95%, paired over documents.", "",
          "## Needle documents", "",
          "Each document holds 16 planted facts and has one question per fact. A question scores 1 if the answer "
          "contains the planted number. Seconds per question share the cost of prefill and compression over the "
          "questions asked.", ""]
    needles(md)
    budgets(md)
    real(md)
    out = REPO / "results/comparison/MANY.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(out.read_text())


if __name__ == "__main__":
    main()
