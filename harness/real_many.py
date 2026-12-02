"""Many questions per cache on real documents: LongBench documents that come with several questions.

The needle documents (harness/needles.py) are synthetic. In LongBench, NarrativeQA and QMSum ask several
questions about the same story or meeting, so those documents give the same test on real text and real
questions: compress the document once, answer every question from that one cache, score each answer with
the task's LongBench metric.

    python harness/real_many.py                                      # writes data/real_many/needles_32768.jsonl
    python harness/run_needles.py --length 32768 --data-dir data/real_many --tasks narrativeqa,qmsum \
        --press kvzip --compression-ratio 0.9 --output-dir results/many_real

The file has the format of the needle documents, so harness/run_needles.py and the ResidualKV runner read
it unchanged; 32768 in the name is the prompt limit of the processed LongBench records, not the length of
each document. Records of all three splits are used: nothing is fitted here.

A document's questions share one copy of the document. Where a long prompt was shortened in the middle,
the cut depends slightly on the question's length, so the copy used is the one from the document's first
record; for the other questions it can differ by a few tokens from the per-record LongBench runs.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import longbench

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data" / "processed_longbench" / "processed_longbench.jsonl"
OUT_DIR = REPO / "data" / "real_many"
LENGTH = 32768
TASKS = ("narrativeqa", "qmsum")


def build(records, tasks=TASKS, min_questions=4, max_questions=16):
    """One example per document with at least `min_questions` questions, in record_id order."""
    groups = defaultdict(list)
    for record in records:
        if record["task"] in tasks:
            groups[(record["task"], record["context"])].append(record)
    examples, index = [], defaultdict(int)
    for (task, _), group in sorted(groups.items(), key=lambda item: (item[0][0], min(r["record_id"] for r in item[1]))):
        group = sorted(group, key=lambda r: r["record_id"])[:max_questions]
        if len(group) < min_questions:
            continue
        context = longbench.split_prompt(group[0])[0]
        questions = [{"question": longbench.split_prompt(r)[1], "answer_prefix": "", "answers": r["answers"],
                      "record_id": r["record_id"], "split": r.get("split")} for r in group]
        examples.append({"id": f"real_{task}_{index[task]}", "task": task, "longbench_task": task, "length": LENGTH,
                         "context": context, "questions": questions,
                         "max_new_tokens": longbench.MAX_NEW_TOKENS[task]})
        index[task] += 1
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--min-questions", type=int, default=4)
    parser.add_argument("--max-questions", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.source.open(encoding="utf-8") if line.strip()]
    examples = build(records, tuple(args.tasks.split(",")), args.min_questions, args.max_questions)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"needles_{LENGTH}.jsonl"
    with out_file.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(json.dumps(example, ensure_ascii=False) + "\n")
    by_task = defaultdict(list)
    for example in examples:
        by_task[example["task"]].append(len(example["questions"]))
    for task, counts in by_task.items():
        print(f"{task:12s} {len(counts)} documents, {sum(counts)} questions ({min(counts)} to {max(counts)} per document)")
    print(f"saved {out_file}  sha256 {hashlib.sha256(out_file.read_bytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
