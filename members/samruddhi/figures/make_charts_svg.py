"""Draw the README charts as plain SVG (standard library only). Numbers are read from the result files.

Usage: python make_charts_svg.py <path to the repository>
"""
import json
import statistics
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = REPO / "members" / "samruddhi" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = REPO / "results"
RATIOS = ["0.75", "0.8", "0.9", "0.95"]
KEEP = {"0.75": "Keep 25%", "0.8": "Keep 20%", "0.9": "Keep 10%", "0.95": "Keep 5%"}
NAMES = {
    "narrativeqa": "Questions about stories", "qasper": "Questions about research papers",
    "multifieldqa_en": "Questions about mixed documents", "hotpotqa": "Questions joining 2 Wikipedia pages",
    "2wikimqa": "Questions joining 2 Wikipedia pages (set 2)", "musique": "Questions joining several facts",
    "gov_report": "Summarize a government report", "qmsum": "Summarize a meeting",
    "multi_news": "Summarize news articles", "trec": "Sort questions into types",
    "triviaqa": "Trivia questions", "samsum": "Summarize a chat",
    "passage_count": "Count the different paragraphs", "passage_retrieval_en": "Find which paragraph",
    "lcc": "Finish a piece of code", "repobench-p": "Finish code in a project",
}
FULL_C, OLD_C, NEW_C, INK, MUTED, GRID = "#8a94a3", "#3b6fb6", "#e07b28", "#1f2933", "#5b6675", "#d9dee5"
FONT = "font-family='Helvetica, Arial, sans-serif'"


def load(path):
    return json.load(open(path))["scores"]


full = load(RES / "longbench" / "Llama-3.1-8B-Instruct_none_0.0.summary.json")
old = {r: load(RES / "triattention" / "longbench" / f"Llama-3.1-8B-Instruct_triattention_{r}.summary.json") for r in RATIOS}
new = {r: load(RES / "triattention" / "longbench_trainsplit_calibration" / f"Llama-3.1-8B-Instruct_triattention_{r}.summary.json") for r in RATIOS}
kv = {r: statistics.mean(json.loads(l)["kv_cache_gb"] for l in open(
    RES / "triattention" / "longbench_trainsplit_calibration" / f"Llama-3.1-8B-Instruct_triattention_{r}.jsonl")) for r in RATIOS}
kv_full = statistics.mean(json.loads(l)["kv_cache_gb"] for l in open(RES / "longbench" / "Llama-3.1-8B-Instruct_none_0.0.jsonl"))


def svg(w, h, body, title):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' {FONT}>"
            f"<rect width='{w}' height='{h}' fill='white'/>"
            f"<text x='{w/2}' y='30' text-anchor='middle' font-size='19' font-weight='bold' fill='{INK}'>{title}</text>"
            + body + "</svg>")


def text(x, y, s, size=13, anchor="start", color=INK, weight="normal"):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;")
    return f"<text x='{x}' y='{y}' font-size='{size}' text-anchor='{anchor}' fill='{color}' font-weight='{weight}'>{s}</text>"


def legend(x, y, items):
    out = ""
    for label, color in items:
        out += f"<rect x='{x}' y='{y-11}' width='14' height='14' rx='2' fill='{color}'/>" + text(x + 20, y, label, 13)
        x += 30 + 7.5 * len(label)
    return out


# 1. Average score: full cache, old calibration, new calibration
def chart_scores():
    w, h, left, top, bottom = 760, 420, 70, 80, 340
    plot_w = w - left - 30
    ymax = 50
    y = lambda v: bottom - (bottom - top) * v / ymax
    body = legend(left, 58, [("First run (old calibration)", OLD_C), ("Redo (new calibration)", NEW_C)])
    for v in range(0, 51, 10):
        body += f"<line x1='{left}' x2='{w-30}' y1='{y(v)}' y2='{y(v)}' stroke='{GRID}'/>" + text(left - 8, y(v) + 4, v, 12, "end", MUTED)
    body += f"<line x1='{left}' x2='{w-30}' y1='{y(full['average'])}' y2='{y(full['average'])}' stroke='{FULL_C}' stroke-width='2' stroke-dasharray='6 4'/>"
    body += text(w - 32, y(full["average"]) - 7, f"No compression: {full['average']:.1f}", 13, "end", MUTED, "bold")
    group = plot_w / 4
    for i, r in enumerate(RATIOS):
        cx = left + group * i + group / 2
        for j, (vals, color) in enumerate([(old, OLD_C), (new, NEW_C)]):
            v = vals[r]["average"]
            bx = cx - 52 + j * 56
            body += f"<rect x='{bx}' y='{y(v)}' width='48' height='{bottom - y(v)}' rx='3' fill='{color}'/>"
            body += text(bx + 24, y(v) - 6, f"{v:.1f}", 13, "middle", INK, "bold")
        body += text(cx, bottom + 22, KEEP[r], 14, "middle", INK, "bold")
    body += text(left, h - 18, "Score out of 100, averaged over 16 kinds of tasks. Higher is better.", 12, "start", MUTED)
    (OUT / "scores_old_vs_new.svg").write_text(svg(w, h, body, "Average score at each setting"), encoding="utf-8")


# 2. Memory used by the saved word list
def chart_memory():
    rows = [("No compression", kv_full, FULL_C)] + [(KEEP[r], kv[r], NEW_C) for r in RATIOS]
    w, h, left, top = 760, 350, 160, 70
    bar_h, gap = 36, 14
    xmax = 1.5
    x = lambda v: left + (w - left - 150) * v / xmax
    body = ""
    for i, (label, v, color) in enumerate(rows):
        yy = top + i * (bar_h + gap)
        body += text(left - 10, yy + bar_h / 2 + 5, label, 14, "end", INK, "bold")
        body += f"<rect x='{left}' y='{yy}' width='{x(v) - left}' height='{bar_h}' rx='3' fill='{color}'/>"
        extra = "" if i == 0 else f"   ({kv_full / v:.0f}x smaller)"
        body += text(x(v) + 8, yy + bar_h / 2 + 5, f"{v:.2f} GB{extra}", 14, "start", INK)
    body += text(left, h - 16, "Average memory for the saved word list of one document (GB). Smaller is better.", 12, "start", MUTED)
    (OUT / "memory_saved.svg").write_text(svg(w, h, body, "How much memory the saved words take"), encoding="utf-8")


# 3. Which tasks the new calibration helped or hurt (average over the 4 settings)
def chart_task_change():
    tasks = [t for t in full if t != "average"]
    diff = {t: statistics.mean(new[r][t] - old[r][t] for r in RATIOS) for t in tasks}
    tasks.sort(key=lambda t: diff[t])
    w, row, top, mid = 840, 30, 75, 716
    h = top + row * len(tasks) + 60
    lo, hi = -60, 10
    x = lambda v: mid + (v / (hi - lo)) * 520 if v >= 0 else mid + (v / (hi - lo)) * 520
    scale = 450 / (hi - lo)
    x = lambda v: mid + v * scale
    body = ""
    for v in range(lo, hi + 1, 10):
        body += f"<line x1='{x(v)}' x2='{x(v)}' y1='{top - 8}' y2='{top + row * len(tasks)}' stroke='{GRID}'/>"
        body += text(x(v), top + row * len(tasks) + 18, f"{v:+d}" if v else "0", 12, "middle", MUTED)
    body += f"<line x1='{x(0)}' x2='{x(0)}' y1='{top - 8}' y2='{top + row * len(tasks)}' stroke='{INK}'/>"
    for i, t in enumerate(tasks):
        yy = top + i * row
        v = diff[t]
        color = "#3a8a4f" if v > 0 else "#c0392b"
        x0, x1 = sorted([x(0), x(v)])
        body += f"<rect x='{x0}' y='{yy + 5}' width='{max(x1 - x0, 1)}' height='{row - 10}' rx='2' fill='{color}'/>"
        body += text(x(lo) - 10, yy + row / 2 + 5, NAMES[t], 13, "end")
        body += text(x(v) + (6 if v >= 0 else -6), yy + row / 2 + 5, f"{v:+.1f}", 12, "start" if v >= 0 else "end", INK, "bold")
    body += text(30, h - 14, "Change in score, new calibration minus old, averaged over the 4 settings. Green = better, red = worse.", 12, "start", MUTED)
    (OUT / "task_change_new_vs_old.svg").write_text(svg(w, h, body, "Where the new calibration helped and where it hurt"), encoding="utf-8")


# 4. The "find which paragraph" task
def chart_paragraph():
    t = "passage_retrieval_en"
    w, h, left, top, bottom = 760, 400, 70, 80, 320
    y = lambda v: bottom - (bottom - top) * v / 100
    body = legend(left, 58, [("First run (old calibration)", OLD_C), ("Redo (new calibration)", NEW_C)])
    for v in range(0, 101, 25):
        body += f"<line x1='{left}' x2='{w-30}' y1='{y(v)}' y2='{y(v)}' stroke='{GRID}'/>" + text(left - 8, y(v) + 4, v, 12, "end", MUTED)
    body += f"<line x1='{left}' x2='{w-30}' y1='{y(full[t])}' y2='{y(full[t])}' stroke='{FULL_C}' stroke-width='2' stroke-dasharray='6 4'/>"
    body += text(w - 32, y(full[t]) + 18, f"No compression: {full[t]:.0f}", 13, "end", MUTED, "bold")
    group = (w - left - 30) / 4
    for i, r in enumerate(RATIOS):
        cx = left + group * i + group / 2
        for j, (vals, color) in enumerate([(old, OLD_C), (new, NEW_C)]):
            v = vals[r][t]
            bx = cx - 52 + j * 56
            body += f"<rect x='{bx}' y='{y(v)}' width='48' height='{max(bottom - y(v), 1)}' rx='3' fill='{color}'/>"
            body += text(bx + 24, y(v) - 6, f"{v:.0f}", 13, "middle", INK, "bold")
        body += text(cx, bottom + 22, KEEP[r], 14, "middle", INK, "bold")
    body += text(left, h - 18, "Task: 30 paragraphs and a summary of one of them. The model must say which paragraph.", 12, "start", MUTED)
    (OUT / "find_the_paragraph.svg").write_text(svg(w, h, body, "The task that changed the most: \"Find which paragraph\""), encoding="utf-8")


# 5. How TriAttention chooses (static picture)
def chart_how():
    words = ["The", "report", "says", "sales", "rose", "by", "12%", "in", "May", "and", "fell", "in", "June", "."]
    scores = [9.9, 3.1, 1.2, 6.8, 2.0, 0.8, 2.6, 0.6, 5.9, 0.7, 1.5, 0.9, 9.9, 9.9]
    protected = {0, 12, 13}
    keep = sorted(range(len(words)), key=lambda i: -scores[i])[:6]
    w, h = 960, 330
    box_w, left = 58, 40
    body = text(left, 62, "1. Every word gets a number (made-up numbers here). The first and last words always get the top number.", 13, "start", MUTED)
    for i, (wd, s) in enumerate(zip(words, scores)):
        xx = left + i * (box_w + 4)
        bar = s * 9
        color = "#7a5cc2" if i in protected else NEW_C
        body += f"<rect x='{xx + 14}' y='{170 - bar}' width='{box_w - 28}' height='{bar}' rx='2' fill='{color}'/>"
        body += f"<rect x='{xx}' y='176' width='{box_w}' height='30' rx='4' fill='#f3f5f8' stroke='{GRID}'/>" + text(xx + box_w / 2, 196, wd, 13, "middle")
        kept = i in keep
        body += f"<rect x='{xx}' y='256' width='{box_w}' height='30' rx='4' fill='{'#e8f3ea' if kept else 'white'}' stroke='{'#3a8a4f' if kept else GRID}' stroke-dasharray='{'0' if kept else '4 3'}'/>"
        body += text(xx + box_w / 2, 276, wd if kept else "", 13, "middle", INK, "bold")
    body += text(left, 244, "2. Keep the words with the biggest numbers (here 6 of 14). Delete the rest. Then the question is asked.", 13, "start", MUTED)
    body += legend(left, 316, [("Always kept (first and last words)", "#7a5cc2"), ("Scored by the formula", NEW_C)])
    (OUT / "how_it_works.svg").write_text(svg(w, h, body, "How TriAttention decides which words to keep"), encoding="utf-8")


chart_scores(); chart_memory(); chart_task_change(); chart_paragraph(); chart_how()
print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
