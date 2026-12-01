"""Two README animations, drawn with Pillow only. Scores come from the result files.

Run inside the lab Docker container with the code at /app/298a-kv-cache-compression; it writes to /app/gifs.
"""
import json
from PIL import Image, ImageDraw, ImageFont

OUT = "/app/gifs"
import os
os.makedirs(OUT, exist_ok=True)
F = lambda n: ImageFont.load_default(size=n)
INK, MUTED, GRID = (31, 41, 51), (91, 102, 117), (217, 222, 229)
ORANGE, PURPLE, GREEN, GREY = (224, 123, 40), (122, 92, 194), (58, 138, 79), (190, 196, 204)


# ---------- 1. how TriAttention works, step by step ----------
words = ["The", "report", "says", "sales", "rose", "by", "12%", "in", "May", "and", "fell", "in", "June", "."]
scores = [9.9, 3.1, 1.2, 6.8, 2.0, 0.8, 2.6, 0.6, 5.9, 0.7, 1.5, 0.9, 9.9, 9.9]
protected = {0, 12, 13}
keep = set(sorted(range(len(words)), key=lambda i: -scores[i])[:6])
W, H, BW, LEFT = 980, 360, 62, 30
steps = [
    "Step 1. The model reads the document and saves every word.",
    "Step 2. TriAttention gives every word a number (made-up numbers).",
    "Step 3. The first and last words always get the top number.",
    "Step 4. Keep the biggest numbers (here 6 of 14). Delete the rest.",
    "Step 5. Now the question is asked, using only the kept words.",
]


def frame(step, grow=1.0):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((W / 2, 28), "How TriAttention decides which words to keep", fill=INK, font=F(22), anchor="mm")
    d.text((LEFT, 62), steps[step], fill=INK, font=F(17))
    for i, wd in enumerate(words):
        x = LEFT + i * (BW + 4)
        gone = step >= 3 and i not in keep
        if step >= 1 and not gone:
            s = 9.9 if (step >= 2 and i in protected) else scores[i]
            if step == 2 and i in protected:
                s = scores[i]
            h = s * 11 * (grow if step == 1 else 1)
            color = PURPLE if (step >= 2 and i in protected) else ORANGE
            d.rectangle([x + 16, 215 - h, x + BW - 16, 215], fill=color)
        box = GRID if gone else (GREEN if step >= 3 else GRID)
        fill = (250, 250, 250) if gone else ((232, 243, 234) if step >= 3 else (243, 245, 248))
        d.rounded_rectangle([x, 222, x + BW, 256], radius=5, fill=fill, outline=box, width=2)
        d.text((x + BW / 2, 239), "" if gone else wd, fill=INK, font=F(15), anchor="mm")
    if step == 4:
        d.text((LEFT, 290), "Question: In which month did sales rise?", fill=INK, font=F(17))
        d.text((LEFT, 318), "The words left are: The report sales May June .  ->  the model can still answer: May", fill=GREEN, font=F(16))
    return im


frames, durations = [], []
frames.append(frame(0)); durations.append(1800)
for g in [0.25, 0.5, 0.75, 1.0]:
    frames.append(frame(1, g)); durations.append(250)
durations[-1] = 1800
frames.append(frame(2)); durations.append(2000)
frames.append(frame(3)); durations.append(2200)
frames.append(frame(4)); durations.append(3500)
frames[0].save(f"{OUT}/how_it_works.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)


# ---------- 2. keeping fewer words: memory and score ----------
base = "/app/298a-kv-cache-compression/results"
full = json.load(open(f"{base}/longbench/Llama-3.1-8B-Instruct_none_0.0.summary.json"))["scores"]["average"]
new = {r: json.load(open(f"{base}/triattention/longbench_trainsplit_calibration/Llama-3.1-8B-Instruct_triattention_{r}.summary.json"))["scores"]["average"] for r in ["0.75", "0.8", "0.9", "0.95"]}
old = {r: json.load(open(f"{base}/triattention/longbench/Llama-3.1-8B-Instruct_triattention_{r}.summary.json"))["scores"]["average"] for r in ["0.75", "0.8", "0.9", "0.95"]}
settings = [("No compression", 100, full, full)] + [(f"Keep {k}%", k, old[r], new[r]) for r, k in zip(["0.75", "0.8", "0.9", "0.95"], [25, 20, 10, 5])]
W2, H2 = 820, 430
frames = []
for label, pct, so, sn in settings:
    im = Image.new("RGB", (W2, H2), "white")
    d = ImageDraw.Draw(im)
    d.text((W2 / 2, 28), "Keeping fewer words: memory goes down, and so does the score", fill=INK, font=F(20), anchor="mm")
    d.text((40, 62), label, fill=INK, font=F(26))
    d.text((40, 98), f"{pct} out of every 100 saved words are kept", fill=MUTED, font=F(16))
    for i in range(100):
        r_, c_ = divmod(i, 10)
        x, y = 40 + c_ * 30, 130 + r_ * 28
        d.rounded_rectangle([x, y, x + 24, y + 22], radius=3, fill=ORANGE if i < pct else (236, 239, 243))
    # score bars
    bx = 400
    d.text((bx, 140), "Average score (out of 100)", fill=INK, font=F(17))
    for j, (name, val, color) in enumerate([("No compression", full, GREY), ("Old calibration", so, (59, 111, 182)), ("New calibration", sn, ORANGE)]):
        y = 180 + j * 70
        d.text((bx, y), name, fill=MUTED, font=F(15))
        d.rectangle([bx, y + 22, bx + val * 7, y + 52], fill=color)
        d.text((bx + val * 7 + 8, y + 37), f"{val:.1f}", fill=INK, font=F(17), anchor="lm")
    d.text((40, 410), "Scores are real results from our 800 test documents.", fill=MUTED, font=F(13))
    frames.append(im)
frames[0].save(f"{OUT}/keeping_fewer_words.gif", save_all=True, append_images=frames[1:], duration=[2200] * len(frames), loop=0)
print("done")
