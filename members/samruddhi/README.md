# TriAttention: helping an AI model use less memory

This folder is Samruddhi's part of the Team 6 project. It tests one method, called **TriAttention**, that makes an AI language model use less computer memory when it reads long documents.

Everything here is written so that someone with no technical background can follow it. All the numbers come from our own result files.

---

## 1. The problem, in plain words

- An AI language model (we used one called **Llama-3.1-8B**) reads a document one word at a time.
- For **every word it reads**, it saves some numbers in memory, so it can look back at that word later.
- This saved list is called the **KV cache**. The longer the document, the bigger the list.
- For one of our test documents, the list takes **about 1.36 GB** of memory on average. Long documents need much more.
- The question our team asks: **can we make this list smaller without making the answers much worse?**

## 2. What TriAttention does

TriAttention makes the list smaller by **deleting most of the saved words** and keeping only the ones it thinks matter most.

1. The model reads the whole document.
2. TriAttention gives **every word a number** (a score). A high number means "probably important".
3. The **first 4 words** and the **last 64 words** are always kept.
4. It keeps the words with the **highest numbers** and deletes the rest.
5. Then the question is asked, and the model answers using only the words that are left.

![How TriAttention works, step by step](figures/how_it_works.gif)

The same idea as one still picture:

![How TriAttention decides which words to keep](figures/how_it_works.svg)

**One important detail:** TriAttention decides which words to keep **before it sees the question**. It uses a fixed formula, not the question. This is why it sometimes deletes the exact word the question needs.

### Where the numbers come from: "calibration"

The formula needs a few average numbers about how the model behaves. These are measured **once**, before any test, by letting the model read some text and recording what it does. This step is called **calibration**, and its result is saved in a file. The text used for calibration matters a lot, as you will see below.

### How much we keep

We tested four settings:

| Setting | Words kept | Words deleted |
|:---|:---:|:---:|
| Keep 25% | 25 out of 100 | 75 out of 100 |
| Keep 20% | 20 out of 100 | 80 out of 100 |
| Keep 10% | 10 out of 100 | 90 out of 100 |
| Keep 5% | 5 out of 100 | 95 out of 100 |

---

## 3. What we did, in order

```mermaid
flowchart TD
    A["Step 1: Wrote the TriAttention code<br/>using the authors' formula"] --> B["Step 2: First tests on Windows<br/>short documents worked, long ones crashed"]
    B --> C["Step 3: Found the cause of the crash<br/>and moved to Linux (WSL2)"]
    C --> D["Step 4: First full run, Nov 10<br/>800 documents x 4 settings"]
    D --> E["Step 5: Found a mistake<br/>in the calibration text"]
    E --> F["Step 6: Redid everything with<br/>a better calibration, Nov 25-26"]
```

### Step 1. Writing the code

We took the formula from the TriAttention research paper ([arXiv 2604.04921](https://arxiv.org/abs/2604.04921), with the authors' code at [WeianMao/triattention](https://github.com/WeianMao/triattention)) and put it into our team's shared testing program. The file is `triattention_press.py`.

### Step 2 and 3. The crash, and how we fixed it

- On Windows, short documents worked, but documents of about 32,000 words **crashed the computer** by running out of GPU memory.
- We tried several fixes. None of them was enough.
- **The real cause:** to read a document, the model compares every word with every other word. For 32,000 words, the Windows software tried to build this comparison as one giant table of **about 122 GB**, far more than the 32 GB the graphics card has. The Linux version of the software has a faster method (called **FlashAttention**) that does the same work without building the giant table.
- **The fix:** run on Linux. After that, the longest document needed only about 21 GB, and nothing crashed.

![Why it crashed on Windows and why Linux fixed it](experiments/02_wsl_flashattention_old_calibration/results_out/figures/memory_story.png)

Everything from these early attempts is kept in [`experiments/01_windows_no_flashattention/`](experiments/01_windows_no_flashattention/INDEX.md).

### Step 4. The first full run (Nov 10)

- **800 test documents**, from a standard test collection called **LongBench**.
- The documents cover **16 kinds of tasks**: answering questions about stories, papers and Wikipedia pages; summarizing reports, meetings and chats; finding a paragraph; finishing computer code; and more.
- Each document was tested at all 4 settings: **3,200 tests**.
- Each answer was checked against the correct answer and given a **score from 0 to 100**.

Full details, charts and write-ups: [`experiments/02_wsl_flashattention_old_calibration/`](experiments/02_wsl_flashattention_old_calibration/README.md).

### Step 5. The mistake we found

When we compared our code with the authors' instructions, we found a problem with the **calibration text**:

| | What the authors say to use | What we used on Nov 10 |
|:---|:---|:---|
| Kind of text | Normal, real text | 5 sentences ("The quick brown fox...") repeated over and over |
| Length | About 32,768 words | About 4,096 words |

The authors say clearly **not** to use repeated text. So we expected the first results to be **too low**.

### Step 6. Redoing it with a better calibration (Nov 25-26)

- **New calibration:** 32,768 words of **real documents** (stories, reports, news, papers) that are **not** part of the 800 test documents. Nothing repeated.
- **Same test:** the same 800 documents, the same 4 settings, the same scoring. Only the calibration changed.
- Run on the lab computer (an RTX 5090 graphics card with 32 GB), inside Docker.
- **All 3,200 tests finished.** No crashes, no duplicates, and memory never went above 21 GB.

Full details and logs: [`experiments/03_lab_docker_new_calibration/`](experiments/03_lab_docker_new_calibration/README.md).

---

## 4. What we found

### Finding 1: TriAttention saves a lot of memory

Keeping 5% of the words makes the saved list **about 16 times smaller**.

![How much memory the saved words take](figures/memory_saved.svg)

### Finding 2: but the answers get worse

With no compression, the model scores **47.7** out of 100 on average. Deleting words lowers the score, and deleting more lowers it more.

![Keeping fewer words: memory goes down, and so does the score](figures/keeping_fewer_words.gif)

### Finding 3: the better calibration did NOT raise the average score

We expected the new calibration to help. On average, it did the opposite: the score went **down by 3 to 4 points** at every setting.

![Average score at each setting](figures/scores_old_vs_new.svg)

| Setting | No compression | First run (old calibration) | Redo (new calibration) |
|:---|:---:|:---:|:---:|
| Keep 25% | 47.7 | 38.7 | 35.7 |
| Keep 20% | 47.7 | 37.8 | 34.5 |
| Keep 10% | 47.7 | 33.1 | 30.0 |
| Keep 5% | 47.7 | 31.4 | 27.4 |

### Finding 4: almost all of that drop comes from one task

When we look task by task, most tasks changed only a little. Many got slightly **better**. One task got much worse.

![Where the new calibration helped and where it hurt](figures/task_change_new_vs_old.svg)

The task that got much worse is **"Find which paragraph"**. The model is given 30 paragraphs and a short summary of one of them, and must say which paragraph it was.

![The task that changed the most](figures/find_the_paragraph.svg)

**What went wrong:** with the new calibration, the model answers **"Paragraph 30"** (the last one) almost every time. We checked this in the answers. **Why** it happens is not proven yet. Our best guess: TriAttention always keeps the last words of the document, so if the new calibration makes it keep too few words from the earlier paragraphs, the last paragraph is the one the model can still see best.

**If we leave this one task out**, the old and new calibration score almost the same:

| Setting | Old calibration (15 tasks) | New calibration (15 tasks) | Tasks better / worse with the new one |
|:---|:---:|:---:|:---:|
| Keep 25% | 35.9 | 36.3 | 7 better, 8 worse |
| Keep 20% | 34.7 | 35.5 | 11 better, 4 worse |
| Keep 10% | 31.8 | 31.8 | 10 better, 5 worse |
| Keep 5% | 31.1 | 29.1 | 3 better, 12 worse |

### Finding 5: what TriAttention is good and bad at

- **Good at:** trivia questions, summarizing a chat, and finishing computer code. These stay close to the no-compression score, even when 95% of the words are deleted.
- **Bad at:** questions whose answer is in **one exact sentence**, and finding a specific paragraph. If that sentence is deleted, the answer is gone.

For example, at "Keep 5%" with the new calibration:

| Task | No compression | TriAttention |
|:---|:---:|:---:|
| Trivia questions | 93.2 | 95.3 |
| Finish code in a project | 49.3 | 51.9 |
| Summarize a chat | 49.3 | 43.0 |
| Questions about research papers | 41.6 | 11.4 |
| Find which paragraph | 100.0 | 2.0 |

---

## 5. How it compares with my teammates' methods

Each teammate tested a different method on the same 800 documents. Average scores (higher is better):

| Method | Keep 10% | Keep 5% |
|:---|:---:|:---:|
| No compression | 47.7 | 47.7 |
| RestoreKV | 43.3 | 36.1 |
| RDKV | 42.6 | 38.0 |
| KVzip | 41.6 | 28.3 |
| **TriAttention (old calibration)** | **33.1** | **31.4** |
| **TriAttention (new calibration)** | **30.0** | **27.4** |
| SnapKV | 32.6 | 27.2 |

TriAttention scores lower than most other methods. The other methods' numbers come from the team table in `results/comparison/COMPARISON.md`.

---

## 6. Honest notes

- **The computer setup was different** between the two runs (Linux through WSL2 on Nov 10, the lab computer in Docker on Nov 26, with slightly different software versions). Part of the difference could come from that, not only from the calibration.
- **We used TriAttention differently from its authors.** They delete words again and again *while the model writes a long answer* (mostly for maths problems). We delete words *once*, after the model reads the document, so all team methods are tested the same way. TriAttention may work better in its original setting.
- **We still combine the model's internal "heads" differently from the paper** (we average them; the paper keeps a word if any head wants it). This was not changed in the redo, on purpose, so that only the calibration changed.
- The memory numbers are **calculated** from what is kept, not measured on the graphics card.

## 7. What could be tried next

1. Combine the heads the way the paper does, and test again.
2. Test TriAttention in its original setting: deleting words while the model writes a long answer.
3. Look more closely at why the model picks "Paragraph 30", for example by keeping fewer of the last words.

---

## 8. Where everything is

| Path | What it is |
|:---|:---|
| `triattention_press.py` | The TriAttention method. The team's shared program loads it from here, so it stays at the top. |
| `calibrate_triattention.py` | Makes a calibration file. |
| `chunked_prefill.py` | Feeds long documents in pieces. Also loaded by the shared program. |
| Other `.py` files | Helper scripts used in the experiments. |
| `calibration/llama31_8b_stats.pt` | Old calibration (5 repeated sentences). |
| `calibration/llama31_8b_stats_trainsplit.pt` | New calibration (32,768 words of real documents). |
| `figures/` | The charts and animations on this page, and the scripts that make them. |
| `docs/SAMRUDDHI_REPORT_CHAPTER.md` | Draft report section. |
| `experiments/01_windows_no_flashattention/` | Early tests and the crash investigation. |
| `experiments/02_wsl_flashattention_old_calibration/` | First full run (Nov 10): results, charts, comparison, list of flaws. |
| `experiments/03_lab_docker_new_calibration/` | The redo (Nov 25-26): results, logs, and the run script. |

Team-level copies of the results: `results/triattention/longbench/` (first run) and `results/triattention/longbench_trainsplit_calibration/` (redo).
