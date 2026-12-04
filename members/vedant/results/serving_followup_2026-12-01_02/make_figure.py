"""Regenerate the follow-up figure from the audited A analysis; no GPU needed."""
import json
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
rows = json.loads((base / 'evidence/A_unpack_once/analysis/serving_analysis.json').read_text())['table']
labels = ['Full anchor', 'KVzip 4-bit hold', 'Whole-doc 4-bit hold', 'SnapKV 2-bit hold', 'RestoreKV 4-bit hold']
figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained', sharey=True)
y = list(range(len(rows)))
for ax, key, label in zip(axes[:2], ['ttft_s', 'tokens_per_s'], ['Compute TTFT (s)', 'Decode (tokens/s)']):
    ax.barh(y, [r[key] for r in rows], color='#3376ad')
    ax.set_xlabel(label)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_yticks(y, labels)
axes[0].invert_yaxis()
axes[2].barh(y, [r['resident_document_gb'] for r in rows], label='Steady document', color='#3376ad')
axes[2].barh(y, [r['unpacked_cache_gb'] for r in rows], left=[r['resident_document_gb'] for r in rows], label='Held BF16 copy', color='#e69f00')
axes[2].set_xlabel('Document cache during answering (GB)')
axes[2].legend(loc='upper left', fontsize=8)
axes[2].grid(axis='x', alpha=.2)
axes[2].set_axisbelow(True)
figure.suptitle('Unpack-once measurements: fresh anchor, 100 records, 3 repeats each')
figure.savefig(base / 'unpack_once_tradeoff.png', dpi=180)
svg = base / 'unpack_once_tradeoff.svg'
figure.savefig(svg)
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
plt.close(figure)
