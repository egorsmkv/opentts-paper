"""Check the stress marks of opentts-uk (text_stressed) against the naholos tagger (Mikhailo/naholos-tagger).

For every word with two or more vowels, the tagger gives one score per vowel; a softmax over the word's
vowels turns them into probabilities. We record the probability of the vowel stressed in the dataset
(p_data) and of the tagger's own choice (p_model). A low p_data with a high p_model marks a likely wrong
stress in the dataset. The hybrid prediction of naholos (dictionary for words with one possible stress)
is recorded too.
Usage: python stress_check.py <opentts root with voices/> <out dir>
out/stress_words.jsonl (one line per checked word), printed summary.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import naholos.model as nm
import pyarrow.parquet as pq
from naholos import Naholos
from naholos.text import VOWELS, WORD, marks_of

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    _score = nm.score
    nm.score = lambda *a, **k: _score(*a, **{**k, 'max_batch_bytes': 3000})  # GPU is shared
    hyb = Naholos(mode='hybrid')
    rows = []
    for v in VOICES:
        for s in ('train', 'validation', 'test'):
            for r in pq.read_table(
                root / 'voices' / v / f'{s}.parquet', columns=['audio', 'text_stressed']
            ).to_pylist():
                rows.append((v, s, r['audio']['path'], r['text_stressed']))
    plains, marks = zip(*(marks_of(r[3]) for r in rows))
    scores = hyb._scores(list(plains))
    hybrid = [hyb._one(p, sc) for p, sc in zip(plains, scores)]
    f = open(out / 'stress_words.jsonl', 'w')
    n = Counter()
    for (v, s, path, _), plain, mk, sc, hy in zip(rows, plains, marks, scores, hybrid):
        hplain, hmk = marks_of(hy)
        assert hplain == plain
        for m in WORD.finditer(plain):
            a, b = m.start(), m.end()
            vow = [a + i for i, c in enumerate(m.group(0)) if c in VOWELS]
            if len(vow) < 2:
                continue
            mx = max(sc[i] for i in vow)
            e = [math.exp(sc[i] - mx) for i in vow]
            z = sum(e)
            p = {i: x / z for i, x in zip(vow, e)}
            data = sorted(i for i in mk if a <= i < b)
            model = max(vow, key=lambda i: sc[i])
            hyb_i = sorted(i for i in hmk if a <= i < b)
            n['words'] += 1
            if len(data) != 1:
                n[f'data_marks_{min(len(data), 2)}'] += 1
            rec = {
                'voice': v,
                'split': s,
                'audio': path,
                'word': m.group(0),
                'start': a,
                'data': [i - a for i in data],
                'model': model - a,
                'hybrid': [i - a for i in hyb_i],
                'p_data': round(sum(p[i] for i in data if i in p), 4),
                'p_model': round(p[model], 4),
                'p': [round(p[i], 4) for i in vow],
                'vowels': [i - a for i in vow],
            }
            if len(data) == 1:
                n['agree_model'] += data[0] == model
                n['agree_hybrid'] += data == hyb_i
                n['single'] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(dict(n))
    print('agreement with tagger  %.2f%%' % (100 * n['agree_model'] / n['single']))
    print('agreement with hybrid  %.2f%%' % (100 * n['agree_hybrid'] / n['single']))


if __name__ == '__main__':
    main()
