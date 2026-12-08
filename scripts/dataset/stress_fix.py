"""Fix stress marks in text_stressed with the naholos tagger (Mikhailo/naholos-tagger).

Only changes the tagger is near-certain about are applied, per word with two or more vowels:
  1. replace: the dataset stresses another vowel than the tagger, the tagger gives its vowel a probability
     >= P_MIN (softmax of its per-vowel scores over the word), and the ukrainian-word-stress dictionary
     allows exactly one stress for the word, the tagger's;
  2. add: the word has no stress mark in the dataset and the tagger gives its vowel a probability >= P_MIN.
Words in SKIP are never touched. Everything else (heteronyms, words the dictionary does not know, lower confidence) is left for manual review.
The letters of the text never change; only U+0301 marks move or are added.
Usage: python stress_fix.py <dataset root with voices/>   (rewrites voices/*/*.parquet in place)
Writes metadata/stress_fixes.jsonl with every change.
"""

import json
import math
import sys
from pathlib import Path

import naholos.model as nm
import pyarrow as pa
import pyarrow.parquet as pq
from naholos import Naholos
from naholos.text import ACUTE, VOWELS, WORD, apply_marks, marks_of

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SPLITS = ['train', 'validation', 'test']
P_MIN = 0.99
# the tagger is confidently wrong on йому (йо́му, norm йому́); його has a wrong dictionary entry (naholos
# overrides it too); тому is a homograph (то́му / тому́)
SKIP = {'йому', 'тому', 'його'}


def main():
    root = Path(sys.argv[1])
    _score = nm.score
    nm.score = lambda *a, **k: _score(*a, **{**k, 'max_batch_bytes': 3000})
    tagger = Naholos(mode='model')
    dic = Naholos(mode='dictionary', disambiguation='plain')
    log = open(root / 'metadata' / 'stress_fixes.jsonl', 'w')
    total = {'replace': 0, 'add': 0}
    for v in VOICES:
        for s in SPLITS:
            path = root / 'voices' / v / f'{s}.parquet'
            t = pq.read_table(path)
            stressed = t.column('text_stressed').to_pylist()
            names = [a['path'] for a in t.column('audio').to_pylist()]
            parsed = [marks_of(x) for x in stressed]
            scores = tagger._scores([p for p, _ in parsed])
            new = []
            for name, _old, (plain, mk), sc in zip(names, stressed, parsed, scores):
                marks = set(mk)
                for m in WORD.finditer(plain):
                    a, b, word = m.start(), m.end(), m.group(0)
                    vow = [a + i for i, c in enumerate(word) if c in VOWELS]
                    if len(vow) < 2 or word.lower() in SKIP:
                        continue
                    mx = max(sc[i] for i in vow)
                    z = sum(math.exp(sc[i] - mx) for i in vow)
                    best = max(vow, key=lambda i: sc[i])
                    p = 1 / z  # softmax probability of the best vowel
                    if p < P_MIN:
                        continue
                    data = {i for i in marks if a <= i < b}
                    if not data:
                        kind = 'add'
                    elif len(data) == 1 and best not in data and dic.single_stress(word) == best - a:
                        kind = 'replace'
                    else:
                        continue
                    before = apply_marks(word, {i - a for i in data}, ACUTE)
                    marks = (marks - data) | {best}
                    total[kind] += 1
                    log.write(
                        json.dumps(
                            {
                                'voice': v,
                                'split': s,
                                'audio': name,
                                'kind': kind,
                                'before': before,
                                'after': apply_marks(word, {best - a}, ACUTE),
                                'p': round(p, 4),
                            },
                            ensure_ascii=False,
                        )
                        + '\n'
                    )
                fixed = apply_marks(plain, marks, ACUTE)
                assert marks_of(fixed)[0] == plain
                new.append(fixed)
            i = t.schema.get_field_index('text_stressed')
            t = t.set_column(i, t.schema.field(i), pa.array(new, pa.string()))
            pq.write_table(t, path, row_group_size=100)
            print(v, s, 'done', flush=True)
    print(total)


if __name__ == '__main__':
    main()
