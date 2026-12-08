"""Aggregate the TTS evaluation on the opentts-uk test split.

Usage: python aggregate.py <out dir> <system> [<system> ...]
Reads out/meta.jsonl, out/metrics.jsonl, out/asr_<gt|system>.jsonl, out/xvectors.npz.
Writes out/results.json; prints a table.
CER: w2v-bert-v6 transcript (and, as cer_pk/bad_pk, Parakeet TDT 0.6B v3 from out/asr2_<system>.jsonl) against the text, normalised as in the corpus (work/cer.py);
corpus-level (edit distance summed over utterances / reference characters summed).
SIM: cosine of WavLM-base-plus-sv x-vectors between the synthesis and the real recording of the same
sentence. Bounds: two real recordings of the same speaker (upper), of two different speakers (lower).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cer import align, norm

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']


def ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    out, systems = Path(sys.argv[1]), sys.argv[2:]
    meta = {m['id']: m for m in map(json.loads, open(out / 'meta.jsonl'))}
    met = {m['id']: m for m in map(json.loads, open(out / 'metrics.jsonl'))}
    asr = {}
    for s in ['gt'] + systems:
        asr[s] = {Path(a['audio']).stem: a['asr'] for a in map(json.loads, open(out / f'asr_{s}.jsonl'))}
    asr2 = {
        s: {Path(a['audio']).stem: a['asr'] for a in map(json.loads, open(out / f'asr2_{s}.jsonl'))}
        for s in ['gt'] + systems
        if (out / f'asr2_{s}.jsonl').exists()
    }
    xv = np.load(out / 'xvectors.npz')

    res = {}
    for s in ['gt'] + systems:
        res[s] = {}
        for v in VOICES + ['all']:
            ids = [i for i in meta if (v == 'all' or meta[i]['voice'] == v) and i in asr[s]]
            if not ids:  # system does not cover this speaker
                continue
            dist = ref = 0
            bad = 0
            for i in ids:
                r, h = norm(meta[i]['text']), norm(asr[s][i])
                d = align(r, h)[0]
                dist, ref = dist + d, ref + len(r)
                bad += d / max(len(r), 1) > 0.1
            mos = ci([met[i][f'utmos_{s}'] for i in ids])
            row = {'n': len(ids), 'utmos': mos[0], 'utmos_ci': mos[1], 'cer': dist / ref, 'bad': bad / len(ids)}
            if s in asr2:  # second ASR, Parakeet TDT 0.6B v3
                d2 = [align(norm(meta[i]['text']), norm(asr2[s][i]))[0] for i in ids]
                row['cer_pk'] = sum(d2) / ref
                row['bad_pk'] = sum(d / max(len(norm(meta[i]['text'])), 1) > 0.1 for d, i in zip(d2, ids)) / len(ids)
            if s != 'gt':
                sim = ci([met[i][f'spk_{s}'] for i in ids])
                row.update(sim=sim[0], sim_ci=sim[1])
                row['dur_ratio'] = float(np.median([meta_dur(out, s, i) / meta[i]['duration'] for i in ids]))
            else:
                row['sim'] = float(np.mean([met[i]['spk_gt'] for i in ids]))
            res[s][v] = row

    # recordings on the subset each partial system covers, for a like-for-like 'all' row
    for s in systems:
        ids = [i for i in meta if i in asr[s]]
        if len(ids) == len(meta):
            continue
        dist = ref = bad = 0
        for i in ids:
            r, h = norm(meta[i]['text']), norm(asr['gt'][i])
            d = align(r, h)[0]
            dist, ref, bad = dist + d, ref + len(r), bad + (d / max(len(r), 1) > 0.1)
        mos = ci([met[i]['utmos_gt'] for i in ids])
        res['gt'][f'all_{s}'] = {
            'n': len(ids),
            'utmos': mos[0],
            'utmos_ci': mos[1],
            'cer': dist / ref,
            'bad': bad / len(ids),
            'sim': float(np.mean([met[i]['spk_gt'] for i in ids])),
        }

    # lower bound: real recordings of different speakers
    rng = np.random.default_rng(0)
    by_v = defaultdict(list)
    for i in meta:
        by_v[meta[i]['voice']].append(xv[f'gt/{i}'])
    other = []
    for v in VOICES:
        others = [e for w in VOICES if w != v for e in by_v[w]]
        for e in by_v[v]:
            other.append(float(e @ others[rng.integers(len(others))]))
    res['sim_other_speaker'] = float(np.mean(other))

    json.dump(res, open(out / 'results.json', 'w'), indent=1)
    for s in ['gt'] + systems:
        print(s)
        for v in VOICES + ['all']:
            if v not in res[s]:
                continue
            r = res[s][v]
            print(
                f'  {v:9s} UTMOS {r["utmos"]:.2f}±{r["utmos_ci"]:.2f}  CER {100 * r["cer"]:5.2f}% / {100 * r.get("cer_pk", 0):5.2f}%  '
                f'CER>10% {100 * r["bad"]:4.1f}%  SIM {r["sim"]:.3f}'
                + (f'  dur {r["dur_ratio"]:.2f}' if 'dur_ratio' in r else '')
            )
    print('SIM different speakers', round(res['sim_other_speaker'], 3))


_DUR = {}


def meta_dur(out, s, i):
    if s not in _DUR:
        f = out / ('meta.jsonl' if s == 'mova' else f'meta_{s}.jsonl')  # synth.py writes mova to meta.jsonl
        _DUR[s] = {m['id']: m['synth_duration'] for m in map(json.loads, open(f))}
    return _DUR[s][i]


if __name__ == '__main__':
    main()
