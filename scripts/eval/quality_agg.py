"""Aggregate the quality metrics beyond UTMOS22 (quality.py, quality_ref.py, quality_fad.py).

Usage: python quality_agg.py <out dir>
Reads out/meta.jsonl, out/metrics.jsonl (UTMOS22), out/quality_aes.jsonl, out/quality_utmosv2.jsonl,
out/quality_ref.jsonl, out/quality_fad.json. Writes out/quality.jsonl (one row per sentence, all metrics:
utmos_, utmosv2_, pq_, pc_, ce_, cu_, mcd_, f0rmse_, f0bias_, vuv_<system>) and out/quality.json:
  mean  : per system and speaker (and 'all'): n, mean and normal 95 % CI (1.96 SE, as aggregate.py); the reference
          metrics are 0 for the recordings by definition and are not listed for gt. grainspeech and robinhad cover
          only some speakers/sentences; 'all_<system>' rows give the recordings on the same subset. piper (trained
          on the corpus) covers every sentence and is included once out/ has its scores.
  ci, diff : paired bootstrap for the recordings, the six cloning systems and piper (when present) on the 1198
          sentences, as bootstrap.py:
          B = 10,000, numpy default_rng(0), the same replicates for every system; 'sent' resamples sentences within
          each speaker, 'spk' resamples speakers, then sentences within each drawn speaker (the replicates are
          identical to bootstrap.py's). Means over the sentences with a value (a few F0 RMSE values are missing
          where fewer than 10 aligned frames are voiced in both). diff 'a-b/metric/scheme': [2.5 %, 97.5 %,
          P(a > b)], for every pair of systems (and against the recordings for the reference-free metrics).
  spearman_utt : Spearman correlation across utterances, pooled over systems (gt and the six for the
          reference-free metrics, the six for pairs involving a reference metric), pairwise complete; 'within' is
          the mean of the same correlation computed within each system.
  spearman_sys : Spearman correlation of the system means (gt and the six; the six for reference metrics and FAD).
          piper is not part of either correlation, so the correlations keep their system sets.
  fad   : copied from quality_fad.json.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SIX = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered', 'mova']
EXTRA = ['grainspeech', 'robinhad']  # trained on the corpus, partial coverage: means only
FULL = ['piper']  # trained on the corpus, every sentence: means and the paired bootstrap, when present
FREE = ['utmos', 'utmosv2', 'pq', 'pc', 'ce', 'cu']  # reference-free
REF = ['mcd', 'f0rmse', 'f0bias', 'vuv']  # against the recording of the same sentence
CORR = ['utmos', 'utmosv2', 'pq', 'ce', 'mcd', 'f0rmse', 'vuv']
B = 10000


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), len(x)


def main():
    out = Path(sys.argv[1])
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    ids = [m['id'] for m in meta]
    rows = {i: {'id': i, 'voice': m['voice']} for i, m in zip(ids, meta)}
    for r in map(json.loads, open(out / 'metrics.jsonl')):
        rows[r['id']].update({k: v for k, v in r.items() if k.startswith('utmos_')})
    for f in ('quality_aes.jsonl', 'quality_utmosv2.jsonl', 'quality_ref.jsonl'):
        for r in map(json.loads, open(out / f)):
            rows[r['id']].update(r)
    full = [s for s in FULL if any(f'utmos_{s}' in r for r in rows.values())]
    for s in full:
        assert all(f'utmos_{s}' in r for r in rows.values()), f'{s} must cover every sentence'
    systems = ['gt'] + SIX + EXTRA + full
    keep = {f'{m}_{s}' for m in FREE + REF for s in systems}
    with open(out / 'quality.jsonl', 'w') as res:
        for i in ids:
            res.write(json.dumps({k: v for k, v in rows[i].items() if k in keep or k in ('id', 'voice')}) + '\n')

    def col(m, s, sel=ids):
        return np.array([rows[i].get(f'{m}_{s}', np.nan) for i in sel], float)

    # sanity: coverage and NaNs
    for s in systems:
        for m in FREE + ([] if s == 'gt' else REF):
            x = col(m, s)
            n_file = sum((out / s / rows[i]['voice'] / f'{i}.wav').exists() for i in ids)
            n_val = int(np.isfinite(x).sum())
            # every file has a finite score; only F0 may be missing (too few frames voiced in both)
            assert n_val == n_file or (m in ('f0rmse', 'f0bias') and n_val <= n_file), (s, m, n_val, n_file)

    res = {'B': B, 'mean': {}, 'ci': {}, 'diff': {}}
    for s in systems:
        res['mean'][s] = {}
        for v in VOICES + ['all']:
            sel = [i for i in ids if v in ('all', rows[i]['voice']) and f'utmos_{s}' in rows[i]]
            if not sel:
                continue
            row = {'n': len(sel)}
            for m in FREE + ([] if s == 'gt' else REF):
                mu, c, n = ci(col(m, s, sel))
                row[m], row[f'{m}_ci'] = mu, c
                if n != len(sel):
                    row[f'{m}_n'] = n
            res['mean'][s][v] = row
        if s in EXTRA:  # recordings on the subset the partial system covers
            sel = [i for i in ids if f'utmos_{s}' in rows[i]]
            res['mean']['gt'][f'all_{s}'] = {'n': len(sel)} | {m: ci(col(m, 'gt', sel))[0] for m in FREE}

    # paired bootstrap, replicates as in bootstrap.py
    voice = np.array([VOICES.index(rows[i]['voice']) for i in ids])
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(voice == k) for k in range(len(VOICES))]
    sent = np.stack([np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups]) for _ in range(B)])
    spk = []
    for _ in range(B):
        drawn = rng.integers(len(groups), size=len(groups))
        spk.append(np.concatenate([groups[k][rng.integers(len(groups[k]), size=len(groups[k]))] for k in drawn]))
    weights = {
        'sent': np.stack([np.bincount(r, minlength=len(ids)) for r in sent]).astype(float),
        'spk': np.stack([np.bincount(r, minlength=len(ids)) for r in spk]).astype(float),
    }

    def boot(x, w):
        ok = ~np.isnan(x)
        return (w @ np.where(ok, x, 0)) / (w @ ok)

    seven = ['gt'] + SIX
    reps = {}
    for m in FREE + REF:
        for s in (seven if m in FREE else SIX) + full:
            for scheme, w in weights.items():
                reps[s, m, scheme] = boot(col(m, s), w)
                res['ci'][f'{s}/{m}/{scheme}'] = [float(np.percentile(reps[s, m, scheme], q)) for q in (2.5, 97.5)]
    for m in FREE + REF:
        for a, b in combinations((seven if m in FREE else SIX) + full, 2):
            for scheme in weights:
                d = reps[a, m, scheme] - reps[b, m, scheme]
                res['diff'][f'{a}-{b}/{m}/{scheme}'] = [
                    float(np.percentile(d, 2.5)),
                    float(np.percentile(d, 97.5)),
                    float((d > 0).mean()),
                ]

    # Spearman across utterances, pooled over systems and within systems
    res['spearman_utt'] = {}
    for a, b in combinations(CORR, 2):
        sy = seven if a in FREE and b in FREE else SIX
        xa = np.concatenate([col(a, s) for s in sy])
        xb = np.concatenate([col(b, s) for s in sy])
        ok = ~np.isnan(xa) & ~np.isnan(xb)
        within = []
        for s in sy:
            ya, yb = col(a, s), col(b, s)
            o = ~np.isnan(ya) & ~np.isnan(yb)
            within.append(float(spearmanr(ya[o], yb[o])[0]))  # pyright: ignore[reportArgumentType]
        res['spearman_utt'][f'{a}/{b}'] = {
            'pooled': float(spearmanr(xa[ok], xb[ok])[0]),  # pyright: ignore[reportArgumentType]
            'within': float(np.mean(within)),
            'n': int(ok.sum()),
            'systems': sy,
        }

    # system level
    fad = json.load(open(out / 'quality_fad.json'))
    res['fad'] = fad
    sysmean = {m: {s: res['mean'][s]['all'][m] for s in (seven if m in FREE else SIX)} for m in FREE + REF}
    sysmean['fad_inf'] = {s: fad[s]['all']['fad_inf'] for s in SIX}
    res['system_means'] = sysmean
    res['spearman_sys'] = {}
    for a, b in combinations(CORR + ['fad_inf'], 2):
        sy = [s for s in seven if s in sysmean[a] and s in sysmean[b]]
        r = spearmanr([sysmean[a][s] for s in sy], [sysmean[b][s] for s in sy])[0]
        res['spearman_sys'][f'{a}/{b}'] = {'rho': float(r), 'systems': sy}  # pyright: ignore[reportArgumentType]
    json.dump(res, open(out / 'quality.json', 'w'), indent=1)

    for m in FREE + REF:
        print(m)
        for s in systems:
            if m not in res['mean'][s].get('all', {}):
                continue
            line = '  '.join(
                f'{v[:4]} {res["mean"][s][v][m]:6.3f}'
                for v in VOICES + ['all']
                if v in res['mean'][s] and m in res['mean'][s][v]
            )
            print(f'  {s:11s} {line}')
    print('Spearman (utterances: pooled / within)')
    for k, r in res['spearman_utt'].items():
        print(f'  {k:16s} {r["pooled"]:6.3f} {r["within"]:6.3f}')
    print('Spearman (systems)')
    for k, r in res['spearman_sys'].items():
        print(f'  {k:16s} {r["rho"]:6.3f}')


if __name__ == '__main__':
    main()
