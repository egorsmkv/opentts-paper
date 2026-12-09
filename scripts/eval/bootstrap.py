"""Bootstrap confidence intervals for the six cloning systems on all 1,198 test sentences.

Usage: python bootstrap.py <out dir> [<extra system> ...]
Two resampling schemes, 10,000 replicates each, the same replicates for every system (paired):
  sent : sentences resampled within each speaker (speaker shares fixed); the unit is the sentence,
         which is shared by all systems, so system differences are paired.
  spk  : two-level; speakers resampled with replacement, then sentences within each drawn speaker;
         shows how much a result depends on the five voices.
Metrics: UTMOS, CER (w2v-bert-v6 and Parakeet v3, pooled), failure rate (CER > 10%), SIM against the
recording of the same sentence. Extra systems (e.g. the re-runs omnivoice_oldstress, higgs_st, firered_st,
and piper, trained on the corpus) are added to the six and enter the paired differences; they must cover every
sentence (grainspeech and robinhad do not). The replicates do not depend on them. Writes out/bootstrap.json.
The published run: python bootstrap.py out omnivoice_oldstress higgs_st firered_st [piper].
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cer import align, norm

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SYSTEMS = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered', 'mova']
B = 10000


def main():
    out = Path(sys.argv[1])
    global SYSTEMS
    SYSTEMS = SYSTEMS + sys.argv[2:]
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    met = {m['id']: m for m in map(json.loads, open(out / 'metrics.jsonl'))}
    ids = [m['id'] for m in meta]
    voice = np.array([VOICES.index(m['voice']) for m in meta])
    ref = {m['id']: norm(m['text']) for m in meta}
    arr = {}
    for s in ['gt'] + SYSTEMS:
        for tag, prefix in (('w2v', 'asr'), ('pk', 'asr2')):
            asr = {Path(a['audio']).stem: a['asr'] for a in map(json.loads, open(out / f'{prefix}_{s}.jsonl'))}
            d = np.array([align(ref[i], norm(asr[i]))[0] for i in ids], float)
            n = np.array([len(ref[i]) for i in ids], float)
            arr[s, f'dist_{tag}'], arr[s, 'len'] = d, n
            arr[s, f'bad_{tag}'] = (d / np.maximum(n, 1) > 0.1).astype(float)
        arr[s, 'utmos'] = np.array([met[i][f'utmos_{s}'] for i in ids])
        if s != 'gt':
            arr[s, 'sim'] = np.array([met[i][f'spk_{s}'] for i in ids])

    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(voice == k) for k in range(len(VOICES))]
    sent = np.stack([np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups]) for _ in range(B)])
    spk = []
    for _ in range(B):
        drawn = rng.integers(len(groups), size=len(groups))
        spk.append(np.concatenate([groups[k][rng.integers(len(groups[k]), size=len(groups[k]))] for k in drawn]))

    def stat(s, metric, idx):
        if metric.startswith('cer'):
            tag = metric.split('_')[1]
            return arr[s, f'dist_{tag}'][idx].sum(-1) / arr[s, 'len'][idx].sum(-1)
        return arr[s, metric][idx].mean(-1)

    metrics = ['utmos', 'cer_w2v', 'cer_pk', 'bad_w2v', 'bad_pk', 'sim']
    res = {'B': B, 'point': {}, 'ci': {}, 'diff': {}}
    for s in ['gt'] + SYSTEMS:
        for m in metrics:
            if (s, m) not in arr and not m.startswith('cer'):
                continue
            full = np.arange(len(ids))
            res['point'][f'{s}/{m}'] = float(stat(s, m, full))
            for scheme, idx in (('sent', sent), ('spk', spk)):
                v = np.array([stat(s, m, i) for i in idx]) if scheme == 'spk' else stat(s, m, idx)
                res['ci'][f'{s}/{m}/{scheme}'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    # paired differences between every pair of systems (and against the recordings)
    for a in ['gt'] + SYSTEMS:
        for b in SYSTEMS:
            if a == b:
                continue
            for m in metrics:
                if m == 'sim' and 'gt' in (a, b):
                    continue
                for scheme, idx in (('sent', sent), ('spk', spk)):
                    if scheme == 'spk':
                        d = np.array([stat(a, m, i) - stat(b, m, i) for i in idx])
                    else:
                        d = stat(a, m, idx) - stat(b, m, idx)
                    res['diff'][f'{a}-{b}/{m}/{scheme}'] = [
                        float(np.percentile(d, 2.5)),
                        float(np.percentile(d, 97.5)),
                        float((d > 0).mean()),
                    ]
    json.dump(res, open(out / 'bootstrap.json', 'w'), indent=1)
    for s in ['gt'] + SYSTEMS:
        print(
            f'{s:10s}',
            '  '.join(
                f'{m} {res["point"][f"{s}/{m}"]:.4f} [{res["ci"][f"{s}/{m}/sent"][0]:.4f},{res["ci"][f"{s}/{m}/sent"][1]:.4f}]'
                for m in metrics
                if f'{s}/{m}' in res['point']
            ),
        )


if __name__ == '__main__':
    main()
