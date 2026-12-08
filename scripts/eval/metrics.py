"""UTMOS (predicted MOS) and speaker similarity for out/{gt,<system>...}/<voice>/*.wav.

Usage: python metrics.py <out dir> <SpeechMOS checkout> <system> [<system> ...]
Writes out/xvectors.npz and out/metrics.jsonl: id, voice, utmos_gt, utmos_<system>, spk_<system> (synthesis vs the real recording
of the same sentence), spk_gt (real recording vs another real recording of the same speaker, a ceiling).
UTMOS: UTMOS22 strong learner (SpeechMOS port). Speaker similarity: cosine of WavLM-base-plus-sv x-vectors.
"""

import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def load16(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def main():
    out = Path(sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    systems = sys.argv[3:]
    from hubconf import utmos22_strong
    from transformers import AutoFeatureExtractor, WavLMForXVector

    dev = 'cuda'
    mos = utmos22_strong().to(dev)
    fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
    sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').to(dev).eval()  # pyright: ignore[reportArgumentType]  # transformers types .to() badly

    @torch.inference_mode()
    def utmos(x):
        return float(mos(torch.from_numpy(x)[None].to(dev), 16000).item())

    @torch.inference_mode()
    def xvec(x):
        f = fe(x, sampling_rate=16000, return_tensors='pt').to(dev)
        e = sv(**f).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    # incremental: keep the scores already computed and add the requested systems
    old = {r['id']: r for r in map(json.loads, open(out / 'metrics.jsonl'))} if (out / 'metrics.jsonl').exists() else {}
    emb = dict(np.load(out / 'xvectors.npz')) if (out / 'xvectors.npz').exists() else {}
    by_voice = {}
    for m in meta:
        by_voice.setdefault(m['voice'], []).append(m)
    rows_all = []
    for v, ms in by_voice.items():
        rows = []
        for m in ms:
            i = m['id']
            row = old.get(i, {'id': i, 'voice': v})
            if f'gt/{i}' not in emb:
                g = load16(out / 'gt' / v / f'{i}.wav')
                emb[f'gt/{i}'] = xvec(g).numpy()
                row['utmos_gt'] = utmos(g)
            gt_vec = torch.from_numpy(emb[f'gt/{i}'])
            for sysname in systems:
                f = out / sysname / v / f'{i}.wav'
                if not f.exists():  # systems that do not cover every speaker or sentence
                    continue
                s = load16(f)
                row[f'utmos_{sysname}'] = utmos(s)
                e = xvec(s)
                emb[f'{sysname}/{i}'] = e.numpy()
                row[f'spk_{sysname}'] = float(e @ gt_vec)
            rows.append(row)
        ids = [r['id'] for r in rows]
        for k, r in enumerate(rows):  # ceiling: the same speaker, a different real recording
            r['spk_gt'] = float(emb[f'gt/{ids[k]}'] @ emb[f'gt/{ids[(k + 1) % len(ids)]}'])
        rows_all += rows
        print(v, len(rows), flush=True)
    with open(out / 'metrics.jsonl', 'w') as res:
        for r in rows_all:
            res.write(json.dumps(r) + '\n')
    np.savez(out / 'xvectors.npz', **emb)


if __name__ == '__main__':
    main()
