"""Fréchet Audio Distance of each system against the real recordings, per speaker and pooled.

Usage: python quality_fad.py <out dir> <embedding cache dir> [<system> ...]
Default systems: the six cloning systems plus grainspeech, robinhad and piper (trained on the corpus); systems
without wavs in out/ are skipped (and nothing is cached for them).
Implementation: fadtk 1.1.0 (Gui et al., ICASSP 2024), model loader EncodecEmbModel('24k') = 'encodec-emb': the
continuous 128-d output of the EnCodec 24 kHz encoder (encodec 0.1.1, bandwidth 12 kbit/s set but irrelevant for the
encoder), 75 frames/s; FAD is computed on frames pooled over the utterances of a set (fadtk's convention).
Audio: soundfile, mono, resampled to 24 kHz with scipy resample_poly (as in metrics.py) instead of fadtk's
torchaudio/sox conversion, which writes converted copies next to the audio; embeddings are cached as float16 (fadtk
does the same) in <embedding cache dir>/<system>.npz, outside out/.
Scores, for every (system, speaker) and pooled over speakers, on the sentences the system covers; the reference set is
the recordings of the same sentences:
  fad     : FAD on all frames (fadtk calc_embd_statistics + calc_frechet_distance);
  fad_inf : FAD-inf (fadtk FrechetAudioDistance.score_inf, defaults steps=25, min_n=500 frames): FAD of random
            frame subsets (with replacement) of the evaluated set at 25 sizes, extrapolated linearly in 1/n to
            n -> infinity; removes the bias from the finite evaluated set, not from the finite reference set.
            numpy is seeded with 0 before each call. fad_inf_r2 is the fit's R^2.
  floor   : the recordings against themselves: the sentences of a speaker split at random (seed 0) into two
            halves, FAD and FAD-inf of one half against the other; the value a system indistinguishable from the
            recordings would get at this sample size.
Frames within an utterance are strongly correlated, so the effective sample size is ~240 utterances per speaker,
not the frame count; FAD-inf corrects the frame-count bias only. Writes out/quality_fad.json.
Incremental: if out/quality_fad.json exists (with the same embedding), its floor and the systems not named on
this run are kept as they are, and the named systems are (re)computed; e.g. `quality_fad.py out cache piper`
adds piper without touching the other entries. Delete the file to recompute the floor.
"""

import json
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SYSTEMS = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered', 'mova', 'grainspeech', 'robinhad', 'piper']


def load24(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(sr, 24000)
    return resample_poly(x, 24000 // g, sr // g).astype(np.float32)


def main():
    import torch
    from fadtk.fad import FrechetAudioDistance, calc_embd_statistics, calc_frechet_distance
    from fadtk.model_loader import EncodecEmbModel

    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    systems = sys.argv[3:] or SYSTEMS
    cache.mkdir(parents=True, exist_ok=True)
    ml = EncodecEmbModel('24k')
    fad = FrechetAudioDistance(ml, audio_load_worker=1, load_model=True)
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    dst = out / 'quality_fad.json'
    prev = json.load(open(dst)) if dst.exists() else {}
    if prev.get('embedding') != ml.name:
        prev = {}

    emb = {}
    for s in ['gt'] + systems:
        f = cache / f'{s}.npz'
        if f.exists():
            emb[s] = dict(np.load(f))
            continue
        emb[s] = {}
        for m in meta:
            p = out / s / m['voice'] / f'{m["id"]}.wav'
            if p.exists():
                emb[s][m['id']] = ml.get_embedding(torch.from_numpy(load24(p))[None, None])
        print(s, len(emb[s]), flush=True)
        if not emb[s]:  # no wavs (yet): skip, and do not cache an empty set
            assert s != 'gt', 'no recordings in out/gt'
            del emb[s]
            continue
        np.savez(f, **emb[s])
    systems = [s for s in systems if s in emb]

    tmp = Path(tempfile.mkdtemp(dir=cache))

    def score(ref_ids, ref_sys, ev_ids, ev_sys):
        r = np.concatenate([emb[ref_sys][i] for i in ref_ids]).astype(np.float32)
        e = np.concatenate([emb[ev_sys][i] for i in ev_ids]).astype(np.float32)
        mu, cov = calc_embd_statistics(r)
        np.savez(tmp / 'ref.npz', **{f'{ml.name}.mu': mu, f'{ml.name}.cov': cov})
        np.save(tmp / 'eval.npy', e)
        np.random.seed(0)
        inf = fad.score_inf(str(tmp / 'ref.npz'), [tmp / 'eval.npy'])
        return {
            'fad': float(calc_frechet_distance(mu, cov, *calc_embd_statistics(e))),
            'fad_inf': float(inf.score),
            'fad_inf_r2': float(inf.r2),
            'n_utt': len(ev_ids),
            'n_frames': len(e),
        }

    res = prev or {'embedding': ml.name, 'floor': {}}
    rng = np.random.default_rng(0)
    for v in [] if prev else VOICES + ['all']:  # the floor is kept from the previous run
        ids = [m['id'] for m in meta if v in ('all', m['voice'])]
        if v == 'all':  # halves drawn within each speaker
            a = [i for w in VOICES for i in res['floor'][w].pop('_a')]
        else:
            a = list(rng.choice(ids, size=len(ids) // 2, replace=False))
        b = [i for i in ids if i not in set(a)]
        res['floor'][v] = score(a, 'gt', b, 'gt') | {'_a': a}
    for v in res['floor']:
        res['floor'][v].pop('_a', None)
    for s in systems:
        res[s] = {}
        for v in VOICES + ['all']:
            ids = [m['id'] for m in meta if v in ('all', m['voice']) and m['id'] in emb[s]]
            if ids:
                res[s][v] = score(ids, 'gt', ids, s)
        print(s, {v: round(r['fad_inf'], 2) for v, r in res[s].items()}, flush=True)
    json.dump(res, open(dst, 'w'), indent=1)


if __name__ == '__main__':
    main()
