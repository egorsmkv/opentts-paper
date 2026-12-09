"""Reference-based metrics: each synthesis against the real recording of the same sentence by the same speaker.

Usage: python quality_ref.py <out dir> [<system> ...]
Default systems: the six cloning systems plus grainspeech, robinhad and piper (trained on the corpus); a sentence
enters only where both the synthesis and the recording exist. The recording against itself is 0 by definition and is not computed (two
different real recordings of a speaker never share a sentence, so there is no real-vs-real counterpart).
Writes out/quality_ref.jsonl: id, voice, mcd_<system>, f0rmse_<system>, f0bias_<system>, vuv_<system>.
Incremental, as quality.py: if out/quality_ref.jsonl exists, its rows keep their values and only the (sentence,
system) pairs without an mcd_<system> value are computed (delete the file to recompute everything); the
recipe is deterministic, so this gives the same values as a full run.

Recipe (pyworld 0.3.5, pysptk 1.0.1, librosa 1.0.1, numpy 2.5, scipy 1.18):
- audio mixed to mono, resampled to 22.05 kHz with scipy resample_poly (recordings are 48 kHz, the cloning
  systems 24 kHz, grainspeech, robinhad and piper 22.05 kHz), float64;
- silence at the edges trimmed identically for both signals: RMS in 220-sample (10 ms) non-overlapping frames,
  keep from the first to the last frame within 40 dB of the loudest frame (the corpus trimming criterion);
- WORLD analysis, frame period 5 ms: F0 from dio + stonemask with a per-speaker range (F0_RANGE below, chosen
  from the 0.5-99.5 % percentiles of the recordings' F0); spectral envelope from cheaptrick (default f0_floor 71 Hz,
  FFT size 1024);
- mel-cepstrum: pysptk sp2mc, order 24 (c0..c24), all-pass constant alpha 0.455 (pysptk mcepalpha(22050));
- alignment: DTW (librosa.sequence.dtw, Euclidean cost, standard symmetric steps, no band) on c1..c24 of all
  trimmed frames; the same path is used for every metric;
- MCD (dB) = mean over the path of 10/ln10 * sqrt(2 * sum_{d=1..24} (c_d - c'_d)^2), c0 (energy) excluded;
- F0 RMSE (cents) = sqrt(mean over path pairs voiced in both of (1200 log2(F0_syn / F0_rec))^2); f0bias is the
  mean of the same difference (positive = synthesis higher);
- V/UV error = share of path pairs whose voicing decisions (F0 > 0) differ.
"""

import json
import os
import sys
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SYSTEMS = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered', 'mova', 'grainspeech', 'robinhad', 'piper']
SR = 22050
FP = 5.0  # WORLD frame period, ms
ORDER, ALPHA = 24, 0.455
# kateryna, tetiana: female; lada: female, high; mykyta, oleksa: male
F0_RANGE = {'kateryna': (80, 450), 'lada': (100, 600), 'mykyta': (50, 300), 'oleksa': (50, 350), 'tetiana': (80, 450)}


def load(p):
    x, sr = sf.read(p, dtype='float64')
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g)


def trim(x, top_db=40.0):
    n = 220
    fr = x[: len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10((fr**2).mean(1) + 1e-12)
    keep = np.flatnonzero(db > db.max() - top_db)
    return x[keep[0] * n : (keep[-1] + 1) * n]


def features(p, voice):
    # pyworld and pysptk are C extensions without type information
    import pysptk
    import pyworld

    x = np.ascontiguousarray(trim(load(p)))
    lo, hi = F0_RANGE[voice]
    f0, t = pyworld.dio(x, SR, f0_floor=lo, f0_ceil=hi, frame_period=FP)  # pyright: ignore[reportAttributeAccessIssue]
    f0 = pyworld.stonemask(x, f0, t, SR)  # pyright: ignore[reportAttributeAccessIssue]
    sp = pyworld.cheaptrick(x, f0, t, SR)  # pyright: ignore[reportAttributeAccessIssue]
    mc = pysptk.sp2mc(sp, order=ORDER, alpha=ALPHA)
    return f0, mc


def compare(ref, syn):
    import librosa

    (f0r, mcr), (f0s, mcs) = ref, syn
    _, wp = librosa.sequence.dtw(X=mcr[:, 1:].T, Y=mcs[:, 1:].T, metric='euclidean')
    i, j = wp[::-1].T
    d = mcr[i, 1:] - mcs[j, 1:]
    mcd = float(np.mean(10 / np.log(10) * np.sqrt(2 * (d**2).sum(1))))
    vr, vs = f0r[i] > 0, f0s[j] > 0
    both = vr & vs
    cents = 1200 * np.log2(f0s[j][both] / f0r[i][both])
    res = {'mcd': mcd, 'vuv': float(np.mean(vr != vs))}
    if both.sum() >= 10:  # F0 needs some frames voiced in both
        res.update(f0rmse=float(np.sqrt(np.mean(cents**2))), f0bias=float(np.mean(cents)))
    return res


def job(args):
    out, m, systems, old = args
    v, i = m['voice'], m['id']
    row = dict(old) if old else {'id': i, 'voice': v}
    todo = [s for s in systems if f'mcd_{s}' not in row and (out / s / v / f'{i}.wav').exists()]
    if todo:
        ref = features(out / 'gt' / v / f'{i}.wav', v)
        for s in todo:
            row.update({f'{k}_{s}': x for k, x in compare(ref, features(out / s / v / f'{i}.wav', v)).items()})
    return row


def main():
    out = Path(sys.argv[1])
    systems = sys.argv[2:] or SYSTEMS
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    dst = out / 'quality_ref.jsonl'
    old = {r['id']: r for r in map(json.loads, open(dst))} if dst.exists() else {}
    with Pool(12) as pool, open(f'{dst}.tmp', 'w') as res:
        for k, row in enumerate(pool.imap(job, [(out, m, systems, old.get(m['id'])) for m in meta], chunksize=4)):
            res.write(json.dumps(row) + '\n')
            if k % 100 == 0:
                print(k, row, flush=True)
    os.replace(f'{dst}.tmp', dst)  # an interrupted run leaves the previous file intact


if __name__ == '__main__':
    main()
