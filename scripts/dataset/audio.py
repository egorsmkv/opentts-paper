"""Trim edge silence, shorten long inner pauses, loudness-normalise, re-encode to Opus.

Output: proc/<voice>/<audio>.ogg + audio_meta.jsonl
"""

import json
import os
import subprocess
import sys
import zipfile
from itertools import pairwise
from multiprocessing import Pool

import numpy as np
import pyloudnorm as pyln

R = os.environ.get('SRC', 'src')  # previous dataset version: voices/*/*.jsonl + data/<voice>/<split>.zip
OUT = 'proc'
SR = 48000
FRAME = 480  # 10 ms
REL_DB = 40  # speech = frames within 40 dB of the loudest frame
PAD = 0.15  # silence kept at each edge, s
MAX_GAP = 2.0  # inner pauses longer than this...
KEEP_GAP = 0.75  # ...are shortened to this
TARGET_LUFS = -20.0
PEAK_DB = -1.0
BITRATE = '64k'
_zips = {}
meter = pyln.Meter(SR)


def process(job):
    v, s, name = job
    if (v, s) not in _zips:
        _zips[(v, s)] = zipfile.ZipFile(f'{R}/data/{v}/{s}.zip')
    pcm = subprocess.run(
        ['ffmpeg', '-v', 'quiet', '-i', '-', '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
        input=_zips[(v, s)].read(name),
        capture_output=True,
        check=True,
    ).stdout
    x = np.frombuffer(pcm, np.float32).astype(np.float64)
    x -= x.mean()
    n = len(x) // FRAME
    e = 10 * np.log10((x[: n * FRAME].reshape(n, FRAME) ** 2).mean(1) + 1e-12)
    speech = e > e.max() - REL_DB
    idx = np.where(speech)[0]
    first, last = idx[0], idx[-1]
    # shorten long inner pauses
    keep = np.ones(n, bool)
    gaps, i = [], first
    while i <= last:
        if not speech[i]:
            j = i
            while not speech[j]:
                j += 1
            if (j - i) * FRAME / SR > MAX_GAP:
                k = int(KEEP_GAP * SR / FRAME / 2)
                keep[i + k : j - k] = False
                gaps.append(round((j - i) * FRAME / SR, 2))
            i = j
        else:
            i += 1
    pad = int(PAD * SR / FRAME)
    a, b = max(first - pad, 0), min(last + 1 + pad, n)
    frames = np.arange(a, b)
    frames = frames[keep[a:b]]
    # rebuild signal from kept frame runs with 5 ms fades at joins
    runs, start = [], frames[0]
    for p, q in pairwise(frames):
        if q != p + 1:
            runs.append((start, p + 1))
            start = q
    runs.append((start, frames[-1] + 1))
    fade = 240
    parts = []
    for ra, rb in runs:
        seg = x[ra * FRAME : (rb * FRAME if rb < n else len(x))].copy()
        if len(runs) > 1:
            if ra != runs[0][0]:
                seg[:fade] *= np.linspace(0, 1, fade)
            if rb != runs[-1][1]:
                seg[-fade:] *= np.linspace(1, 0, fade)
        parts.append(seg)
    y = np.concatenate(parts)
    lufs = meter.integrated_loudness(y)
    gain = TARGET_LUFS - lufs
    peak = 20 * np.log10(np.abs(y).max() + 1e-12)
    gain = min(gain, PEAK_DB - peak)
    y = y * 10 ** (gain / 20)
    os.makedirs(f'{OUT}/{v}', exist_ok=True)
    a_name = name.split('/')[1]
    subprocess.run(
        [
            'ffmpeg',
            '-v',
            'error',
            '-y',
            '-f',
            'f32le',
            '-ar',
            str(SR),
            '-ac',
            '1',
            '-i',
            '-',
            '-c:a',
            'libopus',
            '-b:a',
            BITRATE,
            '-application',
            'audio',
            f'{OUT}/{v}/{a_name}',
        ],
        input=y.astype(np.float32).tobytes(),
        check=True,
    )
    return {
        'v': v,
        'audio': a_name,
        'orig_dur': round(len(x) / SR, 3),
        'dur': round(len(y) / SR, 3),
        'lead': round(first * FRAME / SR, 2),
        'trail': round((n - 1 - last) * FRAME / SR, 2),
        'gaps': gaps,
        'lufs_in': round(lufs, 1),
        'gain_db': round(gain, 1),
        'limited': bool(gain < TARGET_LUFS - lufs - 0.05),
    }


if __name__ == '__main__':
    voices = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
    jobs = [
        (v, s, n)
        for v in voices
        for s in ['train', 'validation', 'test']
        for n in zipfile.ZipFile(f'{R}/data/{v}/{s}.zip').namelist()
    ]
    if len(sys.argv) > 1:
        import random

        random.Random(0).shuffle(jobs)
        jobs = jobs[: int(sys.argv[1])]
    with Pool(int(os.environ.get('WORKERS', 8))) as p, open('audio_meta.jsonl', 'w') as out:
        for m in p.imap_unordered(process, jobs, chunksize=16):
            out.write(json.dumps(m) + '\n')
