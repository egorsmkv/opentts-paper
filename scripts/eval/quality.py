"""Reference-free quality predictors beyond UTMOS22 for out/{gt,<system>}/<voice>/*.wav.

Usage: python quality.py <out dir> aes|utmosv2 [<system> ...]
Default systems: the six cloning systems plus the systems trained on the corpus: grainspeech and robinhad (which cover
only some speakers or sentences) and piper (all sentences); systems without wavs in out/ are skipped.
Audio is read with soundfile, mixed to mono and resampled to 16 kHz with scipy resample_poly (as in metrics.py);
both models take 16 kHz input.

aes     : Meta Audiobox Aesthetics (package audiobox_aesthetics 0.0.4, checkpoint facebook/audiobox-aesthetics loaded
          with from_pretrained, i.e. the released checkpoint.pt in safetensors form). Package defaults: fp32
          inference (the config says bf16, but the package never enables autocast), 10 s windows with 10 s hop, zero-padded and masked, window scores
          averaged weighted by window length. Batch of 8 utterances (padding is masked, so the batch size does not
          change the scores). Four axes: PQ production quality, PC production complexity, CE content enjoyment,
          CU content usefulness (1-10 scale). Writes out/quality_aes.jsonl: id, voice, {pq,pc,ce,cu}_<system>.
utmosv2 : UTMOSv2 (sarulab-speech/UTMOSv2, package utmosv2 1.3.1.dev0 from git commit cc2700db, the default
          create_model(): config fusion_stage3, fold 0, seed 42, weights from huggingface sarulab-speech/UTMOSv2).
          predict() defaults: predict_dataset 'sarulab' (data-domain id), remove_silent_section True,
          num_repetitions 1; input_dir mode on the 16 kHz audio written as float WAV to a temporary directory in
          chunks of 200 utterances, batch 16, 8 DataLoader workers. The model scores random crops; torch is seeded
          with 0 before every chunk, which seeds the workers, so a rerun gives the same scores (for the same
          chunking). Run with OMP_NUM_THREADS=1 (the workers oversubscribe the CPU otherwise). Writes
          out/quality_utmosv2.jsonl: id, voice, utmosv2_<system>.
Both scripts are incremental: rows already in the output keep their scores and only missing ones are computed.
"""

import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SYSTEMS = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered', 'mova', 'grainspeech', 'robinhad', 'piper']


def load16(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def aes_scorer():
    import torch
    from audiobox_aesthetics.infer import AesPredictor

    pred = AesPredictor(checkpoint_pth=None, data_col='wav')  # pyright: ignore[reportArgumentType]  # None selects the HF checkpoint

    def score(xs):
        batch = [{'wav': torch.from_numpy(x)[None], 'sample_rate': 16000} for x in xs]
        return [{k.lower(): r[k] for k in ('PQ', 'PC', 'CE', 'CU')} for r in pred.forward(batch)]

    return score, 8


def utmosv2_scorer():
    import tempfile

    import torch
    import utmosv2

    model = utmosv2.create_model(pretrained=True)

    def score(xs):
        # the official file-based path (input_dir), so that the CPU-heavy spectrograms are computed by DataLoader
        # workers; the files are already 16 kHz, so librosa.load does not resample them again
        with tempfile.TemporaryDirectory() as tmp:
            for k, x in enumerate(xs):
                sf.write(f'{tmp}/{k:05d}.wav', x, 16000, subtype='FLOAT')
            torch.manual_seed(0)  # seeds the workers' numpy and torch generators (random crops)
            pred = model.predict(input_dir=tmp, device='cuda', num_workers=8, batch_size=16, verbose=False)
            by = {Path(r['file_path']).stem: r['predicted_mos'] for r in pred}  # pyright: ignore[reportIndexIssue, reportGeneralTypeIssues, reportAttributeAccessIssue]
        return [{'utmosv2': float(by[f'{k:05d}'])} for k in range(len(xs))]

    return score, 200


def main():
    out, mode = Path(sys.argv[1]), sys.argv[2]
    systems = sys.argv[3:] or SYSTEMS
    score, bs = {'aes': aes_scorer, 'utmosv2': utmosv2_scorer}[mode]()
    dst = out / f'quality_{mode}.jsonl'
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    rows = {r['id']: r for r in map(json.loads, open(dst))} if dst.exists() else {}
    key = 'pq' if mode == 'aes' else 'utmosv2'

    def save():  # every 200 utterances, so that an interrupted run keeps its work
        with open(dst, 'w') as res:
            for m in meta:
                res.write(json.dumps(rows[m['id']]) + '\n')

    for s in ['gt'] + systems:
        todo = []
        for m in meta:
            row = rows.setdefault(m['id'], {'id': m['id'], 'voice': m['voice']})
            f = out / s / m['voice'] / f'{m["id"]}.wav'
            if f'{key}_{s}' not in row and f.exists():
                todo.append((row, f))
        for k in range(0, len(todo), bs):
            chunk = todo[k : k + bs]
            for (row, _), r in zip(chunk, score([load16(f) for _, f in chunk])):
                row.update({f'{n}_{s}': v for n, v in r.items()})
            if (k // bs + 1) % (200 // bs) == 0:
                save()
        save()
        print(s, len(todo), flush=True)


if __name__ == '__main__':
    main()
