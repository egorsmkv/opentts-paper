"""Synthesize the opentts-uk test split with Ukrainian TTS v6.0.0 of robinhad (Yurii Paniv).

Multi-speaker ESPnet VITS trained on these voices (lada, mykyta, oleksa, tetiana; speakers selected by
x-vector), so the test sentences may have been seen in training: the model predates this split. Input is the
plain test text; stress comes from the package's dictionary stressifier (Stress.Dictionary, the demo default).
Runs on CPU.
Usage: python synth_robinhad.py <opentts root with voices/> <out dir> <model cache dir>
out/robinhad/<voice>/<id>.wav, out/meta_robinhad.jsonl (resumable)
"""

import json
import sys
import time
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
from ukrainian_tts.tts import TTS, Stress

VOICES = ['lada', 'mykyta', 'oleksa', 'tetiana']
SEED = 1234


def main():
    root, out, cache = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    tts = TTS(cache_folder=cache, device='cpu')
    meta_path = out / 'meta_robinhad.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    for v in VOICES:
        (out / 'robinhad' / v).mkdir(parents=True, exist_ok=True)
        test = pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', 'text']).to_pylist()
        t0, n = time.time(), 0
        for t in test:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid in done:
                continue
            torch.manual_seed(SEED)
            ts = time.time()
            buf = BytesIO()
            _, stressed = tts.tts(t['text'], v, Stress.Dictionary.value, buf)
            buf.seek(0)
            wav, sr = sf.read(buf, dtype='float32')
            sf.write(out / 'robinhad' / v / f'{uid}.wav', wav, sr)
            meta.write(
                json.dumps(
                    {
                        'id': uid,
                        'voice': v,
                        'synth_duration': round(len(wav) / sr, 3),
                        'time': round(time.time() - ts, 3),
                        'input': stressed,
                    },
                    ensure_ascii=False,
                )
                + '\n'
            )
            meta.flush()
            n += 1
        print(v, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
