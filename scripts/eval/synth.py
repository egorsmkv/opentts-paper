"""Synthesize the opentts-uk test split with mova-tts; also write the matching real recordings.

Usage: python synth.py <opentts root with voices/> <out dir>
out/gt/<voice>/<id>.wav    real test recordings (decoded Opus, 48 kHz)
out/mova/<voice>/<id>.wav  mova-tts, 24 kHz; preset voice where mova-tts has one, otherwise cloned
out/meta.jsonl             id, voice, text, duration, reference used
"""

import io
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SEED = 1234


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    from mova_tts import MovaTTS, preset, presets

    tts = MovaTTS(seed=SEED, watermark=False)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'meta.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    for v in VOICES:
        (out / 'gt' / v).mkdir(parents=True, exist_ok=True)
        (out / 'mova' / v).mkdir(parents=True, exist_ok=True)
        if v in presets():
            voice, ref = preset(v), f'preset:{v}'
        else:
            # clone from a clean 4-8 s training utterance (never from validation/test)
            rows = pq.read_table(root / 'voices' / v / 'train.parquet').to_pylist()
            r = next(
                r for r in sorted(rows, key=lambda r: r['audio']['path']) if r['cer'] == 0 and 4 <= r['duration'] <= 8
            )
            x, sr = sf.read(io.BytesIO(r['audio']['bytes']))
            p = out / f'ref_{v}.wav'
            sf.write(p, x, sr)
            voice, ref = tts.voice(str(p), r['text']), f'train:{r["audio"]["path"]}'
        test = pq.read_table(root / 'voices' / v / 'test.parquet').to_pylist()
        t0, n = time.time(), 0
        for r in test:
            uid = f'{v}_{Path(r["audio"]["path"]).stem}'
            if uid in done:
                continue
            x, sr = sf.read(io.BytesIO(r['audio']['bytes']))
            sf.write(out / 'gt' / v / f'{uid}.wav', x, sr)
            wav = tts.synthesize(r['text'], voice)
            tts.save(wav, str(out / 'mova' / v / f'{uid}.wav'))
            meta.write(
                json.dumps(
                    {
                        'id': uid,
                        'voice': v,
                        'text': r['text'],
                        'duration': r['duration'],
                        'synth_duration': round(len(wav) / 24000, 3),
                        'ref': ref,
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
