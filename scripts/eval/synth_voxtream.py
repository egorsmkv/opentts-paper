"""Synthesize the opentts-uk test split with VoXtream3 (herimor/voxtream3), cloning each voice.

VoXtream3 is a streaming zero-shot multilingual TTS (80 languages, CC BY-NC 4.0); Ukrainian text is phonemized
by its espeak-ng front end (the model predicts stress itself). Zero-shot cloning from the same reference recording
as the other cloning systems (audio only: the model takes no prompt transcript); plain text input; the default
generator config of the voxtream package (temperature 0.9, top-k 50, top-p 0.9), fixed seed per sentence.
Usage: python synth_voxtream.py <opentts root with voices/> <out dir>
out/voxtream/<voice>/<id>.wav (24 kHz), out/meta_voxtream.jsonl (resumable)
"""

import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
from voxtream.resources import find_file

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
REFS = {'lada': '31502.ogg', 'mykyta': '54416.ogg', 'oleksa': '75268.ogg', 'tetiana': '60071.ogg'}
SEED = 1234


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet').to_pylist():
            if r['audio']['path'] == name:
                return r
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    with open(find_file('configs/generator.json')) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    with open(find_file('configs/speaking_rate.json')) as f:
        spk_rate_config = json.load(f)
    gen = SpeechGenerator(config, spk_rate_config)
    sr_out = config.mimi_sr
    refs = {m['voice']: m['ref'] for m in map(json.loads, open(out / 'meta.jsonl'))}
    meta_path = out / 'meta_voxtream.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    tmp = Path(tempfile.mkdtemp())
    for v in VOICES:
        name = REFS.get(v) or refs[v].split(':', 1)[1]
        r = find(root, v, name)
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        ref_path = tmp / f'{v}.wav'
        sf.write(ref_path, x, sr)
        (out / 'voxtream' / v).mkdir(parents=True, exist_ok=True)
        test = pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', 'text']).to_pylist()
        t0, n = time.time(), 0
        for t in test[:limit]:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid in done:
                continue
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            frames = [fr for fr, _ in gen.generate_stream(prompt_audio_path=ref_path, text=t['text'], language='uk')]
            wav = np.concatenate(frames) if frames else np.zeros(sr_out // 10, dtype=np.float32)
            sf.write(out / 'voxtream' / v / f'{uid}.wav', wav, sr_out)
            meta.write(
                json.dumps({'id': uid, 'voice': v, 'synth_duration': round(len(wav) / sr_out, 3), 'ref': f'{v}:{name}'})
                + '\n'
            )
            meta.flush()
            n += 1
        print(v, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
