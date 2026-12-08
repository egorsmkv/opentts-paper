"""Synthesize the opentts-uk test split with HolosTTS (patriotyk/HolosTTS), cloning each voice.

The front end is the one of the HolosTTS demo space: the plain text is normalised the same way, stressed
with ukrainian-word-stress (patriotyk fork) and converted to phonemes with ipa-uk. The voice vector is
computed by the HolosTTS voice encoder from the same reference recording that mova-tts and OmniVoice use.
Usage: python synth_holos.py <opentts root with voices/> <out dir>
out/holos/<voice>/<id>.wav (24 kHz), out/meta_holos.jsonl
"""

import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from unicodedata import normalize

import pyarrow.parquet as pq
import soundfile as sf
import torch
from holos.models import HolosTTS, VoiceEncoder
from ipa_uk import ipa
from ukrainian_word_stress import Stressifier

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
REFS = {'lada': '31502.ogg', 'mykyta': '54416.ogg', 'oleksa': '75268.ogg', 'tetiana': '60071.ogg'}


def front(text, stressify):
    """The text preparation of the HolosTTS space (app.py, synthesize())."""
    t = normalize('NFKC', text.strip().replace('"', ''))
    t = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '-', t)
    if t[-1] not in '.?!:-':
        t += '.'
    t = re.sub(r' - ', ': ', t)
    return ipa(stressify(t))


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet').to_pylist():
            if r['audio']['path'] == name:
                return r
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    torch.manual_seed(1234)
    model = HolosTTS('patriotyk/HolosTTS', device='cuda')
    enc = VoiceEncoder('patriotyk/HolosTTS', device='cuda')
    stressify = Stressifier()
    refs = {m['voice']: m['ref'] for m in map(json.loads, open(out / 'meta.jsonl'))}
    meta = open(out / 'meta_holos.jsonl', 'w')
    for v in VOICES:
        name = REFS.get(v) or refs[v].split(':', 1)[1]
        r = find(root, v, name)
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        with tempfile.NamedTemporaryFile(suffix='.wav') as f:
            sf.write(f.name, x, sr)
            with torch.inference_mode():
                voice = enc(f.name)
        (out / 'holos' / v).mkdir(parents=True, exist_ok=True)
        test = pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', 'text']).to_pylist()
        t0 = time.time()
        for t in test:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            with torch.inference_mode():
                wav = model.generate(front(t['text'], stressify), voice, speed=1.0).squeeze().float().cpu().numpy()
            sf.write(out / 'holos' / v / f'{uid}.wav', wav, 24000)
            meta.write(
                json.dumps({'id': uid, 'voice': v, 'synth_duration': round(len(wav) / 24000, 3), 'ref': f'{v}:{name}'})
                + '\n'
            )
            meta.flush()
        print(v, len(test), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
