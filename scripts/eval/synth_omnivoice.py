"""Synthesize the opentts-uk test split with OmniVoice + the Ukrainian LoRA (dkaraush/omnivoice-lora-uk).

Usage: python synth_omnivoice.py <opentts root with voices/> <out dir>
Each voice is cloned from the same reference recording that mova-tts uses (its preset clip, or for
kateryna the training clip chosen by synth.py), so both systems get the same prompt.
The LoRA was trained on text with stress marks, so the stressed text is the input.
out/omnivoice/<voice>/<id>.wav (24 kHz), out/meta_omnivoice.jsonl
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

SEED = 1234
REFS = {'lada': '31502.ogg', 'mykyta': '54416.ogg', 'oleksa': '75268.ogg', 'tetiana': '60071.ogg'}


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet').to_pylist():
            if r['audio']['path'] == name:
                return r
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    from omnivoice import OmniVoice
    from peft import PeftModel

    model = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map='cuda:0', dtype=torch.float16)
    model = PeftModel.from_pretrained(model, 'dkaraush/omnivoice-lora-uk').merge_and_unload().eval()
    sr_out = model.sampling_rate

    mova_meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    refs = {m['voice']: m['ref'] for m in mova_meta}
    meta_path = out / 'meta_omnivoice.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    for v in ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']:
        (out / 'omnivoice' / v).mkdir(parents=True, exist_ok=True)
        name = REFS.get(v) or refs[v].split(':', 1)[1]
        r = find(root, v, name)
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        prompt = model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(x)[None], sr), ref_text=r['text'])
        test = pq.read_table(
            root / 'voices' / v / 'test.parquet', columns=['audio', 'text', 'text_stressed']
        ).to_pylist()
        t0, n = time.time(), 0
        for t in test:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid in done:
                continue
            torch.manual_seed(SEED)
            with torch.inference_mode():
                wav = model.generate(text=t['text_stressed'], language='uk', voice_clone_prompt=prompt)[0]
            sf.write(out / 'omnivoice' / v / f'{uid}.wav', np.asarray(wav, np.float32), sr_out)
            meta.write(
                json.dumps(
                    {'id': uid, 'voice': v, 'synth_duration': round(len(wav) / sr_out, 3), 'ref': f'{v}:{name}'},
                    ensure_ascii=False,
                )
                + '\n'
            )
            meta.flush()
            n += 1
        print(v, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
