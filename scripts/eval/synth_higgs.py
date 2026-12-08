"""Synthesize the opentts-uk test split with Higgs Audio v3 TTS 4B (transformers port), cloning each voice.

Model: multimodalart/higgs-audio-v3-tts-4b-transformers, the unchanged bosonai/higgs-audio-v3-tts-4b weights
loadable with transformers (research / non-commercial licence). Zero-shot cloning from the same reference
recording and transcript as the other cloning systems; plain text input; temperature 0.7, top-p 0.95 as in
the model card, fixed seed per sentence.
Usage: python synth_higgs.py <opentts root with voices/> <out dir>
out/higgs/<voice>/<id>.wav (24 kHz), out/meta_higgs.jsonl (resumable)
With STRESSED=1 in the environment the model is given the stressed text instead (text_stressed of the test
sentence, and text_stressed of the prompt row as the reference transcript), everything else unchanged;
the outputs then go to system higgs_st: out/higgs_st/<voice>/<id>.wav, out/meta_higgs_st.jsonl.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = 'multimodalart/higgs-audio-v3-tts-4b-transformers'
VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
REFS = {'lada': '31502.ogg', 'mykyta': '54416.ogg', 'oleksa': '75268.ogg', 'tetiana': '60071.ogg'}
SEED = 1234
STRESSED = os.environ.get('STRESSED') == '1'
SYSTEM = 'higgs_st' if STRESSED else 'higgs'
TEXT = 'text_stressed' if STRESSED else 'text'


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet').to_pylist():
            if r['audio']['path'] == name:
                return r
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.bfloat16).to('cuda').eval()  # pyright: ignore[reportArgumentType]  # transformers types .to() badly
    sr_out = model.config.sample_rate
    refs = {m['voice']: m['ref'] for m in map(json.loads, open(out / 'meta.jsonl'))}
    meta_path = out / f'meta_{SYSTEM}.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    for v in VOICES:
        name = REFS.get(v) or refs[v].split(':', 1)[1]
        r = find(root, v, name)
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        ref = torch.from_numpy(x)
        (out / SYSTEM / v).mkdir(parents=True, exist_ok=True)
        test = pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', TEXT]).to_pylist()
        t0, n = time.time(), 0
        for t in test:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid in done:
                continue
            torch.manual_seed(SEED)
            with torch.inference_mode():
                wav = model.generate_speech(  # pyright: ignore[reportCallIssue]  # method from trust_remote_code
                    t[TEXT],
                    tok,
                    reference_audio=ref,
                    reference_sample_rate=sr,
                    reference_text=r[TEXT],
                    temperature=0.7,
                    top_p=0.95,
                ).numpy()
            sf.write(out / SYSTEM / v / f'{uid}.wav', wav, sr_out)
            meta.write(
                json.dumps({'id': uid, 'voice': v, 'synth_duration': round(len(wav) / sr_out, 3), 'ref': f'{v}:{name}'})
                + '\n'
            )
            meta.flush()
            n += 1
        print(v, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
