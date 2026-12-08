"""Synthesize the opentts-uk test split with FireRedTTS3-Base, cloning each voice.

Model: FireRedTeam/FireRedTTS3 (Apache-2.0), inference code from the Space patriotyk/firered-tts3
(the `fireredtts3` package; put its folder on PYTHONPATH). Zero-shot cloning from the same reference
recording and transcript as the other cloning systems; plain text, language tag Ukrainian; the Space
defaults: CFG 2.0, 10 flow-matching steps, seed 1234, prompt peak-normalised to 0.95. Qwen3 backbone weights in
bf16 (it runs under bf16 autocast in the reference code); everything else in fp32.
Usage: python synth_firered.py <opentts root with voices/> <out dir>
out/firered/<voice>/<id>.wav, out/meta_firered.jsonl (resumable)
With STRESSED=1 in the environment the model is given the stressed text instead (text_stressed of the test
sentence, and text_stressed of the prompt row as the prompt transcript), everything else unchanged;
the outputs then go to system firered_st: out/firered_st/<voice>/<id>.wav, out/meta_firered_st.jsonl.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from fireredtts3.core import FireRedTTS3
from huggingface_hub import snapshot_download

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
REFS = {'lada': '31502.ogg', 'mykyta': '54416.ogg', 'oleksa': '75268.ogg', 'tetiana': '60071.ogg'}
SEED = 1234
STRESSED = os.environ.get('STRESSED') == '1'
SYSTEM = 'firered_st' if STRESSED else 'firered'
TEXT = 'text_stressed' if STRESSED else 'text'


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet').to_pylist():
            if r['audio']['path'] == name:
                return r
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    tts = FireRedTTS3(
        snapshot_download(
            'FireRedTeam/FireRedTTS3', allow_patterns=['fireredtts3_base/*', 'redae/*', 'campp/*', 'text_tokenizer/*']
        ),
        use_fasttext=False,
        use_llm_tn=False,
        use_wetext=False,
    )
    # the Qwen3 backbone runs under bf16 autocast in the reference code anyway; bf16 weights save ~3.4 GB
    # (the GPU is shared). Patch encoder, DiT, RedAE and speaker encoder stay in fp32.
    tts.tts_core.backbone_llm.to(torch.bfloat16)
    torch.cuda.empty_cache()
    refs = {m['voice']: m['ref'] for m in map(json.loads, open(out / 'meta.jsonl'))}
    meta_path = out / f'meta_{SYSTEM}.jsonl'
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    meta = open(meta_path, 'a')
    for v in VOICES:
        name = REFS.get(v) or refs[v].split(':', 1)[1]
        r = find(root, v, name)
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
        x = x[:, 0]
        x = x / max(float(np.abs(x).max()), 1e-9) * 0.95
        ref = torch.from_numpy(np.ascontiguousarray(x)[None, :])
        (out / SYSTEM / v).mkdir(parents=True, exist_ok=True)
        test = pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', TEXT]).to_pylist()
        t0, n = time.time(), 0
        for t in test:
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid in done:
                continue
            ts = time.time()
            with torch.inference_mode():
                wav, sr_out = tts.generate(
                    text=t[TEXT],
                    language='Ukrainian',
                    prompt_text=r[TEXT],
                    prompt_audio=ref,
                    prompt_audio_sr=sr,
                    n_timesteps=10,
                    inference_cfg=2.0,
                    seed=SEED,
                    do_tn=True,
                )
            wav = np.clip(wav.detach().float().cpu().numpy().reshape(-1), -1, 1)
            sf.write(out / SYSTEM / v / f'{uid}.wav', wav, sr_out)
            meta.write(
                json.dumps(
                    {
                        'id': uid,
                        'voice': v,
                        'synth_duration': round(len(wav) / sr_out, 3),
                        'ref': f'{v}:{name}',
                        'time': round(time.time() - ts, 3),
                    }
                )
                + '\n'
            )
            meta.flush()
            n += 1
        print(v, n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
