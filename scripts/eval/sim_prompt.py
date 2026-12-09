"""SIM against the voice prompt: cosine of WavLM-base-plus-sv x-vectors between each synthesis and the
prompt recording the cloning models were given (one per speaker), and, as a reference, between the real
recordings of the test sentences and the same prompt.

Usage: python sim_prompt.py <dataset root with voices/> <out dir>
Reads out/xvectors.npz (from metrics.py) and out/meta_<system>.jsonl; writes out/sim_prompt.json.
Only the cloning systems in SYSTEMS are scored. The systems trained on the corpus (NO_PROMPT: grainspeech,
robinhad, piper) select the voice by speaker id and were given no prompt, so prompt SIM does not apply to them;
their x-vectors in out/xvectors.npz are ignored and do not change any value here.
"""

import io
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SYSTEMS = ['omnivoice', 'holos', 'higgs', 'voxtream', 'firered']
# re-runs: OmniVoice on the pre-2026-12-07 stress; Higgs Audio v3 and FireRedTTS3 given the stressed text
SYSTEMS += ['omnivoice_oldstress', 'higgs_st', 'firered_st']
NO_PROMPT = ['grainspeech', 'robinhad', 'piper']  # speaker-id models: no prompt, no prompt SIM
assert not set(SYSTEMS) & set(NO_PROMPT)


def find(root, v, name):
    for s in ('train', 'validation'):
        for r in pq.read_table(root / 'voices' / v / f'{s}.parquet', columns=['audio']).to_pylist():
            if r['audio']['path'] == name:
                return r['audio']['bytes']
    raise KeyError(name)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    from transformers import AutoFeatureExtractor, WavLMForXVector

    fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
    sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').cuda().eval()  # pyright: ignore[reportCallIssue]  # transformers types .cuda() badly
    emb = np.load(out / 'xvectors.npz')
    refs = {}
    for m in map(json.loads, open(out / 'meta_omnivoice.jsonl')):
        refs[m['voice']] = m['ref'].split(':', 1)[1]
    for s in SYSTEMS[1:]:  # every cloning model was given the same prompt
        for m in map(json.loads, open(out / f'meta_{s}.jsonl')):
            assert m['ref'].split(':', 1)[1] == refs[m['voice']], (s, m)
    pv = {}
    for v in VOICES:
        x, sr = sf.read(io.BytesIO(find(root, v, refs[v])), dtype='float32')
        if x.ndim > 1:
            x = x.mean(1)
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        with torch.inference_mode():
            e = sv(**fe(x, sampling_rate=16000, return_tensors='pt').to('cuda')).embeddings[0]
        pv[v] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    meta = [json.loads(l) for l in open(out / 'meta.jsonl')]
    res = {}
    for s in ['gt'] + SYSTEMS:
        res[s] = {}
        for v in VOICES + ['all']:
            c = [
                float(emb[f'{s}/{m["id"]}'] @ pv[m['voice']])
                for m in meta
                if (v == 'all' or m['voice'] == v) and f'{s}/{m["id"]}' in emb
            ]
            res[s][v] = {'n': len(c), 'sim': float(np.mean(c)), 'ci': float(1.96 * np.std(c, ddof=1) / np.sqrt(len(c)))}
    res['prompts'] = refs
    json.dump(res, open(out / 'sim_prompt.json', 'w'), indent=1)
    for s in ['gt'] + SYSTEMS:
        print(f'{s:10s}', '  '.join(f'{v[:4]} {res[s][v]["sim"]:.3f}' for v in VOICES + ['all']))


if __name__ == '__main__':
    main()
