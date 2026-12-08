"""Greedy ASR with speech-uk/w2v-bert-v6 over all split zips. Writes asr.jsonl (resumable)."""

import json
import os
import subprocess
import zipfile
from multiprocessing import Pool

import numpy as np

R = os.environ.get('SRC', 'src')  # previous dataset version: voices/*/*.jsonl + data/<voice>/<split>.zip
OUT = 'asr.jsonl'
_zips = {}


def feats(job):
    from asr_features import extract_w2v_bert

    v, s, name = job
    if (v, s) not in _zips:
        _zips[(v, s)] = zipfile.ZipFile(f'{R}/data/{v}/{s}.zip')
    pcm = subprocess.run(
        ['ffmpeg', '-v', 'quiet', '-i', '-', '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'],
        input=_zips[(v, s)].read(name),
        capture_output=True,
        check=True,
    ).stdout
    wav = np.frombuffer(pcm, np.float32).copy()
    wav -= wav.mean()
    wav /= max(np.abs(wav).max(), 1e-8)
    return v, name.split('/')[1], np.asarray(extract_w2v_bert(wav, 16000), np.float32)


if __name__ == '__main__':
    import sentencepiece as spm
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCTC

    path = snapshot_download(
        'speech-uk/w2v-bert-v6', allow_patterns=['model.safetensors', 'config.json', 'tokenizer.model']
    )
    model = AutoModelForCTC.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    sp = spm.SentencePieceProcessor(model_file=f'{path}/tokenizer.model')
    done = set()
    if os.path.exists(OUT):
        done = {(d['v'], d['audio']) for d in map(json.loads, open(OUT))}
    jobs = [
        (v, s, n)
        for v in ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
        for s in ['train', 'validation', 'test']
        for n in zipfile.ZipFile(f'{R}/data/{v}/{s}.zip').namelist()
        if (v, n.split('/')[1]) not in done
    ]
    print('todo', len(jobs), flush=True)
    out = open(OUT, 'a')
    with Pool(6) as p:
        for i, (v, a, f) in enumerate(p.imap(feats, jobs, chunksize=8)):
            x = torch.from_numpy(f)[None].cuda().to(torch.bfloat16)
            with torch.inference_mode():
                ids = model(x).logits[0].float().argmax(-1).tolist()
            ids = [t for k, t in enumerate(ids) if t not in (0, 1) and (k == 0 or t != ids[k - 1])]
            out.write(json.dumps({'v': v, 'audio': a, 'asr': sp.decode_ids(ids)}, ensure_ascii=False) + '\n')
            out.flush()
            if i % 1000 == 0:
                print(i, flush=True)
