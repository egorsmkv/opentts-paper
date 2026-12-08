"""Greedy ASR over proc/<voice>/*.ogg -> asr_proc.jsonl (resumable)."""

import glob
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

OUT = sys.argv[2] if len(sys.argv) > 2 else 'asr_proc.jsonl'


def feats(f):
    from asr_features import extract_w2v_bert

    pcm = subprocess.run(
        ['ffmpeg', '-v', 'quiet', '-i', f, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'],
        capture_output=True,
        check=True,
    ).stdout
    wav = np.frombuffer(pcm, np.float32).copy()
    wav -= wav.mean()
    wav /= max(np.abs(wav).max(), 1e-8)
    return f, np.asarray(extract_w2v_bert(wav, 16000), np.float32)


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
    done = {(d['v'], d['audio']) for d in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    files = [f for f in sorted(glob.glob(f'{sys.argv[1]}/*/*.ogg')) if (f.split('/')[-2], f.split('/')[-1]) not in done]
    out = open(OUT, 'a')
    with Pool(int(os.environ.get('WORKERS', 6))) as p:
        for f, x in p.imap(feats, files, chunksize=8):
            with torch.inference_mode():
                ids = model(torch.from_numpy(x)[None].cuda().to(torch.bfloat16)).logits[0].float().argmax(-1).tolist()
            ids = [t for k, t in enumerate(ids) if t not in (0, 1) and (k == 0 or t != ids[k - 1])]
            out.write(
                json.dumps(
                    {'v': f.split('/')[-2], 'audio': f.split('/')[-1], 'asr': sp.decode_ids(ids)}, ensure_ascii=False
                )
                + '\n'
            )
            out.flush()
