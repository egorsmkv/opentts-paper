"""Synthesize the opentts-uk test split with the GrainSpeech voices of dmytro-m (uk-tts-{mykyta,oleksa,tetiana}).

The voices were trained on dmytro-m/uk-tts-stressed-<voice>, which contains almost all test recordings of
this corpus in its own training split, so the test sentences were seen in training. The model reads phones,
not text; the phones are taken from that dataset (MFA phones with reviewed stress, including the pauses `sp`
found by alignment), and utterances missing there are skipped.

model.bin (GSPOC001): magic, u32 tensor count, then per tensor: u32 name length, name, u32 ndim, u32 dims,
float32 data. The acoustic model is built with GrainSpeech at the revision the voices were trained with,
the vocoder with its HiFi-GAN V2 generator (weight norm already removed in model.bin).

Usage: python synth_grainspeech.py <opentts root> <out dir> <GrainSpeech checkout>
out/grainspeech/<voice>/<id>.wav (22.05 kHz), out/meta_grainspeech.jsonl
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

VOICES = ['mykyta', 'oleksa', 'tetiana']


def read_gspoc(path):
    b = open(path, 'rb').read()
    assert b[:8] == b'GSPOC001'
    n, o, out = struct.unpack_from('<I', b, 8)[0], 12, {}
    for _ in range(n):
        ln = struct.unpack_from('<I', b, o)[0]
        o += 4
        name = b[o : o + ln].decode()
        o += ln
        nd = struct.unpack_from('<I', b, o)[0]
        o += 4
        dims = struct.unpack_from(f'<{nd}I', b, o)
        o += 4 * nd
        cnt = int(np.prod(dims)) if nd else 1
        out[name] = torch.from_numpy(np.frombuffer(b, '<f4', cnt, o).reshape(dims).copy())
        o += 4 * cnt
    assert o == len(b)
    return out


def build(repo, voice, gs):
    rid = f'dmytro-m/uk-tts-{voice}'
    symbols = json.load(open(hf_hub_download(rid, 'training/symbols.json')))
    stats = json.load(open(hf_hub_download(rid, 'training/stats.json')))
    weights = read_gspoc(hf_hub_download(rid, f'models/uk-{voice}/model.bin'))
    import text  # noqa: F401  (loads text.symbols)

    # the voice's inventory; the encoder embedding is sized from it
    setattr(sys.modules['text.symbols'], 'symbols', symbols)  # noqa: B010
    import importlib

    import layers.networks as nw

    importlib.reload(nw)
    import hifigan

    p2m = nw.Phoneme2Mel(encoder=nw.PhonemeEncoder(stats['pitch'][:2], stats['energy'][:2]), decoder=nw.MelDecoder())
    cfg = hifigan.AttrDict(json.load(open(Path(gs) / 'hifigan' / 'LJ_V2' / 'config.json')))
    voc = hifigan.Generator(cfg)
    voc.remove_weight_norm()
    sd = {k[len('phoneme2mel.') :]: v for k, v in weights.items() if k.startswith('phoneme2mel.')}
    missing, unexpected = p2m.load_state_dict(sd, strict=False)
    assert not unexpected and all('bins' not in m for m in missing) and not missing, (missing, unexpected)
    voc.load_state_dict({k[len('hifigan.') :]: v for k, v in weights.items() if k.startswith('hifigan.')})
    return p2m.eval().cuda(), voc.eval().cuda(), {s: i for i, s in enumerate(symbols)}


def main():
    root, out, gs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    sys.path[:0] = [str(Path(gs) / 'grainspeech'), gs]
    meta = open(out / 'meta_grainspeech.jsonl', 'w')
    for v in VOICES:
        p2m, voc, sym = build(None, v, gs)
        phones = {}
        for s in ('train', 'validation', 'test'):
            for l in open(hf_hub_download(f'dmytro-m/uk-tts-stressed-{v}', f'{s}.jsonl', repo_type='dataset')):
                d = json.loads(l)
                phones[d['id']] = d['phones']
        (out / 'grainspeech' / v).mkdir(parents=True, exist_ok=True)
        n = 0
        for t in pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio']).to_pylist():
            uid = f'{v}_{Path(t["audio"]["path"]).stem}'
            if uid not in phones:
                continue
            ids = torch.tensor([[sym['@' + p] for p in phones[uid]]], device='cuda')
            with torch.inference_mode():
                mel, mel_len, _ = p2m({'phoneme': ids, 'phoneme_mask': torch.zeros_like(ids, dtype=torch.bool)})
                wav = voc(mel.transpose(1, 2)).squeeze()[: int(mel_len[0]) * 256].float().cpu().numpy()
            sf.write(out / 'grainspeech' / v / f'{uid}.wav', np.clip(wav, -1, 1), 22050)
            meta.write(json.dumps({'id': uid, 'voice': v, 'synth_duration': round(len(wav) / 22050, 3)}) + '\n')
            n += 1
        print(v, n, flush=True)


if __name__ == '__main__':
    main()
