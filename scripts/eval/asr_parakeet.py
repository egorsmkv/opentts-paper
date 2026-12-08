"""Second ASR: Parakeet TDT 0.6B v3 over out/<system>/<voice>/*.wav -> out/asr2_<system>.jsonl (resumable).

Usage: python asr_parakeet.py <out dir> <system> [<system> ...]   (gt = the real recordings)
Audio is downmixed and resampled to 16 kHz; greedy TDT decoding; the output keeps punctuation and case,
which the CER normalisation removes, as for w2v-bert-v6.
"""

import glob
import json
import os
import sys
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load16(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(sr, 16000)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def main():
    import nemo.collections.asr as nemo_asr

    out, systems = sys.argv[1], sys.argv[2:]
    model = nemo_asr.models.ASRModel.from_pretrained('nvidia/parakeet-tdt-0.6b-v3').cuda().eval()
    for s in systems:
        path = f'{out}/asr2_{s}.jsonl'
        done = {(d['v'], d['audio']) for d in map(json.loads, open(path))} if os.path.exists(path) else set()
        files = [f for f in sorted(glob.glob(f'{out}/{s}/*/*.wav')) if (f.split('/')[-2], f.split('/')[-1]) not in done]
        with open(path, 'a') as res:
            for k in range(0, len(files), 32):
                chunk = files[k : k + 32]
                hyp = model.transcribe([load16(f) for f in chunk], batch_size=32, verbose=False)
                for f, h in zip(chunk, hyp):
                    res.write(
                        json.dumps(
                            {
                                'v': f.split('/')[-2],
                                'audio': f.split('/')[-1],
                                'asr': h.text if hasattr(h, 'text') else h,
                            },
                            ensure_ascii=False,
                        )
                        + '\n'
                    )
                res.flush()
        print(s, len(files), flush=True)


if __name__ == '__main__':
    main()
