"""Build the cleaned opentts-uk parquet files.

Inputs (work dir):
  $SRC/voices/<voice>/<split>.jsonl      original metadata (audio, text, text_stressed, duration)
  proc/<voice>/<audio>.ogg               processed audio (audio.py)
  asr.jsonl, asr_proc.jsonl              w2v-bert-v6 greedy transcripts of original / processed audio
Output: out/voices/<voice>/<split>.parquet, out/dropped.jsonl, out/stats.json
"""

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, '.')
from cer import score
from textnorm import normalize_pair

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
STEREO = {('mykyta', '57937.ogg'), ('mykyta', '57938.ogg')}
MAX_CER = 0.25
MAX_EDGE_DEL = 5
OUT = Path('out')

FEATURES = {
    'audio': {'_type': 'Audio'},
    'text': {'dtype': 'string', '_type': 'Value'},
    'text_stressed': {'dtype': 'string', '_type': 'Value'},
    'text_original': {'dtype': 'string', '_type': 'Value'},
    'duration': {'dtype': 'float64', '_type': 'Value'},
    'asr_text': {'dtype': 'string', '_type': 'Value'},
    'cer': {'dtype': 'float64', '_type': 'Value'},
}


def split_of(text):
    key = re.sub(r'[^а-яґєії]', '', text.lower())
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000
    return 'test' if h < 50 else 'validation' if h < 100 else 'train'


def duration(path):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return round(float(out), 3)


def main():
    asr = {(d['v'], d['audio']): d['asr'] for d in map(json.loads, open('asr.jsonl'))}
    asr_p = {(d['v'], d['audio']): d['asr'] for d in map(json.loads, open('asr_proc.jsonl'))}
    rows, dropped = defaultdict(list), []
    for f in sorted(glob.glob(os.environ.get('SRC', 'src') + '/voices/*/*.jsonl')):
        v = Path(f).parent.name
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            k = (v, r['audio'])
            if k in STEREO:
                dropped.append({'voice': v, 'audio': r['audio'], 'reason': 'stereo', 'text': r['text']})
                continue
            text, stressed = normalize_pair(r['text'], r['text_stressed'])
            c_o, lead_o, trail_o = score(text, asr[k])
            c_p, lead_p, trail_p = score(text, asr_p[k])
            # drop if the text does not match the audio both before and after processing (one good
            # transcript is enough: ASR noise), or if words are missing at an edge in either
            bad_cer = min(c_o, c_p) > MAX_CER
            bad_edge = max(lead_p, trail_p, lead_o, trail_o) >= MAX_EDGE_DEL
            if bad_cer or bad_edge:
                dropped.append(
                    {
                        'voice': v,
                        'audio': r['audio'],
                        'reason': 'cer' if bad_cer else 'truncated',
                        'cer': round(c_p, 3),
                        'text': r['text'],
                        'asr': asr_p[k],
                    }
                )
                continue
            path = f'proc/{v}/{r["audio"]}'
            rows[(v, split_of(text))].append(
                {
                    'audio': {'bytes': open(path, 'rb').read(), 'path': r['audio']},
                    'text': text,
                    'text_stressed': stressed,
                    'text_original': r['text'],
                    'duration': duration(path),
                    'asr_text': asr_p[k],
                    'cer': round(c_p, 4),
                }
            )
    stats = {}
    for v in VOICES:
        for s in ['train', 'validation', 'test']:
            rs = sorted(rows[(v, s)], key=lambda r: r['audio']['path'])
            t = pa.table(
                {k: [r[k] for r in rs] for k in FEATURES},
                schema=pa.schema(
                    [
                        ('audio', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
                        ('text', pa.string()),
                        ('text_stressed', pa.string()),
                        ('text_original', pa.string()),
                        ('duration', pa.float64()),
                        ('asr_text', pa.string()),
                        ('cer', pa.float64()),
                    ],
                    metadata={'huggingface': json.dumps({'info': {'features': FEATURES}})},
                ),
            )
            out = OUT / 'voices' / v / f'{s}.parquet'
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, out, row_group_size=100)
            stats[f'{v}/{s}'] = {'rows': len(rs), 'hours': round(sum(r['duration'] for r in rs) / 3600, 3)}
            print(v, s, stats[f'{v}/{s}'])
    with open(OUT / 'dropped.jsonl', 'w', encoding='utf-8') as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    json.dump(stats, open(OUT / 'stats.json', 'w'), indent=1)
    print('dropped', len(dropped))


if __name__ == '__main__':
    main()
