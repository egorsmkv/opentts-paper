"""Write sample_text.json: the stressed text (text_stressed) of the sample sentences, from the released dataset.

Usage: python make_sample_text.py <dataset root with voices/>   (run once; build.py reads the JSON, so it needs no pyarrow)
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def main():
    root = Path(sys.argv[1])
    ids = json.load(open(HERE / 'sample_ids.json'))
    out = {}
    for v in sorted({i.rsplit('_', 1)[0] for i in ids}):
        for r in pq.read_table(root / 'voices' / v / 'test.parquet', columns=['audio', 'text_stressed']).to_pylist():
            i = f'{v}_{Path(r["audio"]["path"]).stem}'
            if i in ids:
                out[i] = r['text_stressed']
    missing = [i for i in ids if i not in out]
    if missing:
        sys.exit(f'not in the test split: {missing}')
    json.dump({i: out[i] for i in ids}, open(HERE / 'sample_text.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
