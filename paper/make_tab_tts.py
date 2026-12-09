"""Write tab_tts.tex (Table: automatic TTS evaluation) from work/eval_mova/out/results.json.

Usage: python make_tab_tts.py [results.json] [tab_tts.tex]
Systems missing from results.json are skipped, so the table can be regenerated as evaluations finish.
The second block holds the systems trained on the corpus: GrainSpeech voices and Ukrainian TTS (which saw the
test sentences in training) and, once evaluated, Piper (ours; trained on the train split only, so it did not).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'work/eval_mova/out/results.json'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'tab_tts.tex'
VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
CLONING = [
    ('mova', 'mova-tts'),
    ('omnivoice', 'OmniVoice + LoRA'),
    ('holos', 'HolosTTS'),
    ('higgs', 'Higgs Audio v3'),
    ('voxtream', 'VoXtream3'),
    ('firered', 'FireRedTTS3'),
]
DEPENDENT = [('grainspeech', 'GrainSpeech voices'), ('robinhad', 'Ukrainian TTS'), ('piper', 'Piper (ours)')]
# (key, format, better is higher)
SPK = [('utmos', '{:.2f}', True), ('cer', '{:.1f}', False)]
ALL = [('utmos', '{:.2f}', True), ('cer', '{:.2f}', False), ('bad', '{:.1f}', False), ('sim', '{:.3f}', True)]


def val(row, key, fmt):
    x = row[key] * (100 if key in ('cer', 'bad') else 1)
    return fmt.format(x)


def cells(row, best, sim=True):
    out = []
    for v in VOICES:
        r = row.get(v)
        for k, f, _ in SPK:
            out.append('--' if r is None else bold(val(r, k, f), best.get((v, k)) == val(r, k, f)))
    a = row.get('all')
    for k, f, _ in ALL:
        if k == 'sim' and not sim:
            out.append('--')
        else:
            out.append(bold(val(a, k, f), best.get(('all', k)) == val(a, k, f)))
    return out


def bold(s, b):
    return f'\\textbf{{{s}}}' if b else s


def best_of(rows):
    best = {}
    for v in VOICES + ['all']:
        for k, f, hi in ALL if v == 'all' else SPK:
            xs = [r[v][k] for r in rows if v in r]
            if len(xs) > 1:
                x = max(xs) if hi else min(xs)
                best[(v, k)] = val({k: x}, k, f)
    return best


def main():
    res = json.load(open(RES))
    gt = res['gt']
    ncol = 1 + 2 * len(VOICES) + len(ALL)
    L = [
        r'\begin{table*}[t]',
        r'\centering\small',
        r'\caption{Automatic evaluation on the test split. Per speaker: UTMOS (mean) and CER (\%); '
        r'All: UTMOS, pooled CER (\%), Fail = sentences with CER $>$ 10\% (\%), and SIM = speaker similarity to '
        r'the real recording of the same sentence. CER is measured with w2v-bert-v6. The 95\% confidence '
        r'interval of UTMOS is at most $\pm$0.07 per speaker and $\pm$0.04 for All. '
        r'Bold: best system of each block; in the second block, per speaker only, since its systems cover different sentences. '
        f'SIM of two recordings of the same speaker is {gt["all"]["sim"]:.3f} on average, of two different '
        f'speakers {res["sim_other_speaker"]:.3f}.}}',
        r'\label{tab:tts}',
        r'\setlength\tabcolsep{3.4pt}',
        r'\begin{tabular}{l' + 'rr' * len(VOICES) + '@{\\hspace{10pt}}' + 'r' * len(ALL) + '}',
        r'\toprule',
        ' & '
        + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{v}}}' for v in VOICES)
        + f' & \\multicolumn{{{len(ALL)}}}{{c}}{{All}} \\\\',
        ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(VOICES)))
        + f'\\cmidrule(l){{{2 + 2 * len(VOICES)}-{ncol}}}',
        'System & ' + ' & '.join(['MOS', 'CER'] * len(VOICES)) + ' & MOS & CER & Fail & SIM \\\\',
        r'\midrule',
        'Recordings & ' + ' & '.join(cells(gt, {}, sim=False)) + r' \\',
    ]

    def block(title, systems, refs=None):
        rows = [(k, n, res[k]) for k, n in systems if k in res]
        if not rows:
            return
        L.append(r'\midrule')
        L.append(f'\\multicolumn{{{ncol}}}{{l}}{{\\itshape {title}}} \\\\')
        best = best_of([r for _, _, r in rows])
        if refs:  # speaker-dependent systems cover different sentence sets: no best-of for All
            best = {k: v for k, v in best.items() if k[0] != 'all'}
        for k, n, r in rows:
            L.append(f'\\quad {n} & ' + ' & '.join(cells(r, best)) + r' \\')
            if refs and k in refs:  # the recordings of the sentences this system covers, right below it
                L.append(refs[k])

    block('Zero-shot voice cloning from one reference recording', CLONING)
    refs = {}
    for k, _ in DEPENDENT:
        if k in res and f'all_{k}' in gt:
            # recordings on the speakers and sentences the system covers, for a like-for-like All
            sub = dict(gt, all=gt[f'all_{k}'])
            sub = {v: sub[v] for v in VOICES + ['all'] if v in res[k]}
            refs[k] = r'\qquad Recordings, same sentences & ' + ' & '.join(cells(sub, {}, sim=False)) + r' \\'
    title = 'Trained on these recordings; the test sentences were seen in training'
    if 'piper' in res:  # Piper is trained on the train split only
        title += ' (except by Piper)'
    block(title, DEPENDENT, refs)
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    OUT.write_text('\n'.join(L) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
