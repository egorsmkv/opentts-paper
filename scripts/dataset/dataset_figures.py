"""Figures describing opentts-uk (for the README and the paper).

Usage: python scripts/dataset_figures.py [repo root] [out dir]
Writes <out>/<name>.png and <out>/<name>.pdf for every figure, plus <out>/summary.json.
PAPER=1: one-column size (3.4 in), small fonts and no built-in title/subtitle (the caption replaces them).
FIG_LANG=<code>: translate the labels with scripts/figure_labels.json (uk, de, fr, es, pt, it, pl, el, tr, ar, zh, hi, ja; default English).
Requires: pyarrow, numpy, matplotlib, soundfile, pyworld (+ setuptools<81),
          ipa-uk @ git+https://github.com/patriotyk/ipa-uk@3faf05e
Reads voices/<voice>/<split>.parquet and metadata/processing_stats.json.
"""

import io
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from phoneme_matrix import bigrams

VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SPLITS = ['train', 'validation', 'test']
# categorical slots 1-5 (validated for colour-vision deficiency), one per voice, fixed order
VOICE_COLOR = dict(zip(VOICES, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))
BLUE = {250: '#84b9f3', 350: '#519ced', 450: '#257de0', 550: '#1b64be', 650: '#0f4a96'}
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
PAPER = os.environ.get('PAPER') == '1'
LANG = os.environ.get('FIG_LANG', 'en')
_TR = json.load(open(Path(__file__).parent / 'figure_labels.json'))[LANG] if LANG != 'en' else {}
# matplotlib >= 3.11 shapes complex scripts (raqm); glyphs missing in the first font fall back to the next
FONTS = {
    'ar': ['Noto Sans Arabic', 'DejaVu Sans'],
    'he': ['Noto Sans Hebrew', 'DejaVu Sans'],
    'zh': ['DejaVu Sans', 'Noto Sans CJK SC'],
    'ja': ['DejaVu Sans', 'Noto Sans CJK JP'],
    'ko': ['DejaVu Sans', 'Noto Sans CJK KR'],
    'hi': ['DejaVu Sans', 'Noto Sans Devanagari'],
}


def tr(text):
    """translate an English label (or format template) into FIG_LANG"""
    return _TR.get(text, text)


W = 3.4 if PAPER else 6.5  # figure width, inches
FS = 7 if PAPER else 8.5  # annotation font size
FS2 = 6.5 if PAPER else 8  # small annotation font size


def size(h_readme, h_paper):
    return (W, h_paper if PAPER else h_readme)


def lab(readme, paper):
    return paper if PAPER else readme


def f0_of(audio_bytes):
    import pyworld
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(audio_bytes))
    x = x.astype(np.float64)
    # pyworld is a C extension without type information
    f0, t = pyworld.dio(x, sr, f0_floor=60, f0_ceil=500, frame_period=10)  # pyright: ignore[reportAttributeAccessIssue]
    f0 = pyworld.stonemask(x, f0, t, sr)  # pyright: ignore[reportAttributeAccessIssue]
    return f0[f0 > 0].astype(np.float32)


def load(root):
    rows = []
    for v in VOICES:
        for s in SPLITS:
            t = pq.read_table(root / 'voices' / v / f'{s}.parquet')
            for r in t.to_pylist():
                rows.append(
                    {
                        'voice': v,
                        'split': s,
                        'audio': r['audio']['bytes'],
                        'text': r['text'],
                        'text_stressed': r['text_stressed'],
                        'duration': r['duration'],
                        'cer': r['cer'],
                    }
                )
    return rows


SUP = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def plain_log(axis):
    """10^n tick labels as plain text: mathtext does not fall back to another font, and Noto Sans Hebrew has no digits."""
    import math

    from matplotlib.ticker import FuncFormatter

    def f(v, _):
        e = math.log10(v) if v > 0 else 0
        return '10' + str(round(e)).translate(SUP) if v > 0 and abs(e - round(e)) < 1e-9 else ''

    axis.set_major_formatter(FuncFormatter(f))


def style(plt):
    plt.rcParams.update(
        {
            'font.family': FONTS.get(LANG, ['DejaVu Sans']),
            'font.size': 7.5 if PAPER else 9,
            'xtick.labelsize': 7 if PAPER else 9,
            'ytick.labelsize': 7 if PAPER else 9,
            'axes.labelsize': 7.5 if PAPER else 9,
            'text.color': INK,
            'axes.labelcolor': INK2,
            'axes.edgecolor': GRID,
            'axes.linewidth': 0.8,
            'xtick.color': INK2,
            'ytick.color': INK2,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': False,
            'grid.color': GRID,
            'grid.linewidth': 0.6 if PAPER else 0.8,
            'legend.frameon': False,
            'savefig.dpi': 300 if PAPER else 200,
            'legend.handlelength': 1.4 if PAPER else 2,
            'legend.columnspacing': 1 if PAPER else 2,
            'pdf.fonttype': 42,
        }
    )


def save(fig, out, name, title, subtitle, legend=None):
    """Lay out, then put legend / subtitle / title above the plot area at fixed offsets in inches."""
    fig.tight_layout()
    H = fig.get_figheight()
    top = max(ax.get_position().y1 for ax in fig.axes)
    right = max(ax.get_position().x1 for ax in fig.axes)
    y = top + 0.08 / H
    if legend:
        handles, labels, kw = legend
        fig.legend(handles, labels, loc='lower right', bbox_to_anchor=(right, y), fontsize=FS, **kw)
        y += (0.22 if PAPER else 0.3) / H
        if 'title' in kw and not PAPER:  # a legend title adds a row; keep the subtitle clear of it
            y += 0.18 / H
    if PAPER:
        title = subtitle = ''
    fig.text(0.01, y + 0.02 / H, subtitle, ha='left', va='bottom', fontsize=8.5, color=INK2)
    fig.text(0.01, y + 0.24 / H, title, ha='left', va='bottom', fontsize=11, color=INK)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.08, facecolor='white')
    print('saved', name)


def median_label(ax, x, text):
    """label right of the median line, on a light box so it stays readable over the bars (also for RTL text)"""
    ax.annotate(
        text,
        xy=(x, ax.get_ylim()[1] * 0.92),
        xytext=(2.5, 0),
        textcoords='offset points',
        fontsize=FS2,
        va='top',
        ha='left',
        color=INK,
        bbox={'boxstyle': 'square,pad=0.12', 'fc': 'white', 'ec': 'none', 'alpha': 0.85},
    )


def bar_end_labels(ax, ys, xs, fmt):
    for y, x in zip(ys, xs):
        ax.text(x, y, ' ' + fmt(x), va='center', ha='left', fontsize=FS, color=INK)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    out = Path(sys.argv[2] if len(sys.argv) > 2 else root / 'assets' / 'figures')
    out.mkdir(parents=True, exist_ok=True)
    rows = load(root)
    proc = json.loads((root / 'metadata' / 'processing_stats.json').read_text())
    summary = {}

    # per-utterance phoneme counts (ipa-uk) and phoneme frequencies
    ph_count, ph_freq = [], Counter()
    for r in rows:
        n = 0
        for _, b in bigrams(r['text_stressed']):
            if b != '#':
                n += 1
                ph_freq[b] += 1
        ph_count.append(n)
    rate = np.array(ph_count) / np.array([r['duration'] for r in rows])

    cache = os.environ.get('F0_CACHE')  # optional .npz path to reuse F0 between runs
    if cache and os.path.exists(cache):
        z = np.load(cache)
        f0s = np.split(z['f0'], z['offsets'][1:-1])
    else:
        with Pool(int(os.environ.get('WORKERS', os.cpu_count() or 4))) as p:
            f0s = p.map(f0_of, [r['audio'] for r in rows], chunksize=32)
        if cache:
            np.savez(cache, f0=np.concatenate(f0s), offsets=np.cumsum([0] + [len(f) for f in f0s]))

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style(plt)
    voice_idx = {v: np.array([r['voice'] == v for r in rows]) for v in VOICES}
    ypos = np.arange(len(VOICES))[::-1]

    # 1. hours per voice and split
    fig, ax = plt.subplots(figsize=size(2.6, 1.9))
    hours = {
        v: {s: sum(r['duration'] for r in rows if r['voice'] == v and r['split'] == s) / 3600 for s in SPLITS}
        for v in VOICES
    }
    left = np.zeros(len(VOICES))
    split_color = {'train': BLUE[550], 'validation': BLUE[350], 'test': BLUE[250]}
    for s in SPLITS:
        w = np.array([hours[v][s] for v in VOICES])
        ax.barh(ypos, w, left=left, height=0.55, color=split_color[s], edgecolor='white', linewidth=1.5, label=tr(s))
        left += w
    bar_end_labels(ax, ypos, left, lambda x: tr('{x} h').format(x=f'{x:.2f}'))
    ax.set_yticks(ypos, VOICES)
    ax.set_xlabel(tr('hours'))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlim(0, left.max() * 1.15)
    summary['hours'] = {v: {s: round(h, 3) for s, h in hs.items()} for v, hs in hours.items()}
    save(
        fig,
        out,
        'hours',
        tr('Hours of speech per voice and split'),
        tr('{n} utterances, {h} h after cleaning').format(
            n=f'{len(rows):,}', h=f'{sum(r["duration"] for r in rows) / 3600:.2f}'
        ),
        legend=(*ax.get_legend_handles_labels(), {'ncol': 3}),
    )
    plt.close(fig)

    # 2. cleaning: original -> silence trimmed -> filtered
    fig, ax = plt.subplots(figsize=size(3.2, 2.6))
    stages = [
        ('original recordings', 'original_hours', BLUE[250]),
        ('after silence trimming', 'trimmed_hours', BLUE[450]),
        ('after ASR filtering (final)', 'final_hours', BLUE[650]),
    ]
    h = 0.24
    for k, (label, key, color) in enumerate(stages):
        y = ypos + (1 - k) * (h + 0.03)
        vals = [proc[v][key] for v in VOICES]
        ax.barh(y, vals, height=h, color=color, label=tr(label))
        bar_end_labels(ax, y, vals, lambda x: f'{x:.1f}')
    ncol_stages = 1 if PAPER else 3
    ax.set_yticks(ypos, VOICES)
    ax.set_xlabel(tr('hours'))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    tot = {key: sum(proc[v][key] for v in VOICES) for _, key, _ in stages}
    ax.set_xlim(0, max(proc[v]['original_hours'] for v in VOICES) * 1.12)
    summary['cleaning'] = proc
    save(
        fig,
        out,
        'cleaning',
        tr('Effect of cleaning'),
        tr(
            '{a} h recorded → {b} h after trimming silence → {c} h after dropping {n} mismatched or cut-off utterances'
        ).format(
            a=f'{tot["original_hours"]:.1f}',
            b=f'{tot["trimmed_hours"]:.1f}',
            c=f'{tot["final_hours"]:.1f}',
            n=sum(sum(proc[v]['dropped'].values()) for v in VOICES),
        ),
        legend=(*ax.get_legend_handles_labels(), {'ncol': ncol_stages}),
    )
    plt.close(fig)

    # 3. utterance duration, small multiples
    dur = np.array([r['duration'] for r in rows])
    bins = np.arange(0, np.ceil(dur.max()) + 0.25, 0.25)
    fig, axes = plt.subplots(len(VOICES), 1, figsize=size(5.2, 4.0), sharex=True)
    summary['duration'] = {}
    for ax, v in zip(axes, VOICES):
        d = dur[voice_idx[v]]
        ax.hist(d, bins=bins, color=VOICE_COLOR[v], edgecolor='white', linewidth=0.6)
        med = float(np.median(d))
        ax.axvline(med, color=INK, lw=1)
        median_label(ax, med, tr('median {v} s').format(v=f'{med:.1f}'))
        ax.text(1.0, 0.9, v, transform=ax.transAxes, ha='right', va='top', fontsize=FS)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        summary['duration'][v] = {
            'median': round(med, 2),
            'mean': round(float(d.mean()), 2),
            'p95': round(float(np.percentile(d, 95)), 2),
            'max': round(float(d.max()), 2),
        }
    axes[-1].set_xlabel(
        tr(lab('utterance duration, s (after trimming; 0.15 s of silence kept at each edge)', 'utterance duration, s'))
    )
    fig.supylabel(tr('utterances'), color=INK2, fontsize=7.5 if PAPER else 9)
    save(fig, out, 'duration', tr('Utterance duration'), tr('Histogram per voice, 0.25 s bins'))
    plt.close(fig)

    # 4. speaking rate
    fig, ax = plt.subplots(figsize=size(2.8, 2.1))
    data = [rate[voice_idx[v]] for v in VOICES]
    bp = ax.boxplot(
        data[::-1],
        positions=np.arange(len(VOICES)),
        orientation='horizontal',
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={'color': INK, 'linewidth': 1.2},
        whiskerprops={'color': INK2},
        capprops={'color': INK2},
    )
    for patch, v in zip(bp['boxes'], VOICES[::-1]):
        patch.set_facecolor(VOICE_COLOR[v])
        patch.set_edgecolor('white')
    ax.set_yticks(np.arange(len(VOICES)), VOICES[::-1])
    summary['speaking_rate'] = {}
    for k, v in enumerate(VOICES[::-1]):
        med = float(np.median(rate[voice_idx[v]]))
        q3 = float(np.percentile(rate[voice_idx[v]], 75))
        ax.text(q3, k + 0.3, f'{med:.1f}', fontsize=FS2, ha='left', va='bottom', color=INK)
        summary['speaking_rate'][v] = round(med, 2)
    ax.set_xlabel(tr(lab('phonemes per second (ipa-uk phonemes / utterance duration)', 'phonemes per second')))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    save(
        fig,
        out,
        'speaking_rate',
        tr('Speaking rate'),
        tr('Box: quartiles, line: median (labelled), whiskers: 1.5 IQR; outliers not drawn'),
    )
    plt.close(fig)

    # 5. F0, small multiples on a log axis
    fig, axes = plt.subplots(len(VOICES), 1, figsize=size(5.2, 4.0), sharex=True)
    edges = np.geomspace(60, 500, 80)
    summary['f0'] = {}
    for ax, v in zip(axes, VOICES):
        f = np.concatenate([f0s[i] for i in np.where(voice_idx[v])[0]])
        ax.hist(f, bins=edges, color=VOICE_COLOR[v], edgecolor='white', linewidth=0.5, density=True)
        med = float(np.median(f))
        p5, p95 = np.percentile(f, [5, 95])
        ax.axvline(med, color=INK, lw=1)
        median_label(ax, med, tr('median {v} Hz').format(v=f'{med:.0f}'))
        ax.text(1.0, 0.9, v, transform=ax.transAxes, ha='right', va='top', fontsize=FS)
        ax.set_yticks([])
        summary['f0'][v] = {'median': round(med, 1), 'p5': round(float(p5), 1), 'p95': round(float(p95), 1)}
    axes[-1].set_xscale('log')
    ticks = [60, 80, 100, 150, 200, 300, 400, 500]
    axes[-1].set_xticks(ticks, [str(t) for t in ticks])
    axes[-1].minorticks_off()
    axes[-1].set_xlabel(tr(lab('F0, Hz (log scale; voiced 10 ms frames, WORLD DIO + StoneMask)', 'F0, Hz (log scale)')))
    save(
        fig,
        out,
        'f0',
        tr('Fundamental frequency'),
        tr(
            'Distribution of F0 over all voiced frames, per voice; the low tail is partly creaky voice, partly octave errors'
        ),
    )
    plt.close(fig)

    # 6. CER of the ASR transcript
    cer = np.array([r['cer'] for r in rows])
    cbins = [
        ('0', lambda c: c == 0),
        ('0–0.05', lambda c: (c > 0) & (c <= 0.05)),
        ('0.05–0.1', lambda c: (c > 0.05) & (c <= 0.1)),
        ('0.1–0.25', lambda c: (c > 0.1) & (c <= 0.25)),
        ('> 0.25', lambda c: c > 0.25),
    ]
    colors = [BLUE[250], BLUE[350], BLUE[450], BLUE[550], BLUE[650]]
    fig, ax = plt.subplots(figsize=size(2.6, 1.9))
    left = np.zeros(len(VOICES))
    summary['cer'] = {}
    for (label, f), color in zip(cbins, colors):
        share = np.array([f(cer[voice_idx[v]]).mean() * 100 for v in VOICES])
        ax.barh(ypos, share, left=left, height=0.55, color=color, edgecolor='white', linewidth=1.5, label=label)
        if label == '0':
            for y, s in zip(ypos, share):
                ax.text(s / 2, y, f'{s:.0f}%', ha='center', va='center', fontsize=FS2, color=INK)
        for v, s in zip(VOICES, share):
            summary['cer'].setdefault(v, {})[label] = round(float(s), 2)
        left += share
    ax.set_yticks(ypos, VOICES)
    ax.set_xlim(0, 100)
    ax.set_xlabel(tr('% of utterances'))
    save(
        fig,
        out,
        'cer',
        tr('Agreement of text and audio'),
        tr('CER of the w2v-bert-v6 transcript against the text (case, punctuation, apostrophes ignored)'),
        legend=(
            *ax.get_legend_handles_labels(),
            {'ncol': 5, 'title': 'CER', 'title_fontsize': FS, 'alignment': 'right'},
        ),
    )
    plt.close(fig)

    # 7. phoneme frequencies: two panels of horizontal bars, most frequent at the top
    items = ph_freq.most_common()
    half = (len(items) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 5.6) if PAPER else (6.5, 7.6), sharex=True)
    for ax, chunk in zip(axes, (items[:half], items[half:])):
        y = np.arange(half - 1, half - 1 - len(chunk), -1)
        ax.barh(y, [n for _, n in chunk], height=0.7, color=BLUE[450])
        ax.set_yticks(y, [p for p, _ in chunk], fontsize=8 if PAPER else 8.5)
        ax.set_ylim(-0.6, half - 0.4)
        ax.set_xscale('log')
        if LANG == 'he':
            plain_log(ax.xaxis)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        for yy, (_, n) in zip(y, chunk):
            ax.text(n, yy, f' {n:,}', va='center', ha='left', fontsize=6.5 if PAPER else 7, color=INK2)
    axes[0].set_xlim(1, max(n for _, n in items) * 8)
    for ax in axes:
        ax.set_xlabel(tr('occurrences (log scale)'))
    total = sum(ph_freq.values())
    summary['phonemes'] = {'total': total, 'inventory': len(items), 'counts': dict(items)}
    save(
        fig,
        out,
        'phonemes',
        tr('Phoneme frequencies'),
        tr('{n} phonemes, {k} distinct (ipa-uk on text_stressed), most to least frequent').format(
            n=f'{total:,}', k=len(items)
        ),
    )
    plt.close(fig)

    json.dump(summary, open(out / 'summary.json', 'w'), indent=1, ensure_ascii=False)
    print('saved summary.json')


if __name__ == '__main__':
    main()
