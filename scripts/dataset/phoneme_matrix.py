"""Phoneme bigram (diphone) coverage matrix for opentts-uk.

Reads the `text_stressed` column of voices/<voice>/<split>.parquet, converts it to IPA with
ipa-uk (https://github.com/patriotyk/ipa-uk, a port of the Wiktionary uk-pron module; it uses the
stress marks), splits the IPA into phonemes, counts pairs of adjacent phonemes inside words
(# marks a word edge) and draws a heatmap.

Usage: python scripts/phoneme_matrix.py [repo root] [out.png]
FIG_LANG=<code>: translate the labels with scripts/figure_labels.json (default English).
Requires: pyarrow, numpy, matplotlib,
          ipa-uk @ git+https://github.com/patriotyk/ipa-uk@3faf05e
"""

import glob
import json
import os
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ipa_uk import ipa

TIE = '\u0361'
MODIFIERS = {'ʲ', 'ː', '\u032f'}  # palatalisation, length, non-syllabic
VOWEL_BASES = ['a', 'ɐ', 'ɛ', 'e', 'ɪ', 'i', 'ɔ', 'o', 'u', 'ʊ']
CONS_BASES = [
    'p',
    'b',
    'm',
    'f',
    'ʋ',
    'w',
    'ʍ',
    't',
    'd',
    'n',
    's',
    'z',
    't͡s',
    'd͡z',
    'l',
    'ɫ',
    'r',
    'ʃ',
    'ʒ',
    't͡ʃ',
    'd͡ʒ',
    'j',
    'k',
    'ɡ',
    'x',
    'ɦ',
]


def phonemes(ipa_word):
    """split an IPA word into phonemes: base letter (+ tie-barred second letter) + modifiers"""
    out, i, w = [], 0, ipa_word.replace('ˈ', '').replace('ˌ', '')
    while i < len(w):
        p = w[i]
        i += 1
        if i < len(w) and w[i] == TIE:
            p += w[i : i + 2]
            i += 2
        while i < len(w) and w[i] in MODIFIERS:
            p += w[i]
            i += 1
        out.append(p)
    return out


def sort_key(p):
    base = p.rstrip('ʲː\u032f')
    order = VOWEL_BASES + CONS_BASES
    k = order.index(base) if base in order else len(order)
    return (base not in VOWEL_BASES, k, 'ʲ' in p, 'ː' in p, '\u032f' in p, p)


def bigrams(text_stressed):
    for w in re.findall(r'[^\s.,!?—:;«»\"()-]+', ipa(text_stressed, check_accent=False)):
        ph = ['#'] + phonemes(w) + ['#']
        yield from pairwise(ph)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    out = sys.argv[2] if len(sys.argv) > 2 else str(root / 'assets' / 'phoneme_matrix.png')
    total, per_voice, unigrams = Counter(), {}, Counter()
    for f in sorted(glob.glob(str(root / 'voices' / '*' / '*.parquet'))):
        voice = Path(f).parent.name
        c = per_voice.setdefault(voice, Counter())
        for t in pq.read_table(f, columns=['text_stressed']).column('text_stressed').to_pylist():
            for a, b in bigrams(t):
                c[(a, b)] += 1
                unigrams[b] += 1
    for c in per_voice.values():
        total.update(c)

    PHONEMES = ['#'] + sorted({p for p in unigrams if p != '#'}, key=sort_key)
    n_vowels = sum(1 for p in PHONEMES[1:] if not sort_key(p)[0])
    idx = {p: k for k, p in enumerate(PHONEMES)}
    m = np.zeros((len(PHONEMES), len(PHONEMES)))
    for (a, b), n in total.items():
        m[idx[a], idx[b]] = n
    m[idx['#'], idx['#']] = np.nan  # empty word: not a pair

    possible = int(np.isfinite(m).sum())
    seen = int((m > 0).sum())
    print(f'pairs seen: {seen} of {possible}')
    print('| voice | phoneme pairs seen | pairs seen ≥ 10 times |')
    print('|---|---|---|')
    for v, c in per_voice.items():
        print(f'| {v} | {len(c)} | {sum(1 for n in c.values() if n >= 10)} |')
    print(f'| all | {seen} | {int((m >= 10).sum())} |')
    print('phonemes:', len(PHONEMES) - 1)
    print('rarest phonemes:', unigrams.most_common()[:-11:-1])

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    ink, ink2, zero = '#191919', '#666666', '#efefef'
    ramp = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
    cmap = LinearSegmentedColormap.from_list('blue', ramp)
    cmap.set_bad(zero)

    lang = os.environ.get('FIG_LANG', 'en')
    tr = json.load(open(Path(__file__).parent / 'figure_labels.json'))[lang] if lang != 'en' else {}
    _ = lambda text: tr.get(text, text)  # noqa: E731
    fonts = {
        'ar': ['Noto Sans Arabic', 'DejaVu Sans'],
        'he': ['Noto Sans Hebrew', 'DejaVu Sans'],
        'zh': ['DejaVu Sans', 'Noto Sans CJK SC'],
        'ja': ['DejaVu Sans', 'Noto Sans CJK JP'],
        'ko': ['DejaVu Sans', 'Noto Sans CJK KR'],
        'hi': ['DejaVu Sans', 'Noto Sans Devanagari'],
    }
    plt.rcParams.update(
        {
            'font.family': fonts.get(lang, ['DejaVu Sans']),
            'text.color': ink,
            'axes.labelcolor': ink2,
            'xtick.color': ink2,
            'ytick.color': ink2,
        }
    )
    paper = os.environ.get('PAPER') == '1'  # page-width version without title, for the paper
    size = 6.4 if paper else 6 + 0.2 * len(PHONEMES)
    tick_fs, lab_fs = (4.6, 7.5) if paper else (9, 11)
    fig, ax = plt.subplots(figsize=(size + 0.4 if paper else size + 1, size), dpi=110)
    shown = np.where(m > 0, m, np.nan)
    im = ax.imshow(shown, cmap=cmap, norm=LogNorm(vmin=1, vmax=np.nanmax(m)), interpolation='nearest')
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(PHONEMES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(PHONEMES)), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.5 if paper else 1.5)
    ax.tick_params(which='minor', length=0)
    ax.set_xticks(range(len(PHONEMES)), PHONEMES, fontsize=tick_fs, rotation=90)
    ax.set_yticks(range(len(PHONEMES)), PHONEMES, fontsize=tick_fs)
    ax.tick_params(which='major', length=0 if paper else 3.5, pad=1.5 if paper else 3.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel(_('next phoneme'), fontsize=lab_fs, labelpad=4 if paper else 8)
    ax.set_ylabel(_('phoneme'), fontsize=lab_fs)
    for s in ax.spines.values():
        s.set_visible(False)
    # group separators: word edge | vowels | consonants
    for k in (1, 1 + n_vowels):
        ax.axhline(k - 0.5, color=ink2, lw=0.8)
        ax.axvline(k - 0.5, color=ink2, lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(_('count (log scale)'), color=ink2, fontsize=lab_fs)
    cb.ax.tick_params(labelsize=6 if paper else 9)
    if lang == 'he':  # Noto Sans Hebrew has no digits and mathtext does not fall back
        import math

        from matplotlib.ticker import FuncFormatter

        sup = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')
        cb.ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: (
                    '10' + str(round(math.log10(v))).translate(sup)
                    if v > 0 and abs(math.log10(v) - round(math.log10(v))) < 1e-9
                    else ''
                )
            )
        )
    if paper:
        fig.savefig(out, bbox_inches='tight', facecolor='white')
        print('saved', out)
        return
    cb.outline.set_visible(False)
    ax.annotate(
        _('opentts-uk: phoneme pairs inside words, all voices'),
        xy=(0, 1),
        xycoords='axes fraction',
        xytext=(0, 62),
        textcoords='offset points',
        fontsize=15,
        ha='left',
        va='bottom',
    )
    ax.annotate(
        _(
            '{seen} of {possible} possible pairs occur; gray = never occurs. '
            '# = word edge. IPA from ipa-uk (stress-aware).'
        ).format(seen=seen, possible=possible),
        xy=(0, 1),
        xycoords='axes fraction',
        xytext=(0, 44),
        textcoords='offset points',
        fontsize=10.5,
        color=ink2,
        ha='left',
        va='bottom',
    )
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
