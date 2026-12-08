import re

from num2words import num2words  # required: without it digits are dropped and every CER changes


def norm(t):
    t = t.lower().replace('́', '').replace('ʼ', "'").replace('’', "'").replace('ё', 'е')
    t = re.sub(r'\d+', lambda m: ' ' + num2words(int(m.group(0)), lang='uk') + ' ', t)
    t = re.sub(r"[^a-zа-яґєії' ]", ' ', t.replace('-', ' '))
    t = t.replace("'", '')  # ASR often drops apostrophes: Дартаньян / Д'Артаньян
    return ' '.join(t.split())


def align(r, h):
    """Levenshtein with backtrace; returns (distance, leading ref deletions, trailing ref deletions)."""
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri, row, prev = r[i - 1], d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != h[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            ops.append('M' if r[i - 1] == h[j - 1] else 'S')
            i -= 1
            j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append('D')
            i -= 1
        else:
            ops.append('I')
            j -= 1
    ops.reverse()

    def edge(seq):
        k = 0
        for o in seq:
            if o == 'M':
                break
            if o == 'D':
                k += 1
        return k

    return d[n][m], edge(ops), edge(reversed(ops))


def score(ref, hyp):
    r, h = norm(ref), norm(hyp)
    dist, lead, trail = align(r, h)
    return dist / max(len(r), 1), lead, trail


def cer(ref, hyp):
    return score(ref, hyp)[0]
