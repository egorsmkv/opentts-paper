"""Text normalisation for opentts-uk. Works on text with or without U+0301 stress marks."""

import re

A = '́'
VOW = 'аеєиіїоуюяАЕЄИІЇОУЮЯ'
L = "А-Яа-яҐґЄєІіЇї'" + A


def _w(word):
    """regex for a word allowing stress marks after any letter"""
    return (A + '?').join(map(re.escape, word)) + A + '?'


# glued particles (old orthography in the source books) -> separate words
GLUED = {
    'Невжеж': 'Невже ж',
    'невжеж': 'невже ж',
    'Алеж': 'Але ж',
    'алеж': 'але ж',
    'Аджеж': 'Адже ж',
    'аджеж': 'адже ж',
    'всеж': 'все ж',
    'Всеж': 'Все ж',
    'Щож': 'Що ж',
    'щож': 'що ж',
    'Яж': 'Я ж',
    'яж': 'я ж',
    'хтож': 'хто ж',
    'Хтож': 'Хто ж',
    'хібаж': 'хіба ж',
    'Хібаж': 'Хіба ж',
    'таж': 'та ж',
    'Таж': 'Та ж',
    'деж': 'де ж',
    'Деж': 'Де ж',
    'вжеж': 'вже ж',
    'Вжеж': 'Вже ж',
    'зпоміж': 'з-поміж',
    'Зпоміж': 'З-поміж',
}
# hyphenated words that lost the hyphen
HYPHEN = {
    'все таки': 'все-таки',
    'Все таки': 'Все-таки',
    'тут таки': 'тут-таки',
    'Тут таки': 'Тут-таки',
    'так таки': 'так-таки',
    'Так таки': 'Так-таки',
    'знову таки': 'знову-таки',
    'Знову таки': 'Знову-таки',
    'той таки': 'той-таки',
    'Той таки': 'Той-таки',
    'дійсно таки': 'дійсно-таки',
    'Дійсно таки': 'Дійсно-таки',
    'якого небудь': 'якого-небудь',
    'Тю тю': 'Тю-тю',
    'тю тю': 'тю-тю',
}


def _word_sub(text, table):
    for src, dst in table.items():
        rx = r'(?<![' + L + r'])' + re.escape(src) + r'(?![' + L + r'])'
        text = re.sub(rx, dst, text)
    return text


def fix_stress(t):
    t = re.sub(A + '+', A, t)  # repeated marks
    t = re.sub('([^' + VOW + '])' + A, r'\1', t)  # mark not after a vowel
    return t


def normalize(t):
    t = t.replace('—', ' — ')  # dashes glued to words: "так,— каже"
    t = t.replace('Ого — го', 'Ого-го')
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'^—\s*', '', t)  # leading dialogue dash
    t = re.sub(r'([,.!?])\s*—\s*', r'\1 ', t)  # dialogue dash after punctuation: ", — сказав" -> ", сказав"
    t = re.sub(r'\s*—\s*$', '', t)
    t = re.sub(r'\s+([,.!?])', r'\1', t)  # space before punctuation
    t = re.sub(r',(?=[' + L + '])', ', ', t)  # missing space after comma
    t = t.replace('!?', '?!')
    t = re.sub(r',+(?=[.!?])', '', t)  # "молоденька,." -> "молоденька."
    t = re.sub(r'([.!?]),', r'\1', t)  # "Ой!," -> "Ой!"
    t = re.sub(r',$', '.', t)
    t = _word_sub(t, GLUED)
    t = _word_sub(t, HYPHEN)
    t = re.sub(r'\s+', ' ', t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    if not re.search(r'[.!?]$', t):
        t += '.'
    return t


def strip_accents(t):
    return t.replace(A, '')


def normalize_pair(text, text_stressed):
    """Normalise text; carry the stress marks of text_stressed over by letter index."""
    assert strip_accents(text_stressed) == text
    st = fix_stress(text_stressed)
    marks, k = set(), -1
    for ch in st:
        if ch == A:
            marks.add(k)
        elif ch.isalpha():
            k += 1
    nt = normalize(text)
    assert [c.lower() for c in nt if c.isalpha()] == [c.lower() for c in text if c.isalpha()], (text, nt)
    out, k = [], -1
    for ch in nt:
        out.append(ch)
        if ch.isalpha():
            k += 1
            if k in marks:
                out.append(A)
    nts = ''.join(out)
    # words with several stress marks are ambiguous (homographs / variants): drop their marks
    nts = re.sub(r'[^\s]+', lambda m: m.group(0).replace(A, '') if m.group(0).count(A) > 1 else m.group(0), nts)
    return nt, nts
