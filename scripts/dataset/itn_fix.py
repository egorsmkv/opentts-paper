"""Run ukrainian_itn and undo its case changes on words it did not rewrite."""
import difflib, re
from ukrainian_itn import normalize

TOK = re.compile(r"\w[\w'’ʼ-]*|[^\w\s]", re.UNICODE)


# phrases kept as words:
#   "другого дня" (= the next day), read by the grammar as "14:00";
#   "пів години", "півгодини", "півтори години", which become "0.5 год" / "1.5 год";
#   "Сорокова Миля" (a place name), which becomes "40-а Миля";
#   collective numerals ("десятьох", "двадцятьох"), which lose their form ("10").
PROTECT = re.compile(r"(?i)\b(?:другого|третього|четвертого|п'ятого) дня\b"
                     r"|\bпів\s?годин\w*|\bпівтори\s+годин\w*"
                     r"|\bсороков\w*\s+мил\w*"
                     r"|\b\w+ьох\b")


def itn(text):
    parts, pos = [], 0
    for m in PROTECT.finditer(text):
        parts.append(_itn(text[pos:m.start()]) if text[pos:m.start()].strip() else text[pos:m.start()])
        parts.append(m.group(0)); pos = m.end()
    if not parts:
        return _itn(text)
    rest = text[pos:]
    parts.append(_itn(rest) if rest.strip() and re.search(r'\w', rest) else rest)
    return ''.join(parts)


def _itn(text):
    lead = text[:len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    core = text.strip()
    return lead + _itn_core(core) + trail if core else text


def _itn_core(text):
    out = normalize(text)
    if out.lower() == text.lower():
        return text                       # nothing rewritten: only case moved
    a, b = TOK.findall(text), TOK.findall(out)
    sm = difflib.SequenceMatcher(a=[t.lower() for t in a], b=[t.lower() for t in b], autojunk=False)
    fixed = list(b)
    for i, j, n in sm.get_matching_blocks():
        fixed[j:j + n] = a[i:i + n]       # keep original spelling of unchanged tokens
    # re-insert using the spacing of the ITN output
    res, pos = [], 0
    for tok, orig in zip(b, fixed):
        k = out.index(tok, pos)
        res.append(out[pos:k]); res.append(orig); pos = k + len(tok)
    res.append(out[pos:])
    return ''.join(res)
