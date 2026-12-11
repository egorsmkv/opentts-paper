# Apply i18n/<lang>/tab_labels.json to paper/tab_tts.tex -> i18n/<lang>/tab_tts.tex
import json
import re
import sys

src, lab, out = sys.argv[1:4]
L = json.load(open(lab))
s = open(src).read()
W = L['_wrappers']
RAW = L.get('_raw_labels', {})
found = re.search(r'\\caption\{(.*)\}\n', s)
if found is None:
    sys.exit(f'{src}: no \\caption{{...}} line')
cap = found.group(1)
k1 = next(k for k in L if k.startswith('Automatic evaluation'))
assert cap.startswith(k1), 'caption mismatch'
m = re.match(
    r'SIM of two recordings of the same speaker is ([\d.]+) on average, of two different speakers ([\d.]+)\.$',
    cap[len(k1) :],
)
assert m
k2 = next(k for k in L if k.startswith('SIM of two'))
newcap = L[k1] + L[k2].replace('{sim_same:.3f}', m.group(1)).replace('{sim_other:.3f}', m.group(2))
s = s.replace(cap, newcap, 1)


def lab_f(t):
    return W['label'] % L[t]


lines = s.split('\n')
outl = []
for ln in lines:
    if ln.startswith('\\begin{tabular}'):
        outl += [W['tabular_begin'], ln]
        continue
    if ln == '\\end{tabular}':
        outl += [ln, W['tabular_end']]
        continue
    if '\\itshape' in ln:
        for k in sorted(L, key=len, reverse=True):  # longest first: one heading key is a prefix of another
            if k.startswith('\\itshape') and k in ln:
                ln = ln.replace(k, L[k])
                break
    elif ln.startswith('System &'):
        ln = lab_f('System') + ln[len('System') :]
        ln = ln.replace('& Fail &', '& ' + lab_f('Fail') + ' &')
    elif '{All}' in ln:
        ln = ln.replace('{All}', '{' + lab_f('All') + '}')
    elif any(ln.startswith('\\quad ' + k + ' &') for k in RAW):  # labels inserted as they are, without the wrapper
        k = next(k for k in RAW if ln.startswith('\\quad ' + k + ' &'))
        ln = '\\quad ' + RAW[k] + ln[len('\\quad ' + k) :]
    else:
        for k in ('Recordings, same sentences', 'GrainSpeech voices', 'Recordings'):
            mm = re.match(r'^(\\q*uad )?' + re.escape(k) + ' &', ln)
            if mm:
                ln = (mm.group(1) or '') + lab_f(k) + ln[len(mm.group(1) or '') + len(k) :]
                break
    outl.append(ln)
open(out, 'w').write('\n'.join(outl))
