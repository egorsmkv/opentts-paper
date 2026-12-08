"""Draw the social preview image (1200x630) for the paper site. Usage: python og.py <out.png>"""

import math
import sys

from PIL import Image, ImageDraw, ImageFont

B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
R = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
W, H = 1200, 630
im = Image.new('RGB', (W, H), '#ffffff')
d = ImageDraw.Draw(im)
d.rectangle([0, 0, W, 14], fill='#1b64be')
cols = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
# waveform-like bars in the speaker colours
x = 70
for i in range(64):
    h = 14 + int(52 * abs(math.sin(i * 0.55) * math.cos(i * 0.13)))
    d.rounded_rectangle([x, 480 - h, x + 9, 480 + h], radius=4, fill=cols[(i // 13) % 5])
    x += 16.5
d.text((70, 70), 'OpenTTS-UK', font=ImageFont.truetype(B, 84), fill='#191919')
f = ImageFont.truetype(R, 36)
d.text((70, 180), 'A Cleaned and Annotated Multi-Speaker', font=f, fill='#191919')
d.text((70, 225), 'Ukrainian Text-to-Speech Corpus', font=f, fill='#191919')
d.text(
    (70, 300),
    '24.45 h · 48 kHz · 5 speakers · 23,738 utterances · stress marks',
    font=ImageFont.truetype(R, 28),
    fill='#5f6368',
)
d.text((70, 345), 'Paper · audio samples · TTS benchmark', font=ImageFont.truetype(R, 28), fill='#5f6368')
d.text((70, 575), 'Yehor Smoliakov · IITS NAS of Ukraine', font=ImageFont.truetype(R, 24), fill='#5f6368')
d.text((W - 70, 575), 'egorsmkv.github.io/opentts-paper', font=ImageFont.truetype(R, 24), fill='#1b64be', anchor='ra')
im.save(sys.argv[1], optimize=True)
