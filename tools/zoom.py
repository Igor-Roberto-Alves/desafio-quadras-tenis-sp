"""uso: zoom.py OUT.jpg IDX:x,y[,half_m] ...  (x,y no painel de 768 px; baixa 0,12 m/px do WMS)"""
import sys, io, requests
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, 'src')
from quadras.config import load_config
from quadras.imagery import wms_url, UA
cfg = load_config('configs/default.yaml')
import os
lab = pd.read_csv(os.environ.get('ZOOM_INDEX', 'data/labels/blind/cell_index.csv'))
S, M, CELL = 768, 25, 250; TOT = CELL + 2 * M
font = ImageFont.load_default(size=16)
ims = []
for spec in sys.argv[2:]:
    idx, rest = spec.split(':'); p = [float(v) for v in rest.split(',')]
    x, y = p[0], p[1]; half = p[2] if len(p) > 2 else 30
    cid = lab.cell_id[int(idx)]; x0, y0 = map(int, cid.split('_'))
    X = x0 - M + x / S * TOT; Y = y0 + CELL + M - y / S * TOT
    b = (X - half, Y - half, X + half, Y + half)
    url, prm = wms_url(cfg, b, cfg['crs_metric']); px = int(2 * half / 0.12); prm.update(width=px, height=px)
    r = requests.get(url, params=prm, headers=UA, timeout=60)
    im = Image.open(io.BytesIO(r.content)).convert('RGB').resize((500, 500))
    ImageDraw.Draw(im).text((6, 4), f'#{idx} ({int(x)},{int(y)}) {int(2*half)} m', fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    ims.append(im)
cols = min(3, len(ims)); rows = (len(ims) + cols - 1) // cols
out = Image.new('RGB', (cols * 504, rows * 504), (40, 40, 40))
for i, im in enumerate(ims):
    out.paste(im, ((i % cols) * 504, (i // cols) * 504))
out.save(sys.argv[1], quality=88)
