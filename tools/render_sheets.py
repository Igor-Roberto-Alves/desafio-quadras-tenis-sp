"""Folhas para rotular: 2 células por imagem, tile inteiro a 768 px, núcleo amarelo,
detecções (vermelho = contada, laranja = rejeitada pelo verificador, cinza = filtro geom.), OSM em ciano."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, 'src')
from quadras.config import load_config  # noqa
OUT = Path(sys.argv[1])
cfg = load_config('configs/default.yaml') if False else None
a = pd.read_csv('outputs/interim/sample_phase2b.csv')
lab = pd.read_csv('data/labels/main/labels.csv')
a = lab[['cell_id']].merge(a, on='cell_id', how='left')
d = gpd.read_file('outputs/interim/detections.gpkg')
osm = gpd.read_file('data/raw/osm_tennis.gpkg').to_crs('EPSG:31983')
S, PX, M, CELL = 768, 1024, 25, 250
TOT = CELL + 2 * M
font = ImageFont.load_default(size=16)
def panel(r):
    tile = Path(f'data/tiles/ORTO_RGB_2020_1024/{r.cell_id}.jpg')
    if not tile.exists():
        cands = list(Path('data/tiles').rglob(f'{r.cell_id}*'))
        tile = cands[0]
    im = Image.open(tile).convert('RGB').resize((S, S))
    dr = ImageDraw.Draw(im)
    k = S / PX
    m = M / TOT * S
    dr.rectangle([m, m, S - m, S - m], outline=(255, 230, 0), width=2)
    X0, Y1 = r.x0 - M, r.y0 + CELL + M
    def w2p(x, y):
        return ((x - X0) / TOT * S, (Y1 - y) / TOT * S)
    from shapely.geometry import box
    bb = box(X0, r.y0 - M, X0 + TOT, Y1)
    for g in osm[osm.intersects(bb)].geometry:
        geoms = getattr(g, 'geoms', [g])
        for gg in geoms:
            if gg.geom_type == 'Point':
                x, y = w2p(gg.x, gg.y); dr.ellipse([x-5, y-5, x+5, y+5], outline=(0, 230, 255), width=2)
            else:
                dr.line([w2p(*p) for p in gg.exterior.coords], fill=(0, 230, 255), width=1)
    cd = d[d.cell_id == r.cell_id]
    j = 0
    for q in cd.itertuples():
        pts = [(getattr(q, f'p{2*i}') * k, getattr(q, f'p{2*i+1}') * k) for i in range(4)]
        if q.kept:
            col = (255, 0, 0); j += 1; tag = str(j)
        elif q.kept_geom:
            col = (255, 140, 0); tag = 'R'
        else:
            col = (160, 160, 160); tag = None
        dr.polygon(pts, outline=col, width=2)
        if tag:
            x, y = max(pts, key=lambda p: p[1])
            dr.text((x + 3, y), tag, fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    head = Image.new('RGB', (S, 24), (0, 0, 0))
    ImageDraw.Draw(head).text((6, 3), f'#{r.Index} {r.cell_id} | {r.stratum} | det={int(r.y_pred)} | osm={int(r.n_osm)}', fill=(255, 255, 0), font=font)
    out = Image.new('RGB', (S, S + 24)); out.paste(head, (0, 0)); out.paste(im, (0, 24))
    return out
rows = list(a.itertuples())
for b in range(0, len(rows), 2):
    ps = [panel(r) for r in rows[b:b+2]]
    sheet = Image.new('RGB', (2 * S + 8, S + 24), (40, 40, 40))
    for i, p in enumerate(ps):
        sheet.paste(p, (i * (S + 8), 0))
    sheet.save(OUT / f'f{b//2:03d}.jpg', quality=88)
print(len(rows))
