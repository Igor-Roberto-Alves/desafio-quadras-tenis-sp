"""Etapa 7. Material de auditoria: mosaicos PNG anotados + planilha CSV de rótulos.

Rótulo por célula auditada:
  n_tp      detecções mantidas (vermelhas, numeradas) que são quadras de tênis descobertas
  n_missed  quadras de tênis descobertas com centro dentro do quadrado amarelo e NÃO contadas,
            inclusive as rejeitadas pelo verificador (contorno laranja)
  y_true    n_tp + n_missed
Uma quadra = uma superfície de jogo. Coberta (telhado/balão), poliesportiva, beach tennis
e padel não contam.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL_COLS = ["cell_id", "stratum", "has_det", "y_pred", "n_tp", "n_missed", "y_true",
              "uncertain", "notes", "labeler"]


def render_cell(img_path, cell_dets, cfg: dict, size: int = 512):
    from PIL import Image, ImageDraw
    g, px = cfg["grid"], cfg["imagery"]["px"]
    im = Image.open(img_path).convert("RGB").resize((size, size))
    dr = ImageDraw.Draw(im)
    k = size / px
    tot = g["cell_m"] + 2 * g["margin_m"]
    m = g["margin_m"] / tot * size
    dr.rectangle([m, m, size - m, size - m], outline=(255, 230, 0), width=2)
    j = 0
    for r in cell_dets.itertuples(index=False):
        pts = [(getattr(r, f"p{2*q}") * k, getattr(r, f"p{2*q+1}") * k) for q in range(4)]
        if r.kept:
            color = (255, 0, 0)                      # contada
        elif bool(getattr(r, "kept_geom", False)):
            color = (255, 140, 0)                    # passou na geometria, rejeitada pelo verificador
        else:
            color = (150, 150, 150)                  # descartada no pós-processamento
        dr.polygon(pts, outline=color, width=2)
        if r.kept:  # só as detecções mantidas (contadas) são numeradas
            j += 1
            dr.text((pts[0][0] + 2, pts[0][1] + 2), str(j), fill=(255, 255, 255))
    return im


def make_mosaics(audit: pd.DataFrame, dets: pd.DataFrame, cfg: dict, tile_dir_fn, out_dir: Path, per: int = 4):
    from PIL import Image, ImageDraw
    out_dir.mkdir(parents=True, exist_ok=True)
    size, cols = 512, 2
    paths = []
    for b in range(0, len(audit), per):
        chunk = audit.iloc[b:b + per]
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * size, rows * (size + 22)), (0, 0, 0))
        dr = ImageDraw.Draw(canvas)
        for i, r in enumerate(chunk.itertuples(index=False)):
            cd = dets[dets.cell_id == r.cell_id].sort_values("score", ascending=False)
            im = render_cell(tile_dir_fn(r.cell_id), cd, cfg, size)
            x, y = (i % cols) * size, (i // cols) * (size + 22)
            canvas.paste(im, (x, y + 22))
            dr.text((x + 4, y + 4), f"{r.cell_id} | estrato {r.stratum} | det={r.y_pred}", fill=(255, 255, 0))
        p = out_dir / f"mosaico_{b // per:03d}.png"
        canvas.save(p)
        paths.append(p)
    return paths


def label_template(audit: pd.DataFrame) -> pd.DataFrame:
    t = audit[["cell_id", "stratum", "has_det", "y_pred"]].copy()
    for c in ("n_tp", "n_missed", "y_true", "uncertain"):
        t[c] = pd.NA
    t["notes"] = ""
    t["labeler"] = ""
    return t[LABEL_COLS]
