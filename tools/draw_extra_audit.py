"""Sorteio (uma única vez) de auditoria extra nos sub-estratos SEM detecção de B e C.

    uv run python tools/draw_extra_audit.py [FOLHAS_DIR]

Grava data/labels/main/audit_extra.csv (versionado; `make audit` anexa essas células à amostra de
auditoria) e, se pedido, folhas 2x2 para rotular. Não sorteia de novo se o arquivo já existir.

Sorteio em lotes (BATCHES): amostra aleatória simples entre as da fase 2a com d_design=0 que
ainda não foram auditadas. Ficam fora as usadas no treino/validação do ajuste fino (fundo escolhido
ao acaso em data/finetune/manifest.csv), para os rótulos continuarem valendo para o modelo ajustado.
União da amostra original (30) com a extra = amostra aleatória simples do sub-estrato.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# lotes fixados antes de olhar as imagens de cada um: (lote, semente, {estrato: nº de células})
BATCHES = [(1, 20261205 + 2, {"B": 45, "C": 45}),
           (2, 20261205 + 3, {"B": 150})]      # lote 2: B sem detecção concentrava 87% da variância
OUT = Path("data/labels/main/audit_extra.csv")


def draw() -> pd.DataFrame:
    e = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["cell_id", "stratum", "batch"])
    if "batch" not in e:
        e["batch"] = 1
    todo = [b for b in BATCHES if b[0] not in set(e.batch)]
    if todo:
        s = pd.read_csv("outputs/interim/sample_with_pred.csv")
        s = s.merge(pd.read_csv("data/labels/main/design_phase2a.csv")[["cell_id", "d_design"]], on="cell_id")
        used = set(pd.read_csv("outputs/interim/sample_phase2b.csv").cell_id) | set(e.cell_id)
        man = Path("data/finetune/manifest.csv")
        if man.exists():
            used |= set(pd.read_csv(man).cell_id)
        for batch, seed, sizes in todo:
            rng = np.random.default_rng(seed)
            for h, n in sizes.items():
                pool = s[(s.stratum == h) & (s.d_design == 0) & ~s.cell_id.isin(used)].sort_values("cell_id")
                pick = pool.iloc[np.sort(rng.choice(len(pool), n, replace=False))]
                used |= set(pick.cell_id)
                e = pd.concat([e, pick[["cell_id", "stratum"]].assign(batch=batch)], ignore_index=True)
    e.to_csv(OUT, index=False)
    return e


def sheets(e: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    S, m = 768, 25 / 300 * 768
    ps = []
    first = int(e.index[e.batch == e.batch.max()][0])      # folhas só do último lote
    for i, r in e.iloc[first:].iterrows():
        im = Image.open(f"data/tiles/ORTO_RGB_2020_1024/{r.cell_id}.jpg").convert("RGB").resize((S, S))
        d = ImageDraw.Draw(im)
        d.rectangle([m, m, S - m, S - m], outline=(255, 230, 0), width=2)
        d.text((6, 3), f"E{i} {r.cell_id} {r.stratum}", fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        ps.append(im)
    for b in range(0, len(ps), 4):
        sh = Image.new("RGB", (2 * S + 8, 2 * S + 8), (255, 0, 255))
        for k, p in enumerate(ps[b:b + 4]):
            sh.paste(p, ((k % 2) * (S + 8), (k // 2) * (S + 8)))
        sh.save(out / f"b{b // 4:02d}.jpg", quality=88)
    print(len(range(0, len(ps), 4)), "folhas")


if __name__ == "__main__":
    e = draw()
    print(e.stratum.value_counts().to_dict())
    if len(sys.argv) > 1:
        sheets(e, Path(sys.argv[1]))
