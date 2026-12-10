"""Etapas 4-5. Detector YOLO com caixas orientadas (OBB) pré-treinado no DOTA v1.

O DOTA tem a classe "tennis court" em imagens aéreas de 0,1-4,5 m/px.
Usamos zero-shot (sem ajuste fino) nesta primeira versão.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd


def load_detector(weights: str):
    from ultralytics import YOLO
    return YOLO(weights)


def class_id(model, name: str) -> int:
    for k, v in model.names.items():
        if v.lower().replace("-", " ") == name.lower():
            return int(k)
    raise ValueError(f"classe {name!r} não encontrada em {model.names}")


def detect(model, items: list[tuple[str, str]], cfg: dict, log) -> pd.DataFrame:
    """items = [(cell_id, caminho_da_imagem)]. Devolve uma linha por detecção com o
    polígono em pixels (x1..y4) e o score."""
    d = cfg["detector"]
    cid = class_id(model, d["class_name"])
    rows, t0 = [], time.perf_counter()
    B = d["batch"]
    for s in range(0, len(items), B):
        chunk = items[s:s + B]
        res = model.predict([p for _, p in chunk], imgsz=d["imgsz"], conf=d["conf"], iou=d["iou"],
                            classes=[cid], device="cpu", verbose=False)
        for (cell, _), r in zip(chunk, res):
            if r.obb is None or len(r.obb) == 0:
                continue
            polys = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)
            confs = r.obb.conf.cpu().numpy()
            for poly, c in zip(polys, confs):
                rows.append({"cell_id": cell, "score": float(c), **{f"p{k}": float(v) for k, v in enumerate(poly)}})
        done = s + len(chunk)
        if done % (B * 25) == 0 or done == len(items):
            el = time.perf_counter() - t0
            log.log("detect_progress", done=done, of=len(items), elapsed_s=round(el, 1),
                    s_per_tile=round(el / done, 3))
    return pd.DataFrame(rows, columns=["cell_id", "score"] + [f"p{k}" for k in range(8)])
