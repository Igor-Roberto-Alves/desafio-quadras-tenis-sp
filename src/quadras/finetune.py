"""Experimento: ajuste fino do YOLO11s-OBB em ortofotos de São Paulo.

    uv run python -m quadras.finetune build   # monta data/finetune/ (imagens + rótulos OBB + yaml)
    uv run python -m quadras.finetune train   # treina na CPU e grava models/yolo11s-obb-sp.pt

REGRA DURA: nenhuma célula auditada (data/labels/<run>/labels.csv) entra no treino ou na
validação, nem como parte da margem de um recorte vizinho (a área do núcleo de 250 m de
uma célula auditada é pintada de cinza nos recortes vizinhos). Se o detector visse essas
células, os erros medidos na auditoria encolheriam e a estimativa por diferença ficaria
viesada. O desenho da auditoria (design_phase2a.csv) está congelado, então o modelo novo
pode ser reestimado com os mesmos rótulos.

Rótulos:
  * positivos OSM: polígonos `sport=tennis` -> retângulo orientado mínimo em pixels;
  * pseudo-rótulos: detecções do modelo zero-shot que passaram no verificador por "linhas"
    com line_score alto e não tocam o OSM (o OSM é incompleto: sem isso, quadras reais
    não mapeadas viram "fundo");
  * regiões ignoradas (pintadas de cinza, nem positivas nem negativas): pontos OSM sem
    polígono, quadras cortadas pela borda (< `min_inside` dentro), detecções aprovadas pelo
    verificador mas sem confiança para pseudo-rótulo;
  * fundo: recortes B/C sem detecção e sem OSM + recortes com candidatas rejeitadas pelo
    verificador (poliesportivas etc.) deixadas sem rótulo.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

GRAY = (114, 114, 114)          # cor de preenchimento do letterbox do YOLO
DOTA_NAMES = ['plane', 'ship', 'storage tank', 'baseball diamond', 'tennis court', 'basketball court',
              'ground track field', 'harbor', 'bridge', 'large vehicle', 'small vehicle', 'helicopter',
              'roundabout', 'soccer ball field', 'swimming pool']


# ---------------------------------------------------------------- coordenadas
def metric_to_px(xy, x0: float, y0: float, cell_m: float = 250, margin_m: float = 25, px: int = 1024) -> np.ndarray:
    """EPSG:31983 -> pixels do recorte da célula (x0, y0) (canto inf. esquerdo do núcleo).
    Inversa de `postprocess.px_poly_to_metric`: o y da imagem cresce para baixo."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    size = cell_m + 2 * margin_m
    minx, maxy = x0 - margin_m, y0 + cell_m + margin_m
    return np.column_stack([(xy[:, 0] - minx) / size * px, (maxy - xy[:, 1]) / size * px])


def obb_label(poly, x0: float, y0: float, cell_m: float = 250, margin_m: float = 25, px: int = 1024) -> list[float]:
    """Polígono métrico -> 8 coordenadas normalizadas [0,1] do retângulo orientado mínimo
    (formato YOLO OBB `cls x1 y1 ... x4 y4`)."""
    r = poly.minimum_rotated_rectangle
    pts = metric_to_px(list(r.exterior.coords)[:4], x0, y0, cell_m, margin_m, px) / px
    return np.clip(pts, 0.0, 1.0).ravel().round(6).tolist()


def format_label(cls: int, coords: list[float]) -> str:
    return f"{cls} " + " ".join(f"{v:.6f}" for v in coords)


# ---------------------------------------------------------------- dataset
def _core(x0, y0, cell_m):
    from shapely.geometry import box
    return box(x0, y0, x0 + cell_m, y0 + cell_m)


def build_dataset(config: str = "configs/default.yaml", out_dir: str = "data/finetune",
                  pseudo_min_line: float = 0.6, min_inside: float = 0.7, max_bg_frac: float = 0.2,
                  val_frac: float = 0.15, point_ignore_m: float = 40.0, classes: str = "dota") -> dict:
    """Monta o dataset YOLO OBB a partir das saídas do run principal (só leitura)."""
    import geopandas as gpd
    from PIL import Image, ImageDraw
    from shapely.geometry import box
    from shapely.ops import unary_union

    from .config import load_config
    from .imagery import tile_path
    from .grid import tile_bounds

    cfg = load_config(config)
    seed = cfg["seed"]
    g = cfg["grid"]
    cell_m, margin_m = g["cell_m"], g["margin_m"]
    im = cfg["imagery"]
    px = im["px"]
    interim = Path(cfg["outputs"]) / "interim"
    out = Path(out_dir)

    s = pd.read_csv(interim / "sample_phase2a.csv")
    audited = set(pd.read_csv(Path("data/labels") / cfg["run_name"] / "labels.csv").cell_id)
    osm = gpd.read_file("data/raw/osm_tennis.gpkg").to_crs(cfg["crs_metric"])
    det = gpd.read_file(interim / "detections.gpkg")
    for b in ("kept_geom", "verify_pass"):
        det[b] = det[b].map(lambda v: str(v).lower() in ("true", "1")).astype(bool)   # gpkg grava str/NaN

    # núcleos auditados (pintados de cinza onde aparecem na margem de recortes vizinhos)
    xy = s.set_index("cell_id")[["x0", "y0"]]
    aud_cores = gpd.GeoSeries([_core(*xy.loc[c], cell_m) for c in audited if c in xy.index], crs=cfg["crs_metric"])
    aud_union = unary_union(list(aud_cores)) if len(aud_cores) else None

    osm_poly = osm[osm.geom_type != "Point"].geometry.reset_index(drop=True)
    osm_pts = osm[osm.geom_type == "Point"].geometry.reset_index(drop=True)
    osm_union = unary_union(list(osm_poly))

    cand = det[det.kept_geom & ~det.cell_id.isin(audited)]
    pseudo_m = (cand.verify_reason == "linhas") & (cand.line_score >= pseudo_min_line) & \
        ~cand.geometry.intersects(osm_union)
    pseudo = cand[pseudo_m]
    # aprovadas pelo verificador mas sem pseudo-rótulo e fora do OSM: ignoradas (cinza)
    ambig = cand[cand.verify_pass & ~pseudo_m & ~cand.geometry.intersects(osm_union)]
    rejected = det[det.kept_geom & ~det.verify_pass & ~det.cell_id.isin(audited)]

    pos = gpd.GeoDataFrame({"source": ["osm"] * len(osm_poly) + ["pseudo"] * len(pseudo)},
                           geometry=list(osm_poly) + list(pseudo.geometry), crs=cfg["crs_metric"])
    ign = gpd.GeoDataFrame(geometry=list(ambig.geometry) + [p.buffer(point_ignore_m / 2, cap_style=3) for p in osm_pts],
                           crs=cfg["crs_metric"])
    pos_sidx, ign_sidx = pos.sindex, ign.sindex

    pool = s[~s.cell_id.isin(audited)].copy()
    pool["tile"] = [tile_path(im["cache_dir"], c, im["layer"], px) for c in pool.cell_id]
    pool = pool[pool.tile.map(Path.exists)]

    def tile_content(r):
        tb = box(*tile_bounds(r.x0, r.y0, cell_m, margin_m))
        audit_part = aud_union.intersection(tb) if aud_union is not None else None
        audit_part = None if audit_part is None or audit_part.is_empty else audit_part
        labels, masks = [], []
        for j in pos_sidx.query(tb, predicate="intersects"):
            p, src = pos.geometry.iloc[j], pos.source.iloc[j]
            vis = p.intersection(tb)
            if audit_part is not None:
                vis = vis.difference(audit_part)
            if vis.area >= min_inside * p.area:
                labels.append((src, vis))
            elif not vis.is_empty:
                masks.append(p.intersection(tb))
        for j in ign_sidx.query(tb, predicate="intersects"):
            q = ign.geometry.iloc[j]
            if not any(q.intersects(lp) and q.intersection(lp).area > 0.1 * q.area for _, lp in labels):
                masks.append(q.intersection(tb))
        if audit_part is not None:
            masks.append(audit_part)
        return labels, masks

    content = {r.cell_id: tile_content(r) for r in pool.itertuples()}
    has_pos = {c for c, (lab, _) in content.items() if lab}
    any_det = set(det.cell_id)
    rej_cells = set(rejected.cell_id) - has_pos
    rng = np.random.default_rng(seed)

    pos_cells = sorted(has_pos)
    hard_bg = sorted(c for c in rej_cells if c in content)
    # fundo "fácil": B/C sem detecção alguma no recorte, sem OSM e sem regiões ignoradas
    easy_pool = sorted(c for c, (lab, msk) in content.items()
                       if not lab and not msk and c not in any_det and c not in rej_cells
                       and pool.set_index("cell_id").stratum[c] in ("B", "C"))
    max_bg = int(np.floor(max_bg_frac / (1 - max_bg_frac) * len(pos_cells)))
    hard_bg = list(rng.permutation(hard_bg)[:max_bg])
    n_easy = max(0, max_bg - len(hard_bg))
    easy_bg = sorted(rng.permutation(easy_pool)[:n_easy].tolist())
    cells = pos_cells + sorted(hard_bg) + easy_bg
    kind = {**{c: "pos" for c in pos_cells}, **{c: "hard_bg" for c in hard_bg}, **{c: "easy_bg" for c in easy_bg}}
    assert not (set(cells) & audited), "célula auditada no dataset"

    # split 85/15 por célula, estratificado por tipo de imagem
    split = {}
    for k in ("pos", "hard_bg", "easy_bg"):
        cs = sorted(c for c in cells if kind[c] == k)
        perm = rng.permutation(cs)
        n_val = int(round(val_frac * len(cs)))
        split.update({c: "val" for c in perm[:n_val]})
        split.update({c: "train" for c in perm[n_val:]})

    if out.exists():
        shutil.rmtree(out)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    cls = DOTA_NAMES.index("tennis court") if classes == "dota" else 0
    info = pool.set_index("cell_id")
    rows = []
    for c in cells:
        r = info.loc[c]
        labels, masks = content[c]
        dst = out / "images" / split[c] / f"{c}.jpg"
        if masks:
            img = Image.open(r.tile).convert("RGB")
            d = ImageDraw.Draw(img)
            for m in masks:
                for part in getattr(m, "geoms", [m]):
                    if part.geom_type != "Polygon" or part.is_empty:
                        continue
                    d.polygon([tuple(p) for p in metric_to_px(list(part.exterior.coords), r.x0, r.y0, cell_m, margin_m, px)],
                              fill=GRAY)
            img.save(dst, quality=95)
        else:
            shutil.copy(r.tile, dst)
        lines = [format_label(cls, obb_label(p, r.x0, r.y0, cell_m, margin_m, px)) for _, p in labels]
        (out / "labels" / split[c] / f"{c}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"cell_id": c, "stratum": r.stratum, "split": split[c], "kind": kind[c],
                     "n_osm": sum(src == "osm" for src, _ in labels),
                     "n_pseudo": sum(src == "pseudo" for src, _ in labels), "n_masks": len(masks)})
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    names = DOTA_NAMES if classes == "dota" else ["tennis court"]
    (out / "dataset.yaml").write_text(
        f"# gerado por quadras.finetune.build_dataset (seed {seed}); células auditadas excluídas\n"
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))

    by = man.groupby(["split", "kind"]).agg(images=("cell_id", "size"), osm=("n_osm", "sum"),
                                            pseudo=("n_pseudo", "sum"))
    stats = {
        "images": int(len(man)), "train": int((man.split == "train").sum()), "val": int((man.split == "val").sum()),
        "pos_images": len(pos_cells), "hard_bg_images": len(hard_bg), "easy_bg_images": len(easy_bg),
        "bg_frac": round((len(hard_bg) + len(easy_bg)) / len(man), 3),
        "labels_osm": int(man.n_osm.sum()), "labels_pseudo": int(man.n_pseudo.sum()),
        "pseudo_detections_selected": int(len(pseudo)), "ambiguous_detections_ignored": int(len(ambig)),
        "rejected_candidates_non_audited": int(len(rejected)),
        "images_with_masks": int((man.n_masks > 0).sum()),
        "audited_cells_excluded": len(audited), "audited_in_dataset": int(man.cell_id.isin(audited).sum()),
        "phase2a_tiles_available_non_audited": int(len(pool)),
        "by_split_kind": {f"{a}/{b}": v for (a, b), v in by.to_dict("index").items()},
        "classes": classes, "class_id": cls, "pseudo_min_line": pseudo_min_line, "min_inside": min_inside,
        "seed": seed,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------- treino
def train(data: str = "data/finetune/dataset.yaml", weights: str = "models/yolo11s-obb.pt",
          project: str = "outputs/experiments/finetune", name: str = "train", epochs: int = 25,
          imgsz: int = 1024, batch: int = 4, freeze: int = 10, hours: float = 3.0, patience: int = 8,
          threads: int = 4, workers: int = 2, out_weights: str = "models/yolo11s-obb-sp.pt", seed: int = 20261205) -> dict:
    """Treino na CPU com threads limitadas (há outro processo usando a máquina)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO(weights)
    model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, freeze=freeze, time=hours,
                patience=patience, workers=workers, device="cpu", seed=seed, deterministic=False,
                project=str(Path(project).resolve()), name=name, exist_ok=True, plots=True,
                # aéreo: sem "em pé"; GSD fixo -> pouca variação de escala
                flipud=0.5, fliplr=0.5, degrees=0.0, scale=0.2, mosaic=1.0, close_mosaic=3,
                hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, lr0=0.002, optimizer="AdamW", warmup_epochs=1, cos_lr=False)
    wall = time.perf_counter() - t0
    run = Path(project) / name
    best = run / "weights" / "best.pt"
    Path(out_weights).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out_weights)
    res = pd.read_csv(run / "results.csv")
    res.columns = [c.strip() for c in res.columns]
    i = int(res["metrics/mAP50-95(B)"].idxmax()) if "metrics/mAP50-95(B)" in res else len(res) - 1
    summary = {"wall_s": round(wall, 1), "epochs_run": int(len(res)), "best_epoch": int(res.epoch.iloc[i]),
               **{k: float(res[k].iloc[i]) for k in res.columns if k.startswith("metrics/")},
               "weights": out_weights, "imgsz": imgsz, "batch": batch, "freeze": freeze, "threads": threads}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", default="configs/default.yaml")
    b.add_argument("--out", default="data/finetune")
    b.add_argument("--pseudo-min-line", type=float, default=0.6)
    b.add_argument("--classes", choices=["dota", "single"], default="dota")
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/finetune/dataset.yaml")
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--imgsz", type=int, default=1024)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--freeze", type=int, default=10)
    t.add_argument("--hours", type=float, default=3.0)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build_dataset(a.config, a.out, a.pseudo_min_line, classes=a.classes), indent=2))
    else:
        print(json.dumps(train(a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, freeze=a.freeze,
                               hours=a.hours, threads=a.threads, workers=a.workers), indent=2))


if __name__ == "__main__":
    main()
