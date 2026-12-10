"""Explorador interativo do pipeline (HTML autocontido em outputs/<run>/explorer/index.html).

Mostra cada etapa com os arquivos de código, configuração, saídas e logs, e as três etapas
de classificação de uma detecção, com exemplos reais e o motivo de cada descarte:
  1  detector YOLO OBB (score)                       src/quadras/detect.py
  2  filtros geométricos (núcleo da célula, município, área, proporção)   src/quadras/postprocess.py
  3  verificação no recorte ampliado (linhas/gradiente, círculo, paleta)  src/quadras/verify.py
"""
from __future__ import annotations

import ast
import base64
import colorsys
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

STEP_INFO = [
    ("osm", "OSM", "Linha de base: quadras com leisure=pitch + sport=tennis no OpenStreetMap (Overpass) e limite "
     "municipal do IBGE. Serve de rótulo fraco para calibrar e avaliar.",
     ["src/quadras/osm.py"], ["area"], ["data/raw/osm_tennis.gpkg", "outputs/tables/osm_summary.json"]),
    ("grid", "Grade", "Células de 250 m sem sobreposição (unidade de amostragem e de contagem) e estratos "
     "A (tem quadra OSM), B (até 1 km de uma) e C (resto).",
     ["src/quadras/grid.py"], ["grid"], ["outputs/interim/cells.gpkg", "outputs/tables/strata.csv"]),
    ("sample", "Amostra 2a", "Sorteia as células que recebem imagem e detector: A inteiro (censo), 1.500 de B e "
     "1.500 de C.", ["src/quadras/sampling.py"], ["sampling"], ["outputs/interim/sample_phase2a.csv"]),
    ("download", "Download", "Ortofoto RGB 2020 do GeoSampa por WMS, recorte de 300 m (célula + 25 m de borda) a "
     "0,29 m/px, com cache, retomada e limite de taxa.", ["src/quadras/imagery.py"], ["imagery"],
     ["data/tiles/"]),
    ("detect", "Detecção", "Etapa de classificação 1. YOLO11s-OBB pré-treinado no DOTA (classe tennis court), "
     "zero-shot, conf >= 0,25.", ["src/quadras/detect.py"], ["detector"], ["outputs/interim/detections_raw.csv"]),
    ("postprocess", "Pós-processamento", "Etapa de classificação 2. Pixels para metros, atribuição pela célula "
     "que contém o centróide, recorte no município e filtros de área e proporção.",
     ["src/quadras/postprocess.py"], ["postprocess"],
     ["outputs/interim/detections.gpkg", "outputs/interim/sample_with_pred.csv", "outputs/tables/eval_vs_osm.json"]),
    ("verify", "Verificação", "Etapa de classificação 3. Recorte ampliado a 0,12 m/px, alinhado à caixa: planta "
     "oficial das linhas, orientação do gradiente, círculo central e paleta de cor.",
     ["src/quadras/verify.py", "src/quadras/imagery.py"], ["verify"],
     ["outputs/interim/verify_features.csv", "outputs/tables/verify_calibration.json",
      "outputs/tables/verify_reasons.csv", "outputs/figures/verify_rejeitadas.png"]),
    ("audit", "Auditoria", "Sorteia células com e sem detecção em cada estrato e gera mosaicos e a planilha "
     "de rótulos manuais.", ["src/quadras/audit.py", "src/quadras/sampling.py"], ["sampling"],
     ["data/labels/main/labels.csv", "data/labels/main/mosaicos/", "outputs/interim/sample_phase2b.csv"]),
    ("estimate", "Estimativa", "Estimador por diferença (contagem do modelo + correção pelo erro na auditoria) e "
     "por expansão, com IC por bootstrap. Exige os rótulos.", ["src/quadras/estimate.py"], ["estimation"],
     ["outputs/tables/estimate.json"]),
    ("report", "Relatório", "Mapa interativo, GeoJSON das quadras e figuras.", ["src/quadras/report.py"], [],
     ["outputs/maps/quadras.html", "outputs/maps/quadras_detectadas.geojson"]),
]

CODE_REFS = {
    "detect": [("src/quadras/detect.py", "detect")],
    "postprocess": [("src/quadras/postprocess.py", "to_geo"), ("src/quadras/postprocess.py", "apply_filters")],
    "verify": [("src/quadras/verify.py", "line_match"), ("src/quadras/verify.py", "circle_strength"),
               ("src/quadras/verify.py", "color_features"), ("src/quadras/verify.py", "decide")],
    "estimate": [("src/quadras/estimate.py", "_per_stratum")],
    "grid": [("src/quadras/grid.py", "assign_strata")],
}

REASON_TXT = {
    "fora_do_nucleo": "O centróide caiu na borda de 25 m do recorte, que pertence à célula vizinha. Descartar "
                      "aqui evita contar a mesma quadra duas vezes (não é erro do detector).",
    "fora_do_municipio": "O centróide está fora do limite do município.",
    "area_pequena": "Área da caixa abaixo de 130 m² (quadra oficial ~261 m²; com escape ~650 m²).",
    "area_grande": "Área da caixa acima de 600 m² (provável complexo de várias quadras ou campo).",
    "proporcao": "Proporção comprimento/largura fora de 1,6–4,0 (quadra oficial = 2,17).",
    "poliesportiva?": "Círculo central detectado (Hough). Tênis não tem curvas: é quadra poliesportiva "
                      "(futsal/basquete), fora pela definição.",
    "piscina?": "Superfície ciano saturada e sem linhas de quadra.",
    "vegetacao?": "Linhas não batem com a planta e a superfície verde é texturizada e pouco uniforme.",
    "escuro/coberta?": "Superfície escura demais (sombra ou cobertura) e linhas não batem.",
    "cor_estranha": "Linhas não batem com a planta e a cor está longe da paleta das quadras do OSM.",
    "sem_geometria": "Nem as linhas batem com a planta nem as bordas estão alinhadas aos eixos da caixa.",
    "linhas": "Aprovada: as linhas brancas batem com a planta oficial.",
    "geometria+cor": "Aprovada: bordas alinhadas aos eixos e cor dentro da paleta, sem alertas.",
    "sem_dado": "Aprovada por falta de recorte (conservador).",
}


def _rel(target: str, html_dir: Path) -> str:
    return os.path.relpath(ROOT / target, html_dir)


def _code(path: str, name: str) -> dict:
    src = (ROOT / path).read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            lines = src.splitlines()[node.lineno - 1:node.end_lineno]
            return {"path": path, "name": name, "line": node.lineno, "code": "\n".join(lines)}
    return {"path": path, "name": name, "line": 1, "code": ""}


def _last_events(log_dir: Path, step: str) -> dict:
    files = sorted(log_dir.glob(f"{step}_*.jsonl"))
    ev = {}
    for f in files:
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("stage") not in ("start",) and not d["stage"].endswith("_progress"):
                ev[d["stage"]] = {k: v for k, v in d.items() if k not in ("ts", "stage")}
    return ev


def _jpg(arr: np.ndarray, q: int = 80) -> str:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _tile_thumb(tile_file: Path, row, cfg, size: int = 200, half_m: float = 45.0) -> str:
    """Recorte do tile do detector em volta da caixa, com a caixa e o núcleo da célula."""
    from PIL import Image, ImageDraw
    px, g = cfg["imagery"]["px"], cfg["grid"]
    mpp = (g["cell_m"] + 2 * g["margin_m"]) / px
    im = Image.open(tile_file).convert("RGB")
    pts = [(row[f"p{2 * k}"], row[f"p{2 * k + 1}"]) for k in range(4)]
    cx, cy = np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts])
    h = half_m / mpp
    box = (int(cx - h), int(cy - h), int(cx + h), int(cy + h))
    crop = im.crop(box).resize((size, size))
    d = ImageDraw.Draw(crop)
    k = size / (2 * h)
    m = g["margin_m"] / mpp
    core = [(m - box[0]) * k, (m - box[1]) * k, (px - m - box[0]) * k, (px - m - box[1]) * k]
    d.rectangle(core, outline=(255, 214, 0), width=1)
    col = (230, 30, 30) if row["kept"] else ((255, 140, 0) if row["kept_geom"] else (170, 170, 170))
    d.polygon([((x - box[0]) * k, (y - box[1]) * k) for x, y in pts], outline=col, width=2)
    return _jpg(np.array(crop))


def _verify_views(chip: Path, bounds, poly, f: dict, res: float) -> dict:
    """Referencial alinhado (RGB com a planta), mapa de linhas (top-hat) e perfis vs gabarito."""
    import cv2
    from PIL import Image, ImageDraw
    from . import verify as V
    img = np.array(Image.open(chip).convert("RGB"))
    center, u, _, _ = V.obb_frame(poly)
    rgb = V.warp_to_frame(img, bounds, center, u, res, f["angle"], f["scale"])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    th = V.tophat(gray, res).astype(np.float32)
    H, W = th.shape
    vv = (np.arange(H) - H / 2 + 0.5) * res
    uu = (np.arange(W) - W / 2 + 0.5) * res
    pu = th[np.abs(vv) <= V.COURT_W / 2 + 0.3].mean(axis=0)
    pv = th[:, np.abs(uu) <= V.COURT_L / 2 + 0.3].mean(axis=1)
    tu = V._template(W, res, V.U_LINES, f["off_u"])
    tv = V._template(H, res, V.V_LINES, f["off_v"])
    over = Image.fromarray(rgb)
    d = ImageDraw.Draw(over)
    cu, cv_ = W / 2 + f["off_u"] / res, H / 2 + f["off_v"] / res
    L2, W2 = V.COURT_L / 2 / res, V.COURT_W / 2 / res
    for p, _ in V.U_LINES:
        x = W / 2 + (p + f["off_u"]) / res
        d.line([(x, cv_ - W2), (x, cv_ + W2)], fill=(255, 0, 255), width=1)
    for p, _ in V.V_LINES:
        y = H / 2 + (p + f["off_v"]) / res
        d.line([(cu - L2, y), (cu + L2, y)], fill=(255, 0, 255), width=1)
    thv = np.clip(th / max(np.percentile(th, 99.5), 1) * 255, 0, 255).astype(np.uint8)

    def ds(a, n=110):
        idx = np.linspace(0, len(a) - 1, n).astype(int)
        a = np.asarray(a, float)[idx]
        return (a / (a.max() or 1)).round(3).tolist()
    return {"frame": _jpg(rgb), "template": _jpg(np.array(over)), "tophat": _jpg(np.stack([thv] * 3, -1)),
            "pu": ds(pu), "tu": ds(tu), "pv": ds(pv), "tv": ds(tv)}


def _lab_to_hex(lab) -> str:
    import cv2
    rgb = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_Lab2RGB)[0, 0]
    return "#" + "".join(f"{int(np.clip(c, 0, 1) * 255):02x}" for c in rgb)


def _hsv_to_hex(h, s, v) -> str:
    if any(pd.isna(x) for x in (h, s, v)):
        return "#888888"
    r, g, b = colorsys.hsv_to_rgb(h / 360.0, s, v)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def _num(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    return round(float(x), nd)


def build(c, n_border: int = 40, n_pass: int = 40) -> Path:
    import geopandas as gpd
    from . import verify as V
    from .imagery import chip_path

    cfg = c.cfg
    out_dir = c.out / "explorer"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    g = gpd.read_file(c.interim / "detections.gpkg")
    for b in ("in_core", "in_city", "ok_geom", "kept"):
        g[b] = g[b].astype(bool)
    g["kept_geom"] = g["kept_geom"].astype(bool) if "kept_geom" in g else g["kept"]
    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    strat = s.set_index("cell_id").stratum
    vf = pd.read_csv(c.interim / "verify_features.csv").set_index("det_index") \
        if (c.interim / "verify_features.csv").exists() else pd.DataFrame()
    cal = json.loads((c.out / "tables" / "verify_calibration.json").read_text()) \
        if (c.out / "tables" / "verify_calibration.json").exists() else {}
    p, v = cfg["postprocess"], cfg["verify"]

    def reasons(r):
        out = []
        if not r.in_core:
            out.append("fora_do_nucleo")
        if not r.in_city:
            out.append("fora_do_municipio")
        if r.area_m2 < p["area_m2"]["min"]:
            out.append("area_pequena")
        if r.area_m2 > p["area_m2"]["max"]:
            out.append("area_grande")
        if not (p["aspect"]["min"] <= r.aspect <= p["aspect"]["max"]):
            out.append("proporcao")
        return out
    g["reasons"] = [reasons(r) for r in g.itertuples()]
    g["stage"] = np.where(~g.kept_geom, 2, np.where(~g.kept, 3, 0))

    # quem entra na galeria
    border = g.index[(g.stage == 2) & ~g.in_core]
    other2 = g.index[(g.stage == 2) & g.in_core]
    rej3 = g.index[g.stage == 3]
    passed = g.index[g.stage == 0]
    pos = passed[(g.loc[passed, "iou_osm"] >= v["positive_iou"]).to_numpy()]
    neg = passed[(g.loc[passed, "iou_osm"] < v["positive_iou"]).to_numpy()]
    pick = lambda idx, n: list(rng.choice(idx, size=min(n, len(idx)), replace=False)) if len(idx) else []
    alt = [i for i in passed if i in vf.index and vf.loc[i, "verify_reason"] != "linhas"]
    chosen = sorted(set(pick(border, n_border)) | set(other2) | set(rej3) | set(alt) |
                    set(pick(pos, n_pass // 2)) | set(pick(neg, n_pass - n_pass // 2)))

    items = []
    for i in chosen:
        r = g.loc[i]
        it = {"id": int(i), "cell": r.cell_id, "stratum": strat.get(r.cell_id, "?"), "score": _num(r.score),
              "area": _num(r.area_m2, 0), "aspect": _num(r.aspect, 2), "iou_osm": _num(r.iou_osm, 2),
              "osm": bool(r.iou_osm >= v["positive_iou"]), "stage": int(r.stage),
              "reasons": list(r.reasons), "thumb": _tile_thumb(c.tile(r.cell_id), r, cfg)}
        if i in vf.index:
            f = vf.loc[i]
            it["v"] = {k: _num(f.get(k)) for k in ("line_score", "r_u", "r_v", "grad_axis_frac", "circle_strength",
                                                  "palette_dist", "white_frac", "uniformity", "texture")}
            it["v"].update({k: bool(f.get(k)) for k in ("pool_like", "vegetation_like", "too_dark",
                                                        "multisport_like", "palette_outlier", "verify_pass")})
            it["v"]["surface_class"] = f.surface_class
            it["v"]["reason"] = f.verify_reason
            it["v"]["swatch"] = _hsv_to_hex(f.surface_h, f.surface_s, f.surface_v)
            if r.stage == 3:
                it["reasons"] = [f.verify_reason]
            center, _, long_m, _ = V.obb_frame(r.geometry)
            b = V.chip_bounds(center, long_m, v["min_side_m"])
            cp = chip_path(v["cache_dir"], cfg["imagery"]["layer"], v["res_m"], b)
            if cp.exists():
                it["views"] = _verify_views(cp, b, r.geometry, f.to_dict(), v["res_m"])
        if r.stage == 0:
            it["reasons"] = [it.get("v", {}).get("reason", "linhas")]
        items.append(it)

    # funil e contagens por motivo
    def count(mask_reason):
        return {k: int(n) for k, n in mask_reason.items()}
    st2 = g[g.stage == 2].reasons.apply(lambda x: x[0])
    st3 = vf.loc[vf.verify_pass == False, "verify_reason"] if len(vf) else pd.Series(dtype=str)  # noqa: E712
    funnel = {"raw": int(len(g)), "after2": int(g.kept_geom.sum()), "after3": int(g.kept.sum()),
              "drop2": count(st2.value_counts()), "drop3": count(st3.value_counts()),
              "cells": int(len(s)), "cells_with_det": int((s.y_pred > 0).sum())}

    html_dir = out_dir
    log_dir = c.out / "logs"
    steps = []
    for key, title, desc, code, cfg_keys, outs in STEP_INFO:
        steps.append({
            "key": key, "title": title, "desc": desc, "cmd": f"make {key}",
            "code": [{"path": x, "href": _rel(x, html_dir)} for x in code],
            "outputs": [{"path": x, "href": _rel(x, html_dir), "exists": (ROOT / x).exists()} for x in outs],
            "config": {k: cfg[k] for k in cfg_keys if k in cfg},
            "events": _last_events(log_dir, key),
            "snippets": [{**_code(pth, nm), "href": _rel(pth, html_dir)} for pth, nm in CODE_REFS.get(key, [])],
        })

    data = {
        "run": cfg["run_name"], "steps": steps, "items": items, "funnel": funnel,
        "reason_txt": REASON_TXT,
        "thresholds": {"area": p["area_m2"], "aspect": p["aspect"], "conf": cfg["detector"]["conf"],
                       "t_line": _num(cal.get("t_line")), "t_grad": _num(cal.get("t_grad")),
                       "t_pal": _num(cal.get("t_pal"), 1), "circle_min": v["flags"]["circle_min"],
                       "res_zoom": v["res_m"], "target_recall": v["target_recall_osm"],
                       "n_positive": cal.get("n_positive"),
                       "palette": [_lab_to_hex(x) for x in cal.get("palette_lab", [])]},
        "links": {k: _rel(x, html_dir) for k, x in {
            "config": "configs/default.yaml", "makefile": "Makefile", "definicoes": "docs/definicoes.md",
            "features": f"{c.interim.relative_to(ROOT) if c.interim.is_absolute() else c.interim}/verify_features.csv",
            "rejeitadas": f"{c.out}/figures/verify_rejeitadas.png", "mapa": f"{c.out}/maps/quadras.html",
            "labels": f"data/labels/{cfg['run_name']}/labels.csv"}.items()},
    }
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    path = out_dir / "index.html"
    path.write_text(html)
    return path


TEMPLATE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Explorador do pipeline</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e3e2dd;--accent:#1f6feb;
--ok:#1a7f37;--warn:#b35900;--bad:#c62828;--chip:#efeee9;--code:#f2f1ec;--mag:#c000c0}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141413;--panel:#1d1d1b;--ink:#ecebe6;
--muted:#a3a29c;--line:#33332f;--accent:#58a6ff;--ok:#3fb950;--warn:#e3a33b;--bad:#ff6b6b;--chip:#2a2a27;--code:#232320}}
:root[data-theme="dark"]{--bg:#141413;--panel:#1d1d1b;--ink:#ecebe6;--muted:#a3a29c;--line:#33332f;--accent:#58a6ff;
--ok:#3fb950;--warn:#e3a33b;--bad:#ff6b6b;--chip:#2a2a27;--code:#232320}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 10px}h3{font-size:15px;margin:14px 0 6px}
.muted{color:var(--muted)}a{color:var(--accent)}code,pre{font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.kpi b{display:block;font-size:22px}.kpi span{color:var(--muted);font-size:13px}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.step{border:1px solid var(--line);background:var(--panel);border-radius:999px;padding:6px 12px;cursor:pointer;font-size:14px}
.step.cls{border-color:var(--accent)}.step.sel{background:var(--accent);color:#fff;border-color:var(--accent)}
.arrow{color:var(--muted)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:12px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
ul.files{margin:4px 0;padding-left:18px}ul.files li{word-break:break-all}
.missing{color:var(--muted);text-decoration:line-through}
pre{background:var(--code);padding:10px;border-radius:8px;overflow:auto;max-height:340px}
details summary{cursor:pointer;margin:6px 0}
table.kv{border-collapse:collapse;font-size:13px}table.kv td{padding:2px 10px 2px 0;vertical-align:top}
.funnel{display:flex;flex-direction:column;gap:8px}
.frow{display:grid;grid-template-columns:170px 1fr 70px;gap:10px;align-items:center}
.bar{height:22px;background:var(--accent);border-radius:4px;opacity:.85}
.drops{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 6px 180px}
.chip{background:var(--chip);border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:13px;cursor:pointer}
.chip.on{background:var(--ink);color:var(--bg)}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
.tab{border:1px solid var(--line);background:var(--panel);border-radius:8px;padding:8px 14px;cursor:pointer;font-weight:600}
.tab.on{border-color:var(--accent);box-shadow:inset 0 -3px 0 var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin-top:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden;cursor:pointer}
.card img{display:block;width:100%;aspect-ratio:1;object-fit:cover}
.card .meta{padding:6px 8px;font-size:12.5px}
.tag{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:999px;margin:2px 4px 0 0;background:var(--chip)}
.tag.ok{color:var(--ok)}.tag.bad{color:var(--bad)}.tag.warn{color:var(--warn)}
.checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:10px 0}
.check{border:1px solid var(--line);border-radius:10px;padding:10px}
.check h4{margin:0 0 4px;font-size:14px}
.sw{display:inline-block;width:18px;height:18px;border-radius:4px;vertical-align:middle;border:1px solid var(--line);margin-right:4px}
dialog{border:none;border-radius:14px;padding:0;max-width:min(1000px,96vw);width:100%;background:var(--panel);color:var(--ink)}
dialog::backdrop{background:rgba(0,0,0,.55)}
.dhead{display:flex;justify-content:space-between;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel)}
.dbody{padding:14px 16px}.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
.imgs figure{margin:0}.imgs img{width:100%;border-radius:6px;display:block}.imgs figcaption{font-size:12px;color:var(--muted)}
.why{border-left:4px solid var(--bad);padding:6px 10px;background:var(--code);border-radius:4px;margin:8px 0}
.why.ok{border-color:var(--ok)}
.ev{font-size:13px;margin:3px 0;word-break:break-word}.imgs.one{grid-template-columns:minmax(0,340px)}
button.x{border:1px solid var(--line);background:var(--chip);color:var(--ink);border-radius:8px;padding:4px 10px;cursor:pointer}
svg.prof{width:100%;height:90px;background:var(--code);border-radius:6px}
.legend{font-size:12px;color:var(--muted)}
@media (max-width:640px){.frow{grid-template-columns:110px 1fr 50px}.drops{margin-left:0}}
</style>
</head>
<body>
<main>
<h1>Quadras de tênis em São Paulo · explorador do pipeline</h1>
<div class="muted" id="sub"></div>
<div class="kpis" id="kpis"></div>

<h2>1. Pipeline</h2>
<div class="muted">Clique numa etapa para ver o que ela faz, o comando, os arquivos de código, a configuração, as saídas e os números do último log. As etapas com borda azul são as três de classificação.</div>
<div class="flow" id="flow" style="margin-top:10px"></div>
<div class="panel" id="stepPanel"></div>

<h2>2. Funil de classificação</h2>
<div class="muted">Cada detecção do YOLO passa por três etapas. Clique num motivo para ver os exemplos que caíram por ele.</div>
<div class="panel funnel" id="funnel"></div>

<h2>3. As três etapas, com exemplos</h2>
<div class="tabs" id="tabs"></div>
<div class="panel" id="stageInfo"></div>
<div class="chips" id="filters" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:12px"></div>
<div class="grid" id="grid"></div>
<p class="muted" id="gridNote"></p>
</main>

<dialog id="dlg"><div class="dhead"><b id="dTitle"></b><button class="x" onclick="dlg.close()">fechar</button></div><div class="dbody" id="dBody"></div></dialog>

<script>
const D = /*__DATA__*/null;
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = (x, d=2) => x == null ? "—" : Number(x).toLocaleString("pt-BR", {maximumFractionDigits: d});
const T = D.thresholds, F = D.funnel;
const RLABEL = {fora_do_nucleo:"fora do núcleo", fora_do_municipio:"fora do município", area_pequena:"área pequena",
  area_grande:"área grande", proporcao:"proporção", "poliesportiva?":"poliesportiva?", "piscina?":"piscina?",
  "vegetacao?":"vegetação?", "escuro/coberta?":"escuro/coberta?", cor_estranha:"cor estranha", sem_geometria:"sem geometria",
  linhas:"aprovada: linhas", "geometria+cor":"aprovada: geometria+cor", sem_dado:"sem dado"};

$("#sub").innerHTML = `Execução <b>${esc(D.run)}</b> · <a href="${D.links.config}">configs/default.yaml</a> · <a href="${D.links.makefile}">Makefile</a> · <a href="${D.links.definicoes}">definições</a> · <a href="${D.links.mapa}">mapa</a> · <a href="${D.links.features}">verify_features.csv</a> · <a href="${D.links.labels}">planilha de auditoria</a>`;
$("#kpis").innerHTML = [["células com imagem", F.cells], ["células com detecção", F.cells_with_det], ["detecções brutas", F.raw],
  ["após filtros geométricos", F.after2], ["após verificação (contadas)", F.after3]]
  .map(([k, v]) => `<div class="kpi"><b>${fmt(v,0)}</b><span>${k}</span></div>`).join("");

// ---------- pipeline
const CLS = {detect:1, postprocess:2, verify:3};
let selStep = "verify";
function renderFlow(){
  $("#flow").innerHTML = D.steps.map((s,i) => `${i?'<span class="arrow">→</span>':''}<button class="step ${CLS[s.key]?'cls':''} ${s.key===selStep?'sel':''}" data-k="${s.key}">${CLS[s.key]?CLS[s.key]+' · ':''}${esc(s.title)}</button>`).join("");
  document.querySelectorAll(".step").forEach(b => b.onclick = () => {selStep = b.dataset.k; renderFlow(); renderStep();});
}
function kv(o){ return `<table class="kv">${Object.entries(o).map(([k,v]) => `<tr><td class="muted">${esc(k)}</td><td>${esc(typeof v==="object"?JSON.stringify(v):v)}</td></tr>`).join("")}</table>`; }
function renderStep(){
  const s = D.steps.find(x => x.key === selStep);
  const files = a => `<ul class="files">${a.map(f => `<li><a class="${f.exists===false?'missing':''}" href="${f.href}">${esc(f.path)}</a>${f.exists===false?' <span class="muted">(ainda não gerado)</span>':''}</li>`).join("")}</ul>`;
  const ev = Object.entries(s.events);
  $("#stepPanel").innerHTML = `<h3 style="margin-top:0">${esc(s.title)}</h3><p>${esc(s.desc)}</p>
  <p><code>${esc(s.cmd)}</code></p>
  <div class="cols"><div><b>Código</b>${files(s.code)}</div><div><b>Saídas</b>${files(s.outputs)}</div>
  <div><b>Configuração</b>${Object.keys(s.config).length?`<details><summary>${Object.keys(s.config).join(", ")}</summary>${kv(s.config)}</details>`:'<div class="muted">—</div>'}</div></div>
  <h3>Último log (${esc("outputs/logs/" + s.key + "_*.jsonl")})</h3>${ev.length?ev.map(([k,v])=>`<div class="ev"><code>${esc(k)}</code> ${Object.entries(v).map(([a,b])=>`<span class="muted">${esc(a)}</span>=${esc(typeof b==="object"?JSON.stringify(b):b)}`).join(" · ")}</div>`).join(""):'<div class="muted">sem log</div>'}
  ${s.snippets.map(c => `<details><summary>Trecho: <code>${esc(c.name)}()</code> em <a href="${c.href}">${esc(c.path)}:${c.line}</a></summary><pre>${esc(c.code)}</pre></details>`).join("")}`;
}

// ---------- funil
function renderFunnel(){
  const mx = F.raw;
  const row = (lab, n) => `<div class="frow"><div>${lab}</div><div><div class="bar" style="width:${100*n/mx}%"></div></div><div><b>${fmt(n,0)}</b></div></div>`;
  const drops = (o, stage) => `<div class="drops">${Object.entries(o).map(([k,n]) => `<span class="chip" data-s="${stage}" data-r="${esc(k)}">− ${n} ${esc(RLABEL[k]||k)}</span>`).join("")}</div>`;
  $("#funnel").innerHTML = row("1 · detecções YOLO", F.raw) + drops(F.drop2, 2) + row("2 · após filtros geométricos", F.after2) + drops(F.drop3, 3) + row("3 · após verificação", F.after3);
  document.querySelectorAll("#funnel .chip").forEach(c => c.onclick = () => { stage = +c.dataset.s; reason = c.dataset.r; renderStage(); $("#tabs").scrollIntoView({behavior:"smooth"}); });
}

// ---------- etapas e galeria
let stage = 3, reason = null;
const STAGES = {
 1: {t:"1 · Detector", info:() => `<p>O <b>YOLO11s-OBB</b> pré-treinado no DOTA procura a classe <i>tennis court</i> em cada recorte de 300 m a 0,29 m/px (<a href="${D.steps.find(s=>s.key==='detect').code[0].href}">detect.py</a>). Ele devolve caixas <b>orientadas</b> com um score; só são guardadas as com score ≥ ${T.conf}. Nada é descartado depois disso nesta etapa: os descartes começam na etapa 2.</p>
 <p class="muted">A galeria mostra as detecções de exemplo ordenadas pelo score, com o destino final de cada uma. Contorno vermelho = contada, laranja = caiu na verificação, cinza = caiu nos filtros geométricos. O quadrado amarelo é o núcleo da célula.</p>`},
 2: {t:"2 · Filtros geométricos", info:() => `<p>Em <a href="${D.steps.find(s=>s.key==='postprocess').code[0].href}">postprocess.py</a> a caixa vira polígono em metros (EPSG:31983). Ela é mantida se:</p>
 <ul><li><b>núcleo</b>: o centróide cai dentro da célula de 250 m, e não na borda de 25 m que pertence à vizinha. É isso que impede a dupla contagem.</li>
 <li><b>município</b>: o centróide está dentro do limite do IBGE.</li>
 <li><b>área</b> entre ${T.area.min} e ${T.area.max} m² e <b>proporção</b> entre ${T.aspect.min} e ${T.aspect.max} (quadra oficial: 261 m² e 2,17). Limiares calibrados no piloto.</li></ul>`},
 3: {t:"3 · Verificação (zoom)", info:() => `<p>Em <a href="${D.steps.find(s=>s.key==='verify').code[0].href}">verify.py</a> cada candidata ganha um recorte ampliado a <b>${T.res_zoom} m/px</b> (o tile do detector tem 0,29), girado para alinhar com a caixa. Com a escala conhecida, a quadra oficial tem tamanho conhecido em pixels. Três checagens:</p>
 <div class="checks">
  <div class="check"><h4>a) Linhas e gradiente</h4><b>line_score</b>: o filtro top-hat realça as faixas claras finas; os perfis ao longo dos dois eixos são correlacionados com a planta oficial (linhas de fundo, saque, laterais de duplas e simples). Aprova se ≥ <b>${fmt(T.t_line)}</b>.<br><b>grad_axis_frac</b>: fração da energia do gradiente alinhada aos eixos da caixa (textura aleatória ≈ 0,22). Limiar ${fmt(T.t_grad)}.</div>
  <div class="check"><h4>b) Círculo central</h4><b>circle_strength</b>: transformada de Hough procura um círculo de raio 1,5–3,4 m perto do centro. Tênis não tem curvas; se ≥ <b>${T.circle_min}</b>, é <b>poliesportiva</b> e sai, mesmo que as linhas batam.</div>
  <div class="check"><h4>c) Paleta de cor</h4>Classe da superfície (saibro, verde, azul, cinza, ciano…) e distância ΔE até a paleta das quadras do OSM (limiar ${fmt(T.t_pal,1)}). Paleta: ${T.palette.map(h=>`<span class="sw" style="background:${h}" title="${h}"></span>`).join("")}<br>Alertas: piscina, vegetação, escuro/coberta, sem linhas, cor estranha.</div>
 </div>
 <p><b>Regra:</b> aprova se (a) as linhas batem, <i>ou</i> se o gradiente está alinhado, a cor está na paleta e nenhum alerta disparou. Em qualquer caso, reprova se (b) achar um círculo. Os limiares de (a) e (c) mantêm ${Math.round(T.target_recall*100)}% das ${T.n_positive} candidatas que casam com o OSM; nenhum usa a auditoria manual.</p>`},
};
function itemsFor(st){
  if (st === 1) return D.items.slice().sort((a,b) => b.score - a.score);
  if (st === 2) return D.items.filter(i => i.stage === 2);
  return D.items.filter(i => i.v);
}
function renderStage(){
  $("#tabs").innerHTML = [1,2,3].map(k => `<button class="tab ${k===stage?'on':''}" data-k="${k}">${STAGES[k].t}</button>`).join("");
  document.querySelectorAll(".tab").forEach(b => b.onclick = () => { stage = +b.dataset.k; reason = null; renderStage(); });
  $("#stageInfo").innerHTML = STAGES[stage].info();
  const its = itemsFor(stage);
  const cnt = {};
  its.forEach(i => { const r = stage===1 ? (i.stage===0?"contada":"descartada na etapa "+i.stage) : i.reasons[0]; cnt[r] = (cnt[r]||0)+1; });
  $("#filters").innerHTML = `<span class="chip ${reason===null?'on':''}" data-r="">todas (${its.length})</span>` +
    Object.entries(cnt).sort((a,b)=>b[1]-a[1]).map(([k,n]) => `<span class="chip ${reason===k?'on':''}" data-r="${esc(k)}">${esc(RLABEL[k]||k)} (${n})</span>`).join("");
  document.querySelectorAll("#filters .chip").forEach(c => c.onclick = () => { reason = c.dataset.r || null; renderStage(); });
  const shown = its.filter(i => !reason || (stage===1 ? (i.stage===0?"contada":"descartada na etapa "+i.stage)===reason : i.reasons[0]===reason));
  $("#grid").innerHTML = shown.map(i => {
    const img = stage === 3 && i.views ? i.views.template : i.thumb;
    const st = i.stage===0 ? `<span class="tag ok">contada</span>` : `<span class="tag ${i.stage===3?'warn':'bad'}">caiu na etapa ${i.stage}</span>`;
    const sub = stage===3 && i.v ? `linhas ${fmt(i.v.line_score)} · círc. ${fmt(i.v.circle_strength,0)} · ${esc(i.v.surface_class)}` :
                stage===2 ? `${fmt(i.area,0)} m² · prop. ${fmt(i.aspect)}` : `score ${fmt(i.score)}`;
    return `<div class="card" data-id="${i.id}"><img loading="lazy" src="${img}" alt=""><div class="meta">${st}<span class="tag">${esc(RLABEL[i.reasons[0]]||i.reasons[0])}</span>${i.osm?'<span class="tag">OSM</span>':''}<div class="muted">${sub}</div></div></div>`;
  }).join("");
  document.querySelectorAll(".card").forEach(c => c.onclick = () => openItem(+c.dataset.id));
  const note = {2:"A galeria tem todas as que caíram por área ou proporção e uma amostra das que caíram por estar fora do núcleo.",
                3:"A galeria tem todas as rejeitadas e uma amostra das aprovadas (metade casando com o OSM).",
                1:"Amostra das detecções incluídas na página, de todas as etapas."}[stage];
  $("#gridNote").textContent = note;
}

function prof(a, t, label){
  const n = a.length, W = 440, H = 90;
  const path = arr => arr.map((y,i) => `${i?'L':'M'}${(i/(n-1)*W).toFixed(1)},${(H-6-y*(H-14)).toFixed(1)}`).join("");
  return `<div class="legend">${label}: <span style="color:var(--ink)">— perfil das linhas (top-hat)</span> · <span style="color:var(--mag)">— gabarito oficial</span></div>
  <svg class="prof" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path d="${path(t)}" fill="none" stroke="var(--mag)" stroke-width="1.5" opacity=".8"/><path d="${path(a)}" fill="none" stroke="var(--ink)" stroke-width="1.3"/></svg>`;
}
function checkRow(name, ok, detail){ return `<tr><td>${ok===null?'<span class="tag">—</span>':ok?'<span class="tag ok">ok</span>':'<span class="tag bad">falha</span>'}</td><td><b>${name}</b></td><td class="muted">${detail}</td></tr>`; }
function openItem(id){
  const i = D.items.find(x => x.id === id);
  const r0 = i.reasons[0];
  $("#dTitle").textContent = `Detecção #${i.id} · célula ${i.cell} · estrato ${i.stratum}`;
  let h = `<div class="why ${i.stage===0?'ok':''}"><b>${i.stage===0?'Contada':'Caiu na etapa '+i.stage}</b>: ${esc(RLABEL[r0]||r0)}. ${esc(D.reason_txt[r0]||'')}${i.reasons.length>1?`<br><span class="muted">Outros motivos: ${i.reasons.slice(1).map(r=>RLABEL[r]||r).join(", ")}</span>`:''}</div>`;
  h += `<table class="kv"><tr><td class="muted">score YOLO</td><td>${fmt(i.score,3)}</td><td class="muted">área</td><td>${fmt(i.area,0)} m²</td><td class="muted">proporção</td><td>${fmt(i.aspect)}</td><td class="muted">IoU com OSM</td><td>${fmt(i.iou_osm)}</td></tr></table>`;
  h += `<h3>Etapas 1 e 2 · tile do detector (0,29 m/px)</h3><div class="imgs one"><figure><img src="${i.thumb}"><figcaption>Caixa do YOLO (vermelho contada, laranja rejeitada na verificação, cinza descartada). Quadrado amarelo: núcleo da célula.</figcaption></figure></div>`;
  h += `<table class="kv" style="margin-top:8px">` +
    checkRow("núcleo da célula", !i.reasons.includes("fora_do_nucleo"), "centróide dentro dos 250 m da própria célula") +
    checkRow("área", !(i.reasons.includes("area_pequena")||i.reasons.includes("area_grande")), `${fmt(i.area,0)} m² ∈ [${T.area.min}, ${T.area.max}]`) +
    checkRow("proporção", !i.reasons.includes("proporcao"), `${fmt(i.aspect)} ∈ [${T.aspect.min}, ${T.aspect.max}]`) + `</table>`;
  if (i.v){
    const v = i.v;
    h += `<h3>Etapa 3 · recorte ampliado (${T.res_zoom} m/px), alinhado à caixa</h3>`;
    if (i.views) h += `<div class="imgs"><figure><img src="${i.views.frame}"><figcaption>Recorte alinhado (eixo longo na horizontal)</figcaption></figure>
      <figure><img src="${i.views.template}"><figcaption>Planta oficial (magenta) no melhor encaixe</figcaption></figure>
      <figure><img src="${i.views.tophat}"><figcaption>Mapa de linhas (top-hat): o que o gradiente enxerga</figcaption></figure></div>
      <div class="cols" style="margin-top:8px"><div>${prof(i.views.pu, i.views.tu, "ao longo do comprimento (r = "+fmt(v.r_u)+")")}</div><div>${prof(i.views.pv, i.views.tv, "ao longo da largura (r = "+fmt(v.r_v)+")")}</div></div>`;
    const flags = ["pool_like","vegetation_like","too_dark","palette_outlier"].filter(k => v[k]);
    h += `<table class="kv" style="margin-top:8px">` +
      checkRow("a) linhas batem com a planta", v.line_score >= T.t_line, `line_score ${fmt(v.line_score)} (limiar ${fmt(T.t_line)})`) +
      checkRow("a) gradiente alinhado aos eixos", v.grad_axis_frac >= T.t_grad, `grad_axis_frac ${fmt(v.grad_axis_frac)} (limiar ${fmt(T.t_grad)}; aleatório ≈ 0,22)`) +
      checkRow("b) sem círculo central", !v.multisport_like, `circle_strength ${fmt(v.circle_strength,1)} (poliesportiva se ≥ ${T.circle_min})`) +
      checkRow("c) cor dentro da paleta", !v.palette_outlier, `<span class="sw" style="background:${v.swatch}"></span>${esc(v.surface_class)} · ΔE ${fmt(v.palette_dist,1)} (limiar ${fmt(T.t_pal,1)}) · uniformidade ${fmt(v.uniformity)} · textura ${fmt(v.texture,1)}`) +
      checkRow("c) sem alertas", flags.length===0, flags.length ? flags.join(", ") : "nenhum") + `</table>`;
    h += `<p class="muted">Decisão: ${v.verify_pass?'<b style="color:var(--ok)">aprovada</b>':'<b style="color:var(--bad)">rejeitada</b>'} (${esc(RLABEL[v.reason]||v.reason)}). Regra: (a-linhas) ou (a-gradiente e c sem alertas), e sempre b.</p>`;
  }
  $("#dBody").innerHTML = h;
  history.replaceState(null, "", "#d=" + id);
  dlg.showModal();
}
const dlg = $("#dlg");
dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
dlg.addEventListener("close", () => history.replaceState(null, "", location.pathname + location.search));
renderFlow(); renderStep(); renderFunnel(); renderStage();
const m = location.hash.match(/^#d=(\d+)/);
if (m && D.items.some(x => x.id === +m[1])) openItem(+m[1]);
</script>
</body>
</html>
"""
