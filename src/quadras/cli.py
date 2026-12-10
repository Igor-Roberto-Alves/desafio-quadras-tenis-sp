"""Ponto de entrada. Cada subcomando é uma etapa idempotente que lê e grava em disco.

    uv run python -m quadras.cli --config configs/default.yaml <etapa>

Etapas: osm grid sample download detect postprocess verify audit estimate report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .logging_utils import RunLogger

STEPS = ["osm", "grid", "sample", "download", "detect", "postprocess", "verify", "audit", "estimate", "estimate_census", "report", "explorer"]


class Ctx:
    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.out = Path(cfg["outputs"])
        self.interim = self.out / "interim"
        self.labels = Path("data/labels") / cfg["run_name"]
        for d in (self.out / "tables", self.out / "figures", self.out / "maps", self.interim):
            d.mkdir(parents=True, exist_ok=True)

    # artefatos compartilhados (o OSM e o limite valem para qualquer run)
    osm_raw = Path("data/raw/osm_tennis_overpass.json")
    osm_file = Path("data/raw/osm_tennis.gpkg")

    def boundary(self):
        import geopandas as gpd
        return gpd.read_file(self.cfg["area"]["boundary_file"]).to_crs(self.cfg["crs_metric"])

    def osm(self):
        import geopandas as gpd
        return gpd.read_file(self.osm_file).to_crs(self.cfg["crs_metric"])

    def tile(self, cell_id):
        from .imagery import tile_path
        im = self.cfg["imagery"]
        return tile_path(im["cache_dir"], cell_id, im["layer"], im["px"])


def step_osm(c: Ctx):
    from . import osm
    a = c.cfg["area"]
    with c.log.timed("boundary_ibge"):
        b = osm.fetch_boundary(a["ibge_code"], Path(a["boundary_file"]))
    bm = b.to_crs(c.cfg["crs_metric"])
    c.log.log("boundary", area_km2=round(float(bm.area.sum()) / 1e6, 1))
    with c.log.timed("overpass_query"):
        data = osm.fetch_tennis(a["name"], a["osm_admin_level"], c.osm_raw)
    g = osm.elements_to_gdf(data).to_crs(c.cfg["crs_metric"])
    g = g[g.geometry.centroid.within(bm.union_all())]
    g["area_m2"] = g.geometry.area
    g.to_file(c.osm_file, driver="GPKG")
    s = osm.summarize(g)
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    Path("outputs/tables/osm_summary.json").write_text(json.dumps(s, indent=2))
    c.log.log("osm_summary", **s)


def step_grid(c: Ctx):
    from .grid import assign_strata, make_cells
    g = c.cfg["grid"]
    with c.log.timed("make_cells"):
        cells = make_cells(c.boundary(), g["cell_m"], c.cfg["area"]["bbox_metric"])
        cells = assign_strata(cells, c.osm(), g["near_osm_m"])
    cells.to_file(c.interim / "cells.gpkg", driver="GPKG")
    by = cells.groupby("stratum").agg(N=("cell_id", "size"), osm=("n_osm", "sum"))
    by.to_csv(c.out / "tables" / "strata.csv")
    c.log.log("grid", cells=len(cells), **{f"N_{h}": int(r.N) for h, r in by.iterrows()},
              **{f"osm_{h}": int(r.osm) for h, r in by.iterrows()})


def _cells(c):
    import geopandas as gpd
    return gpd.read_file(c.interim / "cells.gpkg")


def step_sample(c: Ctx):
    from .sampling import phase2a
    cells = _cells(c)
    s = phase2a(pd.DataFrame(cells.drop(columns="geometry")), c.cfg["sampling"]["n_per_stratum"], c.cfg["seed"])
    s.to_csv(c.interim / "sample_phase2a.csv", index=False)
    c.log.log("sample_phase2a", n=len(s), **{f"n_{h}": int(v) for h, v in s.groupby("stratum").size().items()})


def step_download(c: Ctx):
    from .imagery import download
    s = pd.read_csv(c.interim / "sample_phase2a.csv")
    download(s, c.cfg, c.log, c.cfg["grid"]["cell_m"], c.cfg["grid"]["margin_m"])


def step_detect(c: Ctx):
    from .detect import detect, load_detector
    s = pd.read_csv(c.interim / "sample_phase2a.csv")
    items = [(cid, str(c.tile(cid))) for cid in s.cell_id if c.tile(cid).exists()]
    missing = len(s) - len(items)
    if missing:
        raise SystemExit(f"{missing} recortes ausentes: rode `download` antes")
    model = load_detector(str(Path("models") / c.cfg["detector"]["weights"]))
    c.log.log("detector", weights=c.cfg["detector"]["weights"], classes=len(model.names))
    every = c.cfg["detector"].get("checkpoint_every")
    if not every:
        with c.log.timed("detect_all", tiles=len(items)):
            d = detect(model, items, c.cfg, c.log)
    else:
        # censo: grava em blocos e retoma de onde parou (horas de CPU)
        part, done_f = c.interim / "detections_raw.partial.csv", c.interim / "detect_done.txt"
        done = set(done_f.read_text().split()) if done_f.exists() else set()
        todo = [it for it in items if it[0] not in done]
        c.log.log("detect_resume", done=len(done), todo=len(todo))
        with c.log.timed("detect_all", tiles=len(todo)):
            for k in range(0, len(todo), every):
                blk = todo[k:k + every]
                db = detect(model, blk, c.cfg, c.log)
                db.to_csv(part, mode="a", header=not part.exists(), index=False)
                with done_f.open("a") as fh:
                    fh.write("\n".join(cid for cid, _ in blk) + "\n")
                c.log.log("detect_checkpoint", done=len(done) + k + len(blk), of=len(items))
        d = pd.read_csv(part) if part.exists() else pd.DataFrame(columns=["cell_id", "score"] + [f"p{k}" for k in range(8)])
    d.to_csv(c.interim / "detections_raw.csv", index=False)
    c.log.log("detections_raw", n=len(d))


def step_postprocess(c: Ctx):
    from .postprocess import apply_filters, counts_per_cell, match_osm, to_geo
    s = pd.read_csv(c.interim / "sample_phase2a.csv")
    d = pd.read_csv(c.interim / "detections_raw.csv")
    ms = c.cfg["postprocess"].get("min_score")
    if ms is not None:      # detect com conf baixo uma vez; cada variante filtra o score aqui (o NMS só
        d = d[d.score >= ms]   # suprime caixas de score menor, então filtrar depois = detectar com conf=ms)
        c.log.log("min_score", min_score=ms, kept=len(d))
    g = apply_filters(to_geo(d, s, c.cfg, c.boundary()), c.cfg)
    g["iou_osm"] = match_osm(g, c.osm()) if len(g) else []
    g.to_file(c.interim / "detections.gpkg", driver="GPKG")
    s["y_pred"] = counts_per_cell(g, s).values
    s.to_csv(c.interim / "sample_with_pred.csv", index=False)
    kept = g[g.kept]
    c.log.log("postprocess", raw=len(g), in_core=int(g.in_core.sum()), in_city=int(g.in_city.sum()),
              ok_geom=int(g.ok_geom.sum()), kept=len(kept),
              kept_match_osm=int((kept.iou_osm > 0.1).sum()))
    # avaliação contra OSM nas células amostradas do estrato A (censo)
    osm = c.osm()
    osm_c = osm.copy(); osm_c["geometry"] = osm.geometry.centroid
    import geopandas as gpd
    sa = s[s.stratum == "A"]
    cells = _cells(c)
    ca = cells[cells.cell_id.isin(sa.cell_id)]
    osm_in = gpd.sjoin(osm_c, ca[["cell_id", "geometry"]], predicate="within")
    osm_poly = osm.loc[osm_in.index]
    osm_poly = osm_poly[osm_poly.geom_type != "Point"]
    hit = osm_poly.geometry.apply(lambda p: bool(kept.intersects(p).any())) if len(kept) else pd.Series(False, index=osm_poly.index)
    ev = {"osm_polygons_in_A_sample": int(len(osm_poly)), "osm_polygons_hit_by_detection": int(hit.sum()),
          "recall_vs_osm": round(float(hit.mean()), 3) if len(hit) else None}
    (c.out / "tables" / "eval_vs_osm.json").write_text(json.dumps(ev, indent=2))
    c.log.log("eval_vs_osm", **ev)


VERIFY_COLS = ["verify_pass", "verify_reason", "line_score", "grad_axis_frac", "surface_class",
               "palette_dist", "white_frac", "uniformity", "texture", "pool_like", "vegetation_like",
               "too_dark", "no_lines", "palette_outlier", "circle_strength", "multisport_like"]


EMBED_COLS = ["embed_score", "embed_ref", "embed_pass"]    # só existem com verify.embed.enabled


def step_verify(c: Ctx):
    """6b. Dupla checagem (gradiente/planta das linhas + paleta de cor) num recorte ampliado.
    Idempotente: parte sempre de `kept_geom` (resultado do postprocess)."""
    import geopandas as gpd
    from PIL import Image
    from .imagery import download_chips
    from .postprocess import counts_per_cell
    from . import verify as V

    v = c.cfg["verify"]
    g = gpd.read_file(c.interim / "detections.gpkg")
    for b in ("in_core", "in_city", "ok_geom", "kept"):
        g[b] = g[b].astype(bool)
    if "kept_geom" not in g:
        g["kept_geom"] = g["kept"]
    g["kept_geom"] = g["kept_geom"].astype(bool)
    g = g.drop(columns=[k for k in VERIFY_COLS + EMBED_COLS if k in g])
    cand = g[g.kept_geom]
    jobs = []
    for i, r in cand.iterrows():
        center, _, long_m, _ = V.obb_frame(r.geometry)
        jobs.append((i, V.chip_bounds(center, long_m, v["min_side_m"])))
    bounds = dict(jobs)
    with c.log.timed("zoom_download", n=len(jobs)):
        paths = download_chips(jobs, c.cfg, c.log)
    rows = {}
    with c.log.timed("verify_features", n=len(paths)):
        for i, p in paths.items():
            img = np.array(Image.open(p).convert("RGB"))
            rows[i] = V.analyze_chip(img, bounds[i], g.geometry.loc[i], v["res_m"])
    f = pd.DataFrame.from_dict(rows, orient="index").reindex(cand.index)
    for col in ["line_score", "grad_axis_frac", "circle_strength", "L", "a", "b", "white_frac", "texture", "uniformity",
                "surface_s", "surface_v"]:
        if col not in f:
            f[col] = np.nan
    f["surface_class"] = f["surface_class"].fillna("indef") if "surface_class" in f else "indef"
    f = V.add_flags(f, v)
    positive = g.loc[f.index, "iou_osm"] >= v["positive_iou"]
    cal = V.calibrate(f, positive, v, c.cfg["seed"])
    f = V.decide(f, cal)
    (c.out / "tables" / "verify_calibration.json").write_text(json.dumps(cal, indent=2))
    f.assign(cell_id=g.loc[f.index, "cell_id"], score=g.loc[f.index, "score"],
             iou_osm=g.loc[f.index, "iou_osm"]).to_csv(c.interim / "verify_features.csv", index_label="det_index")

    g = g.join(f[VERIFY_COLS])
    filt = v["mode"] == "filter"
    g["kept"] = g.kept_geom & (g.verify_pass.fillna(True).astype(bool) if filt else True)
    if (v.get("embed") or {}).get("enabled"):
        g, f = _verify_embed(c, g, f, cand.index, paths, bounds, filt)
    g.to_file(c.interim / "detections.gpkg", driver="GPKG")

    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    s["y_pred_geom"] = s.cell_id.map(g[g.kept_geom].groupby("cell_id").size()).fillna(0).astype(int)
    s["y_pred"] = counts_per_cell(g, s).values
    s.to_csv(c.interim / "sample_with_pred.csv", index=False)

    st = s.set_index("cell_id").stratum
    f["stratum"] = g.loc[f.index, "cell_id"].map(st)
    f["osm_pos"] = positive
    summ = (f.groupby("stratum").agg(candidatas=("verify_pass", "size"),
                                     aprovadas=("verify_pass", "sum")).astype(int))
    summ["rejeitadas"] = summ.candidatas - summ.aprovadas
    summ.to_csv(c.out / "tables" / "verify_by_stratum.csv")
    reasons = f.groupby(["stratum", "verify_reason"]).size().unstack(fill_value=0)
    reasons.to_csv(c.out / "tables" / "verify_reasons.csv")
    palette = f.groupby(["stratum", "surface_class"]).size().unstack(fill_value=0)
    palette.to_csv(c.out / "tables" / "verify_palette.csv")
    c.log.log("verify", mode=v["mode"], candidates=len(f), passed=int(f.verify_pass.sum()),
              rejected=int((~f.verify_pass).sum()), osm_pos=int(positive.sum()),
              osm_pos_rejected=int((positive & ~f.verify_pass).sum()),
              y_pred_geom=int(s.y_pred_geom.sum()), y_pred=int(s.y_pred.sum()),
              t_line=round(cal["t_line"], 3), t_grad=round(cal["t_grad"], 3), t_pal=round(cal["t_pal"], 1),
              **{f"reason_{k}": int(n) for k, n in f.verify_reason.value_counts().items()})

    # inspeção visual: todas as rejeitadas (até 40) + amostra das aprovadas sem OSM
    rng = np.random.default_rng(c.cfg["seed"])
    def items(idx):
        return [(paths[i], bounds[i], g.geometry.loc[i], f.loc[i].to_dict()) for i in idx if i in paths]
    rej = f.index[~f.verify_pass.astype(bool)]
    V.contact_sheet(items(rej[:40]), v["res_m"], c.out / "figures" / "verify_rejeitadas.png")
    ok_new = f.index[f.verify_pass.astype(bool) & ~positive]
    pick = rng.choice(ok_new, size=min(16, len(ok_new)), replace=False) if len(ok_new) else []
    V.contact_sheet(items(pick), v["res_m"], c.out / "figures" / "verify_aprovadas_sem_osm.png")


def _verify_embed(c: Ctx, g, f, cand_idx, paths, bounds, filt):
    """6c (opcional). Nota por embedding DINOv2; combina com o verificador segundo `embed.mode`.
    A referência nunca usa as células auditadas (labels.csv / fase 2b)."""
    from . import embed as E
    e = E.merged_cfg(c.cfg["verify"]["embed"])
    audit = set(pd.read_csv(c.interim / "sample_phase2b.csv").cell_id)
    if (c.labels / "labels.csv").exists():
        audit |= set(pd.read_csv(c.labels / "labels.csv", usecols=["cell_id"]).cell_id)
    s = pd.read_csv(c.interim / "sample_phase2a.csv")
    with c.log.timed("embed", n=len(cand_idx)):
        emb, cal = E.run(g, cand_idx, f, paths, bounds, s, c.osm(), audit, c.cfg, c.log, c.tile,
                         save_path=c.interim / "embed_reference.npz")
    (c.out / "tables" / "embed_calibration.json").write_text(json.dumps(cal, indent=2, default=float))
    g = g.join(emb)
    vp = g.verify_pass.fillna(True).astype(bool)
    ep = g.embed_pass.fillna(True).astype(bool)
    final = {"and": vp & ep, "only": ep, "flag": vp}[e["mode"]]
    g["kept"] = g.kept_geom & (final if filt else True)
    f = f.join(emb)
    vf = pd.read_csv(c.interim / "verify_features.csv", index_col="det_index")
    vf.join(emb).to_csv(c.interim / "verify_features.csv", index_label="det_index")
    c.log.log("embed_decision", mode=e["mode"], **{k: v for k, v in cal.items() if not isinstance(v, dict)},
              verify_pass=int(vp[g.kept_geom].sum()), embed_pass=int(ep[g.kept_geom].sum()),
              kept=int(g.kept.sum()))
    return g, f


def step_audit(c: Ctx):
    import geopandas as gpd
    from .audit import label_template, make_mosaics
    from .sampling import audit_table, draw_audit
    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    dfile = c.labels / "design_phase2a.csv"      # sub-estrato d congelado no primeiro sorteio
    if dfile.exists():
        s = s.merge(pd.read_csv(dfile)[["cell_id", "d_design"]], on="cell_id", how="left")
    f = c.labels / "audit_sample.csv"            # a amostra auditada; sorteada uma vez e versionada
    if not f.exists():
        man = Path("data/finetune/manifest.csv")  # células de treino não entram nas rodadas seguintes
        used = pd.read_csv(man).cell_id if man.exists() and c.cfg["run_name"] == "main" else []
        c.labels.mkdir(parents=True, exist_ok=True)
        draw_audit(s, c.cfg["sampling"]["audit"], c.cfg["seed"], used).to_csv(f, index=False)
        c.log.log("audit_draw", file=str(f))
    a = audit_table(s, pd.read_csv(f)).drop(columns="d_design", errors="ignore")
    a.to_csv(c.interim / "sample_phase2b.csv", index=False)
    dets = gpd.read_file(c.interim / "detections.gpkg")
    c.labels.mkdir(parents=True, exist_ok=True)
    paths = make_mosaics(a, dets, c.cfg, c.tile, c.labels / "mosaicos")
    lab = c.labels / "labels.csv"
    if lab.exists():
        old = pd.read_csv(lab)
        t = label_template(a)
        t = t[~t.cell_id.isin(old.cell_id)]
        pd.concat([old, t]).to_csv(lab, index=False)
    else:
        label_template(a).to_csv(lab, index=False)
    c.log.log("audit", cells=len(a), mosaics=len(paths), labels=str(lab))


def step_estimate(c: Ctx):
    from .estimate import analytic_se_dif, bootstrap, count_metrics, detector_metrics, point_estimates
    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    a = pd.read_csv(c.interim / "sample_phase2b.csv")
    lab = pd.read_csv(c.labels / "labels.csv")
    if lab[["n_tp", "n_missed"]].isna().any().any():
        raise SystemExit(f"rótulos incompletos em {c.labels / 'labels.csv'}")
    lab["y_true"] = lab.n_tp + lab.n_missed
    # desenho congelado: d de cada célula da fase 2a fixado no sorteio da auditoria
    dfile = c.labels / "design_phase2a.csv"
    if not dfile.exists():
        s.assign(d_design=(s.y_pred > 0).astype(int))[["cell_id", "stratum", "d_design"]].to_csv(dfile, index=False)
        c.log.log("design_frozen", file=str(dfile))
    des = pd.read_csv(dfile)
    s = s.merge(des[["cell_id", "d_design"]], on="cell_id", how="left")
    if s.d_design.isna().any():
        raise SystemExit("células da fase 2a fora do desenho congelado")
    a = a.drop(columns=["y_pred"]).merge(s[["cell_id", "y_pred", "d_design"]], on="cell_id")
    if (a.has_det != a.d_design).any():
        raise SystemExit("sample_phase2b.csv não bate com o desenho congelado")
    same_model = a[["cell_id", "y_pred"]].merge(lab[["cell_id", "y_pred"]], on="cell_id", suffixes=("", "_lab"))
    same_model = bool((same_model.y_pred == same_model.y_pred_lab).all())
    a = a.merge(lab[["cell_id", "n_tp", "n_missed", "y_true", "uncertain"]], on="cell_id", how="inner")
    pe = point_estimates(s, a)
    se = analytic_se_dif(s, a)
    boot = bootstrap(s, a, c.cfg["estimation"]["bootstrap"], c.cfg["seed"])
    al = c.cfg["estimation"]["alpha"]
    ci = {k: [float(np.quantile(boot[k], al / 2)), float(np.quantile(boot[k], 1 - al / 2))] for k in boot}
    # n_tp foi rotulado sobre as caixas do detector da auditoria; com outro detector só valem
    # as métricas por contagem
    met = {**(detector_metrics(a) if same_model else {}), **count_metrics(a), "same_model_as_labels": same_model}
    osm_n = json.loads(Path("outputs/tables/osm_summary.json").read_text())["total"]
    res = {
        "estimate_difference": round(pe["dif"], 1),
        "ci95_difference_bootstrap": [round(v, 1) for v in ci["dif"]],
        "ci95_difference_analytic": [round(pe["dif"] - 1.96 * se, 1), round(pe["dif"] + 1.96 * se, 1)],
        "estimate_expansion": round(pe["exp"], 1), "ci95_expansion_bootstrap": [round(v, 1) for v in ci["exp"]],
        "detector_raw_expanded": round(pe["raw"], 1), "ci95_raw_bootstrap": [round(v, 1) for v in ci["raw"]],
        "osm_total_municipio": osm_n, "detector_metrics": met, "bootstrap_B": len(boot),
    }
    pe["by_stratum"].round(2).to_csv(c.out / "tables" / "estimate_by_stratum.csv", index=False)
    boot.to_csv(c.interim / "bootstrap.csv", index=False)
    (c.out / "tables" / "estimate.json").write_text(json.dumps(res, indent=2))
    c.log.log("estimate", **{k: v for k, v in res.items() if k != "detector_metrics"}, **met)


def step_estimate_census(c: Ctx):
    """Censo do detector (ŷ em todas as células) + correção pela auditoria da rodada principal.
    d de cada célula = detector zero-shot da rodada principal (desenho congelado, estendido ao município)."""
    from .estimate import census_bootstrap, census_estimates, count_metrics
    e = c.cfg["estimation"]["census"]
    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    if len(s) != int(s.N_h.groupby(s.stratum).first().sum()):
        raise SystemExit("estimate_census exige ŷ em todas as células (sampling.n_per_stratum: all)")
    dpop, dmain = Path(e["design_population"]), Path(e["design_phase2a"])
    if not dpop.exists():
        if not e.get("create_design", False):
            raise SystemExit(f"{dpop} não existe: rode antes o censo zero-shot (configs/census.yaml)")
        des = s.assign(d=(s.y_pred > 0).astype(int))[["cell_id", "stratum", "d"]]
        m = des.merge(pd.read_csv(dmain), on="cell_id", how="left")
        has = m.d_design.notna()
        mism = int((m.d[has] != m.d_design[has]).sum())
        des.loc[has.values, "d"] = m.d_design[has].astype(int).values    # as 3.334 da fase 2a mantêm o d do sorteio
        des.to_csv(dpop, index=False)
        c.log.log("design_population_created", file=str(dpop), cells=len(des), overlap=int(has.sum()),
                  mismatches_vs_phase2a=mism)
    des = pd.read_csv(dpop)
    pop = s[["cell_id", "stratum", "y_pred"]].merge(des[["cell_id", "d"]], on="cell_id", how="left")
    if pop.d.isna().any():
        raise SystemExit("células sem d no desenho do município")
    a = pd.read_csv(e["audit_sample"])[["cell_id", "stratum", "has_det"]]
    lab = pd.read_csv(e["audit_labels"])
    lab["y_true"] = lab.n_tp + lab.n_missed
    a = a.merge(pop[["cell_id", "y_pred", "d"]], on="cell_id").merge(lab[["cell_id", "y_true"]], on="cell_id")
    if (a.has_det != a.d).any():
        raise SystemExit("auditoria não bate com o desenho do município")
    pe = census_estimates(pop, a)
    boot = census_bootstrap(pop, a, c.cfg["estimation"]["bootstrap"], c.cfg["seed"])
    al = c.cfg["estimation"]["alpha"]
    ci = {k: [float(np.quantile(boot[k], al / 2)), float(np.quantile(boot[k], 1 - al / 2))] for k in ("dif", "exp")}
    w = pe["by_substratum"].set_index(["stratum", "d"])
    a["N_h"] = a.stratum.map(pop.groupby("stratum").size())
    a["n_h"] = a.N_h            # censo: N_h/n_h = 1 e o peso vira N_hd/m_hd
    a["n_hd"] = [int(w.loc[(h, d), "N_hd"]) for h, d in zip(a.stratum, a.d)]
    a["m_hd"] = [int(w.loc[(h, d), "m_hd"]) for h, d in zip(a.stratum, a.d)]
    a["has_det"] = a.d
    met = count_metrics(a)
    osm_n = json.loads(Path("outputs/tables/osm_summary.json").read_text())["total"]
    res = {
        "estimate_difference": round(pe["dif"], 1),
        "ci95_difference_bootstrap": [round(v, 1) for v in ci["dif"]],
        "ci95_difference_analytic": [round(pe["dif"] - 1.96 * pe["se_dif"], 1), round(pe["dif"] + 1.96 * pe["se_dif"], 1)],
        "estimate_expansion": round(pe["exp"], 1), "ci95_expansion_bootstrap": [round(v, 1) for v in ci["exp"]],
        "detector_census_count": int(pop.y_pred.sum()), "cells": len(pop),
        "osm_total_municipio": osm_n, "detector_metrics": met, "bootstrap_B": len(boot),
        "weights": c.cfg["detector"]["weights"], "conf": c.cfg["detector"]["conf"],
    }
    pe["by_stratum"].round(2).to_csv(c.out / "tables" / "estimate_by_stratum.csv", index=False)
    pe["by_substratum"].round(2).to_csv(c.out / "tables" / "estimate_by_substratum.csv", index=False)
    boot.to_csv(c.interim / "bootstrap.csv", index=False)
    (c.out / "tables" / "estimate.json").write_text(json.dumps(res, indent=2))
    c.log.log("estimate_census", **{k: v for k, v in res.items() if k != "detector_metrics"}, **met)


def step_report(c: Ctx):
    import geopandas as gpd
    from .report import figures, interactive_map
    dets = gpd.read_file(c.interim / "detections.gpkg")
    dets["kept"] = dets["kept"].astype(bool)
    rej = dets[dets["kept_geom"].astype(bool) & ~dets.kept] if "kept_geom" in dets else None
    s = pd.read_csv(c.interim / "sample_with_pred.csv")
    cells = _cells(c).merge(s[["cell_id", "y_pred"]], on="cell_id")
    if len(cells) > 5000:       # censo: só as células com detecção, para o HTML não passar de ~10 MB
        cells = cells[cells.y_pred > 0]
    interactive_map(dets[dets.kept], c.osm(), cells, c.boundary(), str(c.out / "maps" / "quadras.html"), rej)
    boot = pd.read_csv(c.interim / "bootstrap.csv") if (c.interim / "bootstrap.csv").exists() else None
    est = json.loads((c.out / "tables" / "estimate.json").read_text()) if boot is not None else {}
    pe = {"dif": est.get("estimate_difference"), "exp": est.get("estimate_expansion"), "raw": est.get("detector_raw_expanded")}
    figures(dets, c.osm(), boot, pe, c.out / "figures")
    dets[dets.kept].to_crs("EPSG:4326").to_file(c.out / "maps" / "quadras_detectadas.geojson", driver="GeoJSON")
    c.log.log("report", map=str(c.out / "maps" / "quadras.html"))


def step_explorer(c: Ctx):
    from .explorer import build
    path = build(c)
    c.log.log("explorer", html=str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("step", choices=STEPS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = RunLogger(Path(cfg["outputs"]) / "logs", args.step)
    log.log("start", step=args.step, config=args.config, run=cfg["run_name"], seed=cfg["seed"])
    c = Ctx(cfg, log)
    globals()[f"step_{args.step}"](c)


if __name__ == "__main__":
    main()
