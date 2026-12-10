"""Etapa 6. Pixels -> metros, atribuição à célula pelo centróide, filtros geométricos."""
from __future__ import annotations

import numpy as np
import pandas as pd


def px_poly_to_metric(row, x0, y0, cell_m, margin_m, px):
    """Polígono em pixels do recorte -> EPSG:31983. y da imagem cresce para baixo."""
    from shapely.geometry import Polygon
    size = cell_m + 2 * margin_m
    s = size / px
    minx, maxy = x0 - margin_m, y0 + cell_m + margin_m
    pts = [(minx + row[f"p{2*k}"] * s, maxy - row[f"p{2*k+1}"] * s) for k in range(4)]
    return Polygon(pts)


def aspect_ratio(poly) -> float:
    r = poly.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    e = [np.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) for k in range(2)]
    return max(e) / max(min(e), 1e-9)


def to_geo(dets: pd.DataFrame, cells: pd.DataFrame, cfg: dict, boundary_metric):
    """Converte, guarda só detecções cujo centróide cai no núcleo da própria célula
    (evita dupla contagem entre recortes vizinhos) e dentro do município."""
    import geopandas as gpd

    g = cfg["grid"]
    px = cfg["imagery"]["px"]
    info = cells.set_index("cell_id")[["x0", "y0"]]
    shape = boundary_metric.union_all()
    rows = []
    for r in dets.itertuples(index=False):
        rd = r._asdict()
        x0, y0 = info.loc[r.cell_id]
        poly = px_poly_to_metric(rd, x0, y0, g["cell_m"], g["margin_m"], px)
        c = poly.centroid
        in_core = (x0 <= c.x < x0 + g["cell_m"]) and (y0 <= c.y < y0 + g["cell_m"])
        rows.append({**rd, "geometry": poly, "in_core": in_core, "in_city": shape.contains(c),
                     "area_m2": poly.area, "aspect": aspect_ratio(poly)})
    cols = list(dets.columns) + ["geometry", "in_core", "in_city", "area_m2", "aspect"]
    return gpd.GeoDataFrame(pd.DataFrame(rows, columns=cols), geometry="geometry", crs=cfg["crs_metric"])


def apply_filters(gdf, cfg: dict):
    p = cfg["postprocess"]
    ok_geom = gdf.area_m2.between(p["area_m2"]["min"], p["area_m2"]["max"]) & \
        gdf.aspect.between(p["aspect"]["min"], p["aspect"]["max"])
    gdf = gdf.assign(ok_geom=ok_geom)
    gdf["kept"] = gdf.in_core & gdf.in_city & gdf.ok_geom
    return gdf


def counts_per_cell(gdf, cells: pd.DataFrame) -> pd.Series:
    n = gdf[gdf.kept].groupby("cell_id").size()
    return cells["cell_id"].map(n).fillna(0).astype(int)


def match_osm(det_gdf, osm_metric, min_iou: float = 0.1) -> pd.DataFrame:
    """Casa detecções mantidas com polígonos OSM (IoU) para avaliar contra o OSM."""
    polys = osm_metric[osm_metric.geom_type != "Point"].reset_index(drop=True)
    sidx = polys.sindex
    rows = []
    for i, g in det_gdf.geometry.items():
        best = 0.0
        for j in sidx.query(g):
            o = polys.geometry.iloc[j]
            u = g.union(o).area
            best = max(best, g.intersection(o).area / u if u else 0)
        rows.append(best)
    return pd.Series(rows, index=det_gdf.index, name="iou_osm")
