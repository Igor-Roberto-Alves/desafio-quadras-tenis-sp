"""Etapa 2. Grade de células sem sobreposição + estratos da fase 1.

Unidade de amostragem e de contagem = célula quadrada de `cell_m` (250 m).
O recorte de imagem de cada célula tem uma borda extra `margin_m` (tile de 300 m),
para que uma quadra na divisa apareça inteira. Uma quadra é atribuída à célula que
contém o seu CENTRÓIDE, então nenhuma quadra é contada duas vezes.

Estratos (informação disponível para TODAS as células, sem baixar imagem):
  A  célula contém o centróide de alguma quadra do OSM
  B  não-A, centro a <= near_osm_m de uma quadra do OSM
  C  demais células
"""
from __future__ import annotations

import numpy as np


def make_cells(boundary_metric, cell_m: float, bbox=None):
    import geopandas as gpd
    from shapely.geometry import box

    shape = boundary_metric.union_all()
    minx, miny, maxx, maxy = bbox if bbox else shape.bounds
    minx, miny = np.floor(minx / cell_m) * cell_m, np.floor(miny / cell_m) * cell_m
    xs = np.arange(minx, maxx, cell_m)
    ys = np.arange(miny, maxy, cell_m)
    cells = [box(x, y, x + cell_m, y + cell_m) for x in xs for y in ys]
    g = gpd.GeoDataFrame({"geometry": cells}, crs=boundary_metric.crs)
    g = g[g.intersects(shape)].copy()
    g["frac_in_city"] = (g.geometry.intersection(shape).area / (cell_m * cell_m)).round(4)
    g["x0"] = g.geometry.bounds.minx.round().astype(int)
    g["y0"] = g.geometry.bounds.miny.round().astype(int)
    g["cell_id"] = [f"{x}_{y}" for x, y in zip(g.x0, g.y0)]
    return g.reset_index(drop=True)


def assign_strata(cells, osm_metric, near_m: float):
    import geopandas as gpd

    cent = osm_metric.copy()
    cent["geometry"] = osm_metric.geometry.centroid
    join = gpd.sjoin(cent[["geometry"]], cells[["cell_id", "geometry"]], predicate="within")
    n_osm = join.groupby("cell_id").size()
    cells = cells.copy()
    cells["n_osm"] = cells["cell_id"].map(n_osm).fillna(0).astype(int)
    centers = cells.geometry.centroid
    tree_pts = cent.geometry.values
    from shapely import STRtree
    tree = STRtree(tree_pts)
    idx = tree.nearest(centers.values)
    d = np.array([c.distance(tree_pts[i]) for c, i in zip(centers.values, idx)])
    cells["dist_osm_m"] = d.round(1)
    cells["stratum"] = np.where(cells.n_osm > 0, "A", np.where(d <= near_m, "B", "C"))
    return cells


def tile_bounds(x0: float, y0: float, cell_m: float, margin_m: float):
    return (x0 - margin_m, y0 - margin_m, x0 + cell_m + margin_m, y0 + cell_m + margin_m)
