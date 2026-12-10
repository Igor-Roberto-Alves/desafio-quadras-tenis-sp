"""Etapa 1. Linha de base com OpenStreetMap (Overpass) e limite municipal (IBGE).

O número do OSM é uma contagem de *mapeamento colaborativo*, não verdade de campo.
Os polígonos servem para (a) linha de base, (b) estratificar a amostragem,
(c) calibrar os filtros geométricos e avaliar o detector.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
IBGE_MALHA = ("https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{code}"
              "?formato=application/vnd.geo+json&qualidade=maxima")
UA = {"User-Agent": "quadras-tenis-research/0.1 (academic exercise)"}

QUERY_TENNIS = """
[out:json][timeout:180];
area["name"="{name}"]["admin_level"="{level}"]["boundary"="administrative"]->.a;
(
  node["sport"~"tennis"]["leisure"="pitch"](area.a);
  way["sport"~"tennis"]["leisure"="pitch"](area.a);
  relation["sport"~"tennis"]["leisure"="pitch"](area.a);
);
out tags geom;
"""


def overpass(query: str, timeout: int = 240, rounds: int = 3) -> dict:
    """Tenta os espelhos públicos em sequência, com espera crescente entre rodadas."""
    import time
    last = None
    for k in range(rounds):
        for url in OVERPASS_URLS:
            try:
                r = requests.post(url, data={"data": query}, timeout=timeout, headers=UA)
                if r.status_code == 200:
                    return r.json()
                last = f"{url} -> HTTP {r.status_code}"
            except requests.RequestException as e:
                last = f"{url} -> {type(e).__name__}"
            time.sleep(5)
        time.sleep(20 * (k + 1))
    raise RuntimeError(f"Overpass indisponível: {last}")


def fetch_tennis(name: str, level: int, cache: Path) -> dict:
    if cache.exists():
        return json.loads(cache.read_text())
    data = overpass(QUERY_TENNIS.format(name=name, level=level))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def fetch_boundary(code: int, out: Path):
    import geopandas as gpd
    if not out.exists():
        r = requests.get(IBGE_MALHA.format(code=code), timeout=120, headers=UA)
        r.raise_for_status()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(r.text)
    return gpd.read_file(out)


def elements_to_gdf(data: dict):
    """Ways/relations viram polígonos; nodes viram pontos (quadras mapeadas só como ponto)."""
    import geopandas as gpd
    from shapely.geometry import Point, Polygon, MultiPolygon
    from shapely.ops import unary_union

    rows = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        geom = None
        if el["type"] == "node":
            geom = Point(el["lon"], el["lat"])
        elif el["type"] == "way" and el.get("geometry") and len(el["geometry"]) >= 4:
            geom = Polygon([(p["lon"], p["lat"]) for p in el["geometry"]])
        elif el["type"] == "relation":
            polys = [Polygon([(p["lon"], p["lat"]) for p in m["geometry"]])
                     for m in el.get("members", [])
                     if m.get("role") == "outer" and m.get("geometry") and len(m["geometry"]) >= 4]
            if polys:
                geom = unary_union(polys)
        if geom is None or geom.is_empty:
            continue
        rows.append({
            "osm_type": el["type"], "osm_id": el["id"],
            "sport": tags.get("sport"), "surface": tags.get("surface"),
            "covered": tags.get("covered"), "indoor": tags.get("indoor"),
            "access": tags.get("access"), "geometry": geom,
        })
    g = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return g


def summarize(gdf, area_m2_col: str = "area_m2") -> dict:
    covered = gdf["covered"].isin(["yes", "roof", "booth"]) | gdf["indoor"].eq("yes")
    return {
        "total": int(len(gdf)),
        "polygons": int((gdf.geom_type != "Point").sum()),
        "points": int((gdf.geom_type == "Point").sum()),
        "covered_or_indoor_tag": int(covered.sum()),
        "covered_no": int(gdf["covered"].eq("no").sum()),
        "no_covered_tag": int(gdf["covered"].isna().sum()),
        "sport_tennis_only": int(gdf["sport"].eq("tennis").sum()),
        "sport_multi": int((~gdf["sport"].eq("tennis")).sum()),
        "median_area_m2": float(gdf[area_m2_col].median()) if area_m2_col in gdf else None,
    }
