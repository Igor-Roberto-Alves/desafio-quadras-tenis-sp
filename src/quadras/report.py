"""Etapa 9. Mapa interativo e figuras."""
from __future__ import annotations

import numpy as np


def interactive_map(courts, osm, cells_sampled, boundary, out_html: str, rejected=None) -> None:
    import folium
    b = boundary.to_crs("EPSG:4326")
    c = b.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=11, tiles=None)
    folium.TileLayer("cartodbpositron", name="mapa").add_to(m)
    folium.WmsTileLayer(url="https://raster.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wms",
                        layers="ORTO_RGB_2020", fmt="image/jpeg", name="Ortofoto 2020 (GeoSampa)",
                        attr="PMSP/GeoSampa", show=False).add_to(m)
    folium.GeoJson(b, name="município", style_function=lambda _: {"fill": False, "color": "#333", "weight": 1.5}).add_to(m)
    col = {"A": "#d62728", "B": "#ff7f0e", "C": "#1f77b4"}
    folium.GeoJson(cells_sampled.to_crs("EPSG:4326")[["cell_id", "stratum", "y_pred", "geometry"]],
                   name="células amostradas",
                   style_function=lambda f: {"color": col[f["properties"]["stratum"]], "weight": 0.5, "fillOpacity": 0.05},
                   tooltip=folium.GeoJsonTooltip(["cell_id", "stratum", "y_pred"])).add_to(m)
    o = osm.to_crs("EPSG:4326").copy()
    o["geometry"] = o.geometry.centroid
    fg = folium.FeatureGroup(name="quadras OSM", show=False)
    for p in o.geometry:
        folium.CircleMarker([p.y, p.x], radius=2, color="#2ca02c", fill=True).add_to(fg)
    fg.add_to(m)
    extra = [c for c in ("surface_class", "line_score", "verify_reason") if c in courts]
    k = courts.to_crs("EPSG:4326")[["cell_id", "score", "area_m2", *extra, "geometry"]].copy()
    k["score"] = k.score.round(3)
    k["area_m2"] = k.area_m2.round(0)
    if "line_score" in k:
        k["line_score"] = k.line_score.round(2)
    folium.GeoJson(k, name="quadras detectadas",
                   style_function=lambda _: {"color": "#e31a1c", "weight": 2, "fillOpacity": 0.3},
                   tooltip=folium.GeoJsonTooltip(["cell_id", "score", "area_m2", *extra])).add_to(m)
    if rejected is not None and len(rejected):
        r = rejected.to_crs("EPSG:4326")[["cell_id", "score", *extra, "geometry"]].copy()
        r["score"] = r.score.round(3)
        if "line_score" in r:
            r["line_score"] = r.line_score.round(2)
        folium.GeoJson(r, name="rejeitadas pelo verificador",
                       style_function=lambda _: {"color": "#ff8c00", "weight": 2, "fillOpacity": 0.1, "dashArray": "4"},
                       tooltip=folium.GeoJsonTooltip(["cell_id", "score", *extra])).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(out_html)


def figures(det_all, osm_metric, boot, pe, out_dir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    oa = osm_metric[osm_metric.geom_type != "Point"].area
    ax[0].hist(np.clip(oa, 0, 3000), bins=60, alpha=0.6, label="OSM (polígonos)", density=True)
    ax[0].hist(np.clip(det_all.area_m2, 0, 3000), bins=60, alpha=0.6, label="detecções", density=True)
    ax[0].set_xlabel("área (m²)"); ax[0].legend(); ax[0].set_title("Área: OSM vs detector")
    ax[1].hist(det_all.score, bins=30); ax[1].set_xlabel("score"); ax[1].set_title("Scores das detecções")
    fig.tight_layout(); fig.savefig(out_dir / "areas_scores.png", dpi=130); plt.close(fig)

    if boot is not None and len(boot):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for k, lab in (("dif", "diferença"), ("exp", "expansão"), ("raw", "detector bruto")):
            if k not in boot or pe.get(k) is None:      # o censo não tem a série "bruto expandido"
                continue
            ax.hist(boot[k], bins=50, alpha=0.5, label=lab)
            ax.axvline(pe[k], color="k", lw=0.6)
        ax.set_xlabel("total estimado de quadras descobertas"); ax.legend()
        ax.set_title("Distribuição bootstrap dos estimadores")
        fig.tight_layout(); fig.savefig(out_dir / "bootstrap.png", dpi=130); plt.close(fig)
