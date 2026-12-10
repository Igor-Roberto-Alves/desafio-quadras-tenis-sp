import numpy as np
from shapely.affinity import rotate
from shapely.geometry import Polygon, box

from quadras.finetune import format_label, metric_to_px, obb_label
from quadras.grid import tile_bounds
from quadras.postprocess import px_poly_to_metric

X0, Y0 = 330000, 7390000


def test_metric_to_px_corners():
    minx, miny, maxx, maxy = tile_bounds(X0, Y0, 250, 25)
    px = metric_to_px([(minx, maxy), (maxx, maxy), (maxx, miny), (minx, miny)], X0, Y0)
    assert np.allclose(px, [[0, 0], [1024, 0], [1024, 1024], [0, 1024]])
    # centro do núcleo da célula = centro da imagem
    assert np.allclose(metric_to_px([(X0 + 125, Y0 + 125)], X0, Y0), [[512, 512]])


def test_metric_to_px_inverts_postprocess():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1024, (4, 2))
    row = {f"p{k}": v for k, v in enumerate(pts.ravel())}
    poly = px_poly_to_metric(row, X0, Y0, 250, 25, 1024)
    back = metric_to_px(list(poly.exterior.coords)[:4], X0, Y0)
    assert np.allclose(back, pts)


def test_obb_label_rotated_court_roundtrip():
    court = rotate(box(0, 0, 23.77, 10.97), 33, origin="centroid")
    court = Polygon([(X0 + 100 + x, Y0 + 80 + y) for x, y in court.exterior.coords])
    lab = obb_label(court, X0, Y0)
    assert len(lab) == 8 and all(0 <= v <= 1 for v in lab)
    row = {f"p{k}": v * 1024 for k, v in enumerate(lab)}
    back = px_poly_to_metric(row, X0, Y0, 250, 25, 1024)
    assert np.isclose(back.area, 23.77 * 10.97, rtol=1e-3)
    assert back.intersection(court).area / back.union(court).area > 0.99


def test_obb_label_clipped_to_unit_and_format():
    edge = box(X0 - 30, Y0 + 100, X0 - 10, Y0 + 110)       # metade fora do recorte (borda oeste em x0-25)
    lab = obb_label(edge.intersection(box(*tile_bounds(X0, Y0, 250, 25))), X0, Y0)
    assert min(lab) >= 0 and max(lab) <= 1
    assert format_label(4, lab).startswith("4 ") and len(format_label(4, lab).split()) == 9
