import numpy as np
from shapely.geometry import box

from quadras.grid import tile_bounds
from quadras.postprocess import aspect_ratio, px_poly_to_metric


def test_px_to_metric_corners():
    # recorte de 300 m em 1024 px; canto sup. esquerdo da imagem = (x0-25, y0+275)
    row = {"p0": 0, "p1": 0, "p2": 1024, "p3": 0, "p4": 1024, "p5": 1024, "p6": 0, "p7": 1024}
    poly = px_poly_to_metric(row, 1000, 2000, 250, 25, 1024)
    assert np.allclose(poly.bounds, tile_bounds(1000, 2000, 250, 25))
    assert np.isclose(poly.area, 300 * 300)


def test_aspect_ratio_tennis_court():
    assert np.isclose(aspect_ratio(box(0, 0, 23.77, 10.97)), 23.77 / 10.97)
