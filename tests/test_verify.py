import numpy as np
import pandas as pd
from shapely.affinity import rotate
from shapely.geometry import box

from quadras.verify import (COURT_L, COURT_W, analyze_chip, calibrate, chip_bounds, decide, obb_frame,
                            surface_class)

RES = 0.12


def synthetic_court(angle_deg: float, surface=(60, 120, 70), seed: int = 0, circle: bool = False):
    """Recorte de 60 m a 0,12 m/px com uma quadra oficial (linhas de 6 cm, ~1 px borrado)
    rotacionada de `angle_deg` em torno do centro. Devolve imagem, bounds e polígono (m)."""
    import cv2
    rng = np.random.default_rng(seed)
    n = int(60 / RES)
    img = np.full((n, n, 3), (90, 110, 80), np.float32)          # entorno
    img += rng.normal(0, 6, img.shape)
    th = np.deg2rad(angle_deg)
    eu = np.array([np.cos(th), np.sin(th)]); ev = np.array([-eu[1], eu[0]])
    def px(u, v):  # metros no referencial da quadra -> pixel (y para baixo), centro em (30, 30)
        x, y = 30 + u * eu[0] + v * ev[0], 30 + u * eu[1] + v * ev[1]
        return (x / RES, (60 - y) / RES)
    def poly(u0, u1, v0, v1):
        return np.array([px(u0, v0), px(u1, v0), px(u1, v1), px(u0, v1)], np.int32)
    cv2.fillPoly(img, [poly(-COURT_L / 2 - 6, COURT_L / 2 + 6, -COURT_W / 2 - 3, COURT_W / 2 + 3)], surface)
    white = (235, 235, 230)
    L2, W2 = COURT_L / 2, COURT_W / 2
    segs = [((-L2, -W2), (L2, -W2)), ((-L2, W2), (L2, W2)), ((-L2, -4.115), (L2, -4.115)), ((-L2, 4.115), (L2, 4.115)),
            ((-L2, -W2), (-L2, W2)), ((L2, -W2), (L2, W2)), ((-6.4, -4.115), (-6.4, 4.115)),
            ((6.4, -4.115), (6.4, 4.115)), ((-6.4, 0), (6.4, 0))]
    for a, b in segs:
        cv2.line(img, tuple(map(int, px(*a))), tuple(map(int, px(*b))), white, 1, cv2.LINE_AA)
    if circle:  # círculo central de futsal/basquete (r = 1,8 m), linha de 8 cm
        cv2.circle(img, tuple(map(int, px(0, 0))), int(1.8 / RES), white, 1, cv2.LINE_AA)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
    court = rotate(box(-L2 - 1, -W2 - 1, L2 + 1, W2 + 1), angle_deg, origin=(0, 0)).buffer(0)
    from shapely.affinity import translate
    court = translate(court, 1000 + 30, 2000 + 30)
    bounds = (1000, 2000, 1060, 2060)
    return img, bounds, court


def test_obb_frame_long_axis():
    c, u, L, S = obb_frame(rotate(box(0, 0, 30, 15), 30, origin="center"))
    assert np.isclose(L, 30) and np.isclose(S, 15)
    assert np.isclose(abs(u @ [np.cos(np.pi / 6), np.sin(np.pi / 6)]), 1, atol=1e-6)


def test_chip_bounds_square_and_centered():
    b = chip_bounds((100, 200), 30, 60)
    assert np.isclose(b[2] - b[0], 60) and np.isclose(b[3] - b[1], 60)
    assert np.isclose((b[0] + b[2]) / 2, 100)


def test_synthetic_court_scores_high_any_angle():
    for ang in (0, 23, 71):
        img, b, poly = synthetic_court(ang)
        f = analyze_chip(img, b, poly, RES)
        assert f["line_score"] > 0.6, (ang, f["line_score"])
        assert f["grad_axis_frac"] > 0.35, (ang, f["grad_axis_frac"])
        assert f["surface_class"] == "verde"
        assert f["white_frac"] > 0.003


def test_center_circle_flags_multisport():
    img, b, p = synthetic_court(20, circle=True)
    assert analyze_chip(img, b, p, RES)["circle_strength"] >= 5
    img, b, p = synthetic_court(20, circle=False)
    assert analyze_chip(img, b, p, RES)["circle_strength"] < 5


def test_textured_patch_scores_low():
    rng = np.random.default_rng(1)
    import cv2
    img = cv2.GaussianBlur(rng.integers(40, 200, (500, 500, 3)).astype(np.uint8), (0, 0), 3)
    poly = rotate(box(1018, 2024, 1042, 2036), 15, origin="center")
    f = analyze_chip(img, (1000, 2000, 1060, 2060), poly, RES)
    img_c, b, p = synthetic_court(15)
    assert f["line_score"] < analyze_chip(img_c, b, p, RES)["line_score"] - 0.3


def test_surface_class_palette():
    assert surface_class(20, 0.6, 0.6) == "saibro"
    assert surface_class(120, 0.4, 0.5) == "verde"
    assert surface_class(220, 0.5, 0.6) == "azul"
    assert surface_class(185, 0.5, 0.8) == "ciano"
    assert surface_class(100, 0.05, 0.5) == "cinza"


def test_calibration_keeps_target_share_of_weak_positives():
    rng = np.random.default_rng(0)
    n = 200
    f = pd.DataFrame({"line_score": rng.uniform(0.3, 0.9, n), "grad_axis_frac": rng.uniform(0.25, 0.6, n),
                      "L": rng.normal(55, 5, n), "a": rng.normal(20, 5, n), "b": rng.normal(30, 5, n),
                      "pool_like": False, "too_dark": False, "vegetation_like": False,
                      "multisport_like": False})
    pos = pd.Series(True, index=f.index)
    cfg = {"target_recall_osm": 0.97, "palette_k": 3}
    out = decide(f, calibrate(f, pos, cfg, 0))
    assert out.verify_pass.mean() >= 0.97
