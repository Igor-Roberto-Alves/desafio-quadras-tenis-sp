"""Etapa 6b. Dupla checagem das candidatas, independente do detector.

Para cada detecção que passou nos filtros geométricos, baixamos um recorte ampliado
("zoom") centrado nela, na resolução nativa da ortofoto (~0,12 m/px, contra 0,29 m/px
do tile usado pelo detector). Como a escala é conhecida, a quadra oficial tem tamanho
conhecido em pixels e podemos compará-la com a planta das linhas.

O recorte é reamostrado num referencial alinhado à caixa orientada (u = eixo longo,
v = eixo curto, origem no centro, em metros). Sobre ele calculamos:

Gradiente / geometria
  grad_axis_frac  fração da energia do gradiente (pixels acima da mediana de |∇|)
                  cuja orientação está a <= 10° dos eixos da caixa. Textura isotrópica
                  dá ~0,22; linhas e bordas retas alinhadas à caixa dão mais.
  line_score      correlação (Pearson) entre os perfis das linhas brancas (top-hat)
                  e a planta oficial: linhas de fundo e de saque ao longo de u,
                  laterais de duplas e simples ao longo de v. Busca o melhor
                  deslocamento, ±2° de ângulo e escala 0,92–1,04 (quadras fora do padrão).
  circle_strength contraste de um círculo de raio 1,5–3,4 m perto do centro (Hough sobre o
                  top-hat). Tênis não tem curvas; poliesportivas (futsal/basquete) têm
                  círculo central -> fora pela definição (docs/definicoes.md).
Paleta de cor (superfície de jogo, sem as linhas)
  surface_class   saibro / verde / azul / cinza / ciano / amarelo / outro
  white_frac      fração de pixels de linha (claros e pouco saturados)
  uniformity      fração da superfície a ΔE <= 15 da cor mediana (Lab)
  texture         desvio-padrão da luminância na superfície
  palette_dist    ΔE até a cor mais próxima da paleta de referência, aprendida
                  nas candidatas que casam com polígonos do OSM (rótulo fraco)
  flags           pool_like, vegetation_like, too_dark, no_lines, palette_outlier

Os limiares são calibrados só com rótulos fracos (OSM), nunca com a auditoria manual:
escolhidos para manter `target_recall_osm` das candidatas que casam com o OSM.
Assim o verificador é uma função fixa aplicada igualmente a todas as células antes do
sorteio da auditoria, e o estimador por diferença continua corrigindo o viés que sobrar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COURT_L, COURT_W = 23.77, 10.97
# (posição em metros a partir do centro, peso). Linhas perpendiculares a u:
# a rede aparece mais como sombra escura do que como faixa clara: peso baixo
U_LINES = [(-11.885, 1.0), (-6.40, 1.0), (6.40, 1.0), (11.885, 1.0), (0.0, 0.3)]   # fundo, saque, rede
# Linhas paralelas a u (posição em v): duplas, simples, linha central de saque (só no meio)
V_LINES = [(-5.485, 1.0), (-4.115, 1.0), (4.115, 1.0), (5.485, 1.0), (0.0, 0.5)]
FRAME_U, FRAME_V = 16.0, 9.0          # meia-largura do referencial (m)
SIGMA_M = 0.25                        # largura das linhas no gabarito (m)

FEATURES = ["grad_axis_frac", "line_score", "circle_strength", "white_frac", "uniformity", "texture", "surface_h",
            "surface_s", "surface_v", "L", "a", "b"]


# ---------------------------------------------------------------- geometria
def obb_frame(poly):
    """Centro, vetor unitário do eixo longo e dimensões (m) de um retângulo orientado."""
    r = poly.minimum_rotated_rectangle
    xs, ys = (np.asarray(v) for v in r.exterior.coords.xy)
    e = np.array([[xs[k + 1] - xs[k], ys[k + 1] - ys[k]] for k in range(2)])
    lens = np.hypot(e[:, 0], e[:, 1])
    i = int(np.argmax(lens))
    u = e[i] / lens[i]
    c = r.centroid
    return (c.x, c.y), u, float(lens.max()), float(lens.min())


def chip_bounds(center, long_m: float, min_side: float = 60.0):
    half = max(min_side, 1.5 * long_m) / 2
    x, y = center
    return (x - half, y - half, x + half, y + half)


def warp_to_frame(img: np.ndarray, bounds, center, u, res: float, angle_deg: float = 0.0, scale: float = 1.0,
                  half_u: float = FRAME_U, half_v: float = FRAME_V):
    """Reamostra `img` (recorte com `bounds` métricos) para o referencial da quadra.
    Saída: H x W com u na horizontal e v na vertical, `res` m/px, quadra escalada por 1/scale.
    `half_u`/`half_v` = meia-largura do referencial em metros (padrão: o da verificação)."""
    import cv2
    th = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    eu = rot @ np.asarray(u, float)
    ev = np.array([-eu[1], eu[0]])
    minx, miny, maxx, maxy = bounds
    sx = img.shape[1] / (maxx - minx)
    sy = img.shape[0] / (maxy - miny)
    W, H = int(round(2 * half_u / res)), int(round(2 * half_v / res))
    m = res * scale  # metros por pixel de saída, no terreno
    # ponto de saída (i, j) -> métrico: c + (i - W/2) m eu + (H/2 - j) m ev -> pixel de entrada
    cx, cy = center
    a = np.array([[sx * m * eu[0], -sx * m * ev[0]], [-sy * m * eu[1], sy * m * ev[1]]])
    t = np.array([sx * (cx - minx) - a[0] @ [W / 2, H / 2], sy * (maxy - cy) - a[1] @ [W / 2, H / 2]])
    M = np.hstack([a, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- gradiente
def tophat(gray: np.ndarray, res: float) -> np.ndarray:
    """Realça estruturas claras mais finas que ~1 m (as linhas pintadas)."""
    import cv2
    k = max(3, int(round(1.0 / res)) | 1)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def grad_axis_frac(gray: np.ndarray, mask: np.ndarray, tol_deg: float = 10.0) -> float:
    import cv2
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)[mask]
    if mag.size == 0 or mag.max() == 0:
        return float("nan")
    ang = np.degrees(np.arctan2(gy, gx))[mask] % 90.0
    d = np.minimum(ang, 90.0 - ang)
    strong = mag > np.median(mag)
    w = mag[strong]
    return float((w * (d[strong] <= tol_deg)).sum() / w.sum())


def _template(n: int, res: float, lines, offset_m: float) -> np.ndarray:
    x = (np.arange(n) - n / 2 + 0.5) * res
    t = np.zeros(n)
    for p, w in lines:
        t += w * np.exp(-0.5 * ((x - p - offset_m) / SIGMA_M) ** 2)
    return t


def _best_corr(profile: np.ndarray, res: float, lines, max_off_m: float) -> tuple[float, float]:
    p = profile - profile.mean()
    sp = np.linalg.norm(p)
    if sp == 0:
        return 0.0, 0.0
    best, best_off = -1.0, 0.0
    for off in np.arange(-max_off_m, max_off_m + 1e-9, res):
        t = _template(len(profile), res, lines, off)
        t = t - t.mean()
        r = float(p @ t / (sp * np.linalg.norm(t)))
        if r > best:
            best, best_off = r, float(off)
    return best, best_off


def line_match(gray_frame: np.ndarray, res: float) -> dict:
    """Correlação dos perfis de linha com a planta oficial, num referencial já alinhado."""
    th = tophat(gray_frame, res).astype(np.float32)
    H, W = th.shape
    vv = (np.arange(H) - H / 2 + 0.5) * res
    uu = (np.arange(W) - W / 2 + 0.5) * res
    pu = th[np.abs(vv) <= COURT_W / 2 + 0.3].mean(axis=0)            # perfil ao longo de u
    pv = th[:, np.abs(uu) <= COURT_L / 2 + 0.3].mean(axis=1)         # perfil ao longo de v
    ru, ou = _best_corr(pu, res, U_LINES, 3.0)
    rv, ov = _best_corr(pv, res, V_LINES, 2.0)
    return {"r_u": ru, "r_v": rv, "line_score": (ru + rv) / 2, "off_u": ou, "off_v": ov}


def circle_strength(gray_frame: np.ndarray, res: float, off_u: float = 0.0, off_v: float = 0.0) -> float:
    """Maior contraste (top-hat médio no anel) de um círculo detectado por Hough cujo centro
    cai a menos de 3 m (u) e 2,5 m (v) do centro da quadra. 0 = nenhum círculo."""
    import cv2
    th = cv2.GaussianBlur(tophat(gray_frame, res), (5, 5), 1.2)
    H, W = th.shape
    cs = cv2.HoughCircles(th, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=10, param1=60, param2=0.75,
                          minRadius=int(1.5 / res), maxRadius=int(3.4 / res))
    if cs is None:
        return 0.0
    yy, xx = np.ogrid[:H, :W]
    best = 0.0
    for x, y, r in cs[0]:
        u = (x - W / 2 + 0.5) * res - off_u
        v = (y - H / 2 + 0.5) * res - off_v
        if abs(u) < 3 and abs(v) < 2.5:
            ring = np.abs(np.hypot(xx - x, yy - y) - r) < 2
            best = max(best, float(th[ring].mean()))
    return best


# ---------------------------------------------------------------- cor
def color_features(rgb_frame: np.ndarray, res: float, off_u: float = 0.0, off_v: float = 0.0) -> dict:
    """Paleta da superfície de jogo (retângulo oficial no melhor deslocamento), sem as linhas."""
    import cv2
    f = rgb_frame.astype(np.float32) / 255.0
    H, W = f.shape[:2]
    # mesmas coordenadas dos perfis em line_match (eixo das linhas da imagem); o centro
    # da quadra está em (off_u, off_v) nesse sistema
    vv = (np.arange(H) - H / 2 + 0.5) * res - off_v
    uu = (np.arange(W) - W / 2 + 0.5) * res - off_u
    core = (np.abs(vv)[:, None] <= COURT_W / 2 - 0.3) & (np.abs(uu)[None, :] <= COURT_L / 2 - 0.3)
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)          # H em graus, S e V em [0, 1]
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    # linha = faixa fina mais clara que o entorno e pouco saturada (no saibro ela é creme)
    gray = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    line = (tophat(gray, res) > 8) & (hsv[..., 1] < 0.45) & (hsv[..., 2] > 0.4)
    surf = core & ~line
    if surf.sum() < 50:
        return {"white_frac": float("nan")}
    med = np.median(lab[surf], axis=0)
    de = np.linalg.norm(lab[surf] - med, axis=1)
    mean_rgb = f[surf].mean(axis=0, keepdims=True)[None]
    h, s, v = cv2.cvtColor(mean_rgb.astype(np.float32), cv2.COLOR_RGB2HSV)[0, 0]
    return {"white_frac": float((line & core).sum() / core.sum()), "uniformity": float((de <= 15).mean()),
            "texture": float(lab[..., 0][surf].std()), "surface_h": float(h), "surface_s": float(s),
            "surface_v": float(v), "L": float(med[0]), "a": float(med[1]), "b": float(med[2])}


def surface_class(h: float, s: float, v: float) -> str:
    if np.isnan(h):
        return "indef"
    if s < 0.12:
        return "cinza"
    if h < 40 or h >= 340:
        return "saibro"
    if h < 70:
        return "amarelo"
    if h < 165:
        return "verde"
    if h < 200:
        return "ciano"
    if h < 260:
        return "azul"
    return "outro"


# ---------------------------------------------------------------- por candidata
def analyze_chip(img_rgb: np.ndarray, bounds, poly, res: float) -> dict:
    """Todas as features de uma candidata. Escolhe o melhor ângulo (±2°) e escala."""
    import cv2
    center, u, long_m, short_m = obb_frame(poly)
    gray_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    best = None
    for ang in (-2.0, -1.0, 0.0, 1.0, 2.0):
        for sc in (0.92, 0.97, 1.0, 1.04):
            g = warp_to_frame(gray_full, bounds, center, u, res, ang, sc)
            m = line_match(g, res)
            if best is None or m["line_score"] > best["line_score"]:
                best = {**m, "angle": ang, "scale": sc}
    g = warp_to_frame(gray_full, bounds, center, u, res, best["angle"], best["scale"])
    rgb = warp_to_frame(img_rgb, bounds, center, u, res, best["angle"], best["scale"])
    H, W = g.shape
    vv = (np.arange(H) - H / 2 + 0.5) * res
    uu = (np.arange(W) - W / 2 + 0.5) * res
    box = (np.abs(vv)[:, None] <= short_m / 2 + 1) & (np.abs(uu)[None, :] <= long_m / 2 + 1)
    out = {"grad_axis_frac": grad_axis_frac(g, box), **best,
           "circle_strength": circle_strength(g, res, best["off_u"], best["off_v"]),
           **color_features(rgb, res, best["off_u"], best["off_v"]),
           "obb_long_m": long_m, "obb_short_m": short_m}
    out["surface_class"] = surface_class(out.get("surface_h", np.nan), out.get("surface_s", np.nan),
                                         out.get("surface_v", np.nan))
    return out


# ---------------------------------------------------------------- paleta e decisão
def fit_palette(lab: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k-means simples (Lloyd) nas cores medianas das positivas fracas."""
    rng = np.random.default_rng(seed)
    k = min(k, len(lab))
    c = lab[rng.choice(len(lab), k, replace=False)]
    for _ in range(50):
        lbl = np.argmin(((lab[:, None] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([lab[lbl == j].mean(0) if (lbl == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c


def palette_distance(lab: np.ndarray, palette: np.ndarray) -> np.ndarray:
    return np.sqrt(((lab[:, None] - palette[None]) ** 2).sum(-1)).min(1)


def add_flags(f: pd.DataFrame, cfg_v: dict) -> pd.DataFrame:
    fl = cfg_v["flags"]
    f = f.copy()
    f["pool_like"] = (f.surface_class == "ciano") & (f.surface_s > fl["pool_min_s"])
    f["vegetation_like"] = (f.surface_class == "verde") & (f.texture > fl["veg_min_texture"]) & \
        (f.uniformity < fl["veg_max_uniformity"])
    f["too_dark"] = f.surface_v < fl["dark_max_v"]
    f["no_lines"] = f.white_frac < fl["min_white_frac"]
    f["multisport_like"] = f.circle_strength >= fl["circle_min"]
    return f


def calibrate(f: pd.DataFrame, positive: pd.Series, cfg_v: dict, seed: int) -> dict:
    """Limiares a partir só das positivas fracas (candidatas que casam com o OSM).

    Regra: passa se (line_score >= t_line) OU (grad_axis_frac >= t_grad E cor dentro da
    paleta E sem flag dura). t_line e t_grad são quantis baixos das positivas; t_pal é
    o quantil alto da distância das positivas à paleta.
    """
    q = 1 - cfg_v["target_recall_osm"]
    pos = f[positive & f.line_score.notna() & f.L.notna()]
    lab = pos[["L", "a", "b"]].to_numpy()
    pal = fit_palette(lab, cfg_v["palette_k"], seed)
    d = palette_distance(lab, pal)
    return {"t_line": float(np.quantile(pos.line_score, q)),
            "t_grad": float(np.quantile(pos.grad_axis_frac, q)),
            "t_pal": float(np.quantile(d, 1 - q)),
            "palette_lab": pal.round(2).tolist(), "n_positive": int(len(pos)), "quantile": q}


def decide(f: pd.DataFrame, cal: dict) -> pd.DataFrame:
    f = f.copy()
    pal = np.asarray(cal["palette_lab"])
    has = f.L.notna() & f.line_score.notna()
    f["palette_dist"] = np.nan
    f.loc[has, "palette_dist"] = palette_distance(f.loc[has, ["L", "a", "b"]].to_numpy(), pal)
    f["palette_outlier"] = f.palette_dist > cal["t_pal"]
    hard = f.pool_like | f.too_dark
    geom_ok = f.grad_axis_frac >= cal["t_grad"]
    lines_ok = f.line_score >= cal["t_line"]
    f["verify_pass"] = lines_ok | (geom_ok & ~f.palette_outlier & ~hard & ~f.vegetation_like)
    f["verify_pass"] &= ~f.multisport_like
    f.loc[~has, "verify_pass"] = True     # sem recorte/feature: não descarta (conservador)
    f["verify_reason"] = np.select(
        [~has, f.multisport_like, lines_ok, geom_ok & ~f.palette_outlier & ~hard & ~f.vegetation_like,
         f.pool_like, f.vegetation_like, f.too_dark, f.palette_outlier & geom_ok],
        ["sem_dado", "poliesportiva?", "linhas", "geometria+cor", "piscina?", "vegetacao?", "escuro/coberta?", "cor_estranha"],
        default="sem_geometria")
    return f


# ---------------------------------------------------------------- inspeção visual
def contact_sheet(items: list[tuple[str, object, object, dict]], res: float, out_path, cols: int = 4) -> None:
    """items = [(caminho_do_recorte, bounds, polígono, features)]. Mostra cada candidata no
    referencial alinhado, com a planta oficial (marcas magenta) e as features principais."""
    from PIL import Image, ImageDraw
    tiles = []
    for path, bounds, poly, f in items:
        img = np.array(Image.open(path).convert("RGB"))
        center, u, _, _ = obb_frame(poly)
        fr = warp_to_frame(img, bounds, center, u, res, f.get("angle", 0.0), f.get("scale", 1.0))
        im = Image.fromarray(fr)
        d = ImageDraw.Draw(im)
        H, W = fr.shape[:2]
        for p, _ in U_LINES:
            x = W / 2 + (p + f.get("off_u", 0.0)) / res
            d.line([(x, 0), (x, 8)], fill=(255, 0, 255), width=2)
        for p, _ in V_LINES:
            y = H / 2 + (p + f.get("off_v", 0.0)) / res
            d.line([(0, y), (8, y)], fill=(255, 0, 255), width=2)
        d.rectangle([0, H - 26, W, H], fill=(0, 0, 0))
        d.text((3, H - 25), f"linhas {f.get('line_score', np.nan):.2f} grad {f.get('grad_axis_frac', np.nan):.2f} "
                            f"circ {f.get('circle_strength', np.nan):.0f} "
                            f"{f.get('surface_class', '')}", fill=(255, 255, 0))
        d.text((3, H - 13), f"{f.get('verify_reason', '')}  dE {f.get('palette_dist', np.nan):.0f}", fill=(255, 255, 255))
        tiles.append(im)
    if not tiles:
        return
    W, H = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * W, (k // cols) * H))
    sheet.save(out_path)
