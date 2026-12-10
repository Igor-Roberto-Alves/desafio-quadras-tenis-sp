"""Etapa 6c (opcional, desligada por padrão). Re-pontuação das candidatas por embeddings DINOv2.

Ideia: baixar a confiança do YOLO para propor quase tudo e decidir "é quadra de tênis?"
pela semelhança visual com quadras conhecidas, num espaço de embeddings genérico
(DINOv2, auto-supervisionado, sem ajuste fino).

Recorte de entrada: quadrado de `side_m` metros centrado na caixa orientada, girado
para o eixo longo ficar na horizontal (mesmo referencial de `verify.warp_to_frame`),
reamostrado para `px` x `px`. Fonte: o recorte ampliado da verificação (0,12 m/px,
`source: zoom`) ou o tile do detector (0,29 m/px, `source: tile`).
Embedding: CLS, média dos patches ou os dois concatenados, normalizado (L2).

Conjunto de referência, montado SEM a auditoria (células de labels.csv e da fase 2b
ficam de fora como referência; elas só recebem nota):
  positivas  candidatas com IoU >= `positive_iou` com polígono do OSM (rótulo fraco)
  negativas  (i) recortes aleatórios em células da fase 2a longe de OSM e de detecções,
             (ii) candidatas rejeitadas pelo verificador por motivo "duro" e sem OSM,
             (iii) opcional: detecções de score baixo longe do OSM (ruidosas: parte é
             quadra real não mapeada)
Nota: kNN (média dos k maiores cossenos com as positivas menos com as negativas) ou
regressão logística (L2, classes balanceadas). Itens da referência recebem nota fora
da dobra (validação cruzada agrupada por célula); os demais, do modelo com tudo.
Limiar: quantil das notas fora da dobra das positivas que mantém `target_recall_osm`.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import obb_frame, warp_to_frame

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
HARD_REJECT = ("poliesportiva?", "cor_estranha", "vegetacao?", "piscina?", "escuro/coberta?", "sem_geometria")

DEFAULTS = {
    "enabled": False,
    "mode": "and",              # and = verificador E embedding; only = só embedding; flag = só anota
    "model": "facebook/dinov2-small",
    "source": "zoom",           # zoom (0,12 m/px) | tile (0,29 m/px)
    "side_m": 40.0,
    "px": 224,
    "pool": "both",             # cls | mean | both
    "method": "knn",            # knn | logreg
    "k": 5,
    "logreg_l2": 1e-2,
    "folds": 5,
    "positive_iou": 0.3,
    "target_recall_osm": 0.97,
    "negatives": {"random": 600, "random_min_dist_m": 60, "rejected": True,
                  "lowscore_max": None, "lowscore_min_dist_m": 150},
    "batch": 32,
    "threads": 4,
    "cache_dir": "data/embed",
}


def merged_cfg(e: dict | None) -> dict:
    out = {**DEFAULTS, **(e or {})}
    out["negatives"] = {**DEFAULTS["negatives"], **((e or {}).get("negatives") or {})}
    return out


# ---------------------------------------------------------------- recorte e modelo
def aligned_crop(img: np.ndarray, bounds, center, u, side_m: float, px: int) -> np.ndarray:
    """Quadrado de `side_m` m centrado em `center`, eixo `u` na horizontal, `px` x `px`."""
    import cv2
    res = side_m / px
    src_res = (bounds[2] - bounds[0]) / img.shape[1]
    if res > 1.5 * src_res:   # reduz com antisserrilhado antes de reamostrar
        img = cv2.GaussianBlur(img, (0, 0), 0.5 * res / src_res)
    out = warp_to_frame(img, bounds, center, u, res, half_u=side_m / 2, half_v=side_m / 2)
    return out[:px, :px]


def load_model(name: str, threads: int = 4):
    import torch
    from transformers import AutoModel
    torch.set_num_threads(threads)
    return AutoModel.from_pretrained(name).eval()


def embed_batch(model, crops: list[np.ndarray], batch: int = 32) -> np.ndarray:
    """Devolve [CLS | média dos patches] (sem normalizar), shape (n, 2d)."""
    import torch
    out = []
    for s in range(0, len(crops), batch):
        x = np.stack(crops[s:s + batch]).astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            h = model(pixel_values=x).last_hidden_state
        out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def pool(raw: np.ndarray, how: str) -> np.ndarray:
    d = raw.shape[1] // 2
    x = {"cls": raw[:, :d], "mean": raw[:, d:]}.get(how)
    if x is None:  # both: cada metade normalizada antes de concatenar
        x = np.hstack([l2n(raw[:, :d]), l2n(raw[:, d:])])
    return l2n(x)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class EmbedCache:
    """Cache em disco (npz) de embeddings brutos por chave de recorte."""

    def __init__(self, cache_dir, e: dict):
        tag = f"{e['model'].replace('/', '_')}_{e['source']}_s{e['side_m']:g}_p{e['px']}"
        self.path = Path(cache_dir) / f"{tag}.npz"
        self.d: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path)
            self.d = dict(zip(z["keys"].tolist(), z["emb"]))

    @staticmethod
    def key(img_path, center, u) -> str:
        s = f"{img_path}|{center[0]:.2f}|{center[1]:.2f}|{u[0]:.4f}|{u[1]:.4f}"
        return hashlib.sha1(s.encode()).hexdigest()

    def save(self):
        if not self.d:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.d))
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=keys, emb=np.stack([self.d[k] for k in keys]))
        tmp.rename(self.path)


def embed_items(items: list[tuple], e: dict, log=None) -> tuple[np.ndarray, dict]:
    """items = [(caminho_da_imagem, bounds, center, u)]. Usa o cache; devolve (brutos, tempos)."""
    from PIL import Image
    cache = EmbedCache(e["cache_dir"], e)
    keys = [EmbedCache.key(p, c, u) for p, _, c, u in items]
    todo = [i for i, k in enumerate(keys) if k not in cache.d]
    t_crop = t_emb = 0.0
    if todo:
        model = load_model(e["model"], e["threads"])
        imgs: dict[str, np.ndarray] = {}
        for s in range(0, len(todo), 256):
            chunk = todo[s:s + 256]
            t0 = time.perf_counter()
            crops = []
            for i in chunk:
                p, b, c, u = items[i]
                if p not in imgs:
                    if len(imgs) > 64:
                        imgs.clear()
                    imgs[p] = np.array(Image.open(p).convert("RGB"))
                crops.append(aligned_crop(imgs[p], b, c, u, e["side_m"], e["px"]))
            t1 = time.perf_counter()
            raw = embed_batch(model, crops, e["batch"])
            t2 = time.perf_counter()
            t_crop, t_emb = t_crop + t1 - t0, t_emb + t2 - t1
            for i, r in zip(chunk, raw):
                cache.d[keys[i]] = r.astype(np.float32)
            if log:
                log.log("embed_progress", done=min(s + 256, len(todo)), of=len(todo),
                        s_per_crop=round((t_crop + t_emb) / min(s + 256, len(todo)), 4))
        cache.save()
    raw = np.stack([cache.d[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)
    n = max(len(todo), 1)
    return raw, {"computed": len(todo), "cached": len(items) - len(todo),
                 "s_per_crop_warp": t_crop / n, "s_per_crop_model": t_emb / n}


# ---------------------------------------------------------------- nota
def group_folds(groups, k: int, seed: int) -> np.ndarray:
    g = pd.Series(groups).astype(str)
    uniq = np.array(sorted(g.unique()))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = dict(zip(uniq[perm], np.arange(len(uniq)) % k))
    return g.map(fold_of).to_numpy()


def knn_score(X: np.ndarray, P: np.ndarray, N: np.ndarray, k: int) -> np.ndarray:
    def topk(R):
        if len(R) == 0:
            return np.zeros(len(X))
        S = X @ R.T
        kk = min(k, S.shape[1])
        return np.sort(S, axis=1)[:, -kk:].mean(1)
    return topk(P) - topk(N)


def logreg_fit(X: np.ndarray, y: np.ndarray, l2: float, iters: int = 200):
    """Regressão logística com pesos de classe balanceados e penalidade L2 (LBFGS)."""
    import torch
    Xt, yt = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    pos = max(float(yt.sum()), 1.0)
    neg = max(float(len(yt) - yt.sum()), 1.0)
    sw = torch.where(yt > 0, len(yt) / (2 * pos), len(yt) / (2 * neg))
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none")).mean() \
            + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def fit_score(Xr: np.ndarray, yr: np.ndarray, Xq: np.ndarray, e: dict) -> np.ndarray:
    if e["method"] == "logreg":
        w, b = logreg_fit(Xr, yr, e["logreg_l2"])
        return Xq @ w + b
    return knn_score(Xq, Xr[yr == 1], Xr[yr == 0], e["k"])


def score_reference_and_queries(Xr, yr, groups, Xq, e: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Notas fora da dobra para a referência (dobras agrupadas por célula) e do modelo
    completo para as consultas."""
    folds = group_folds(groups, e["folds"], seed)
    oof = np.full(len(Xr), np.nan)
    for k in range(e["folds"]):
        te = folds == k
        if te.any() and (~te).any():
            oof[te] = fit_score(Xr[~te], yr[~te], Xr[te], e)
    q = fit_score(Xr, yr, Xq, e) if len(Xq) else np.zeros(0)
    return oof, q


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---------------------------------------------------------------- referência
def random_negative_sites(sample: pd.DataFrame, n: int, avoid_xy: np.ndarray, min_dist: float,
                          cell_m: float, seed: int) -> pd.DataFrame:
    """Pontos aleatórios no núcleo de células da fase 2a, longe (>= min_dist) de `avoid_xy`
    (centros de OSM e de detecções), com orientação aleatória."""
    rng = np.random.default_rng(seed)
    avoid_xy = np.asarray(avoid_xy, float).reshape(-1, 2)
    rows, tries = [], 0
    while len(rows) < n and tries < 50 * n:
        tries += 1
        r = sample.iloc[rng.integers(len(sample))]
        x, y = r.x0 + rng.uniform(0, cell_m), r.y0 + rng.uniform(0, cell_m)
        if len(avoid_xy) and np.hypot(avoid_xy[:, 0] - x, avoid_xy[:, 1] - y).min() < min_dist:
            continue
        th = rng.uniform(0, np.pi)
        rows.append({"cell_id": r.cell_id, "cx": x, "cy": y, "ux": np.cos(th), "uy": np.sin(th)})
    return pd.DataFrame(rows, columns=["cell_id", "cx", "cy", "ux", "uy"])


def build_reference(cand: pd.DataFrame, f: pd.DataFrame, osm_dist: pd.Series, audit_cells: set,
                    e: dict) -> pd.Series:
    """Rótulo fraco de cada candidata: 1 positiva, 0 negativa, NaN fora da referência."""
    ng = e["negatives"]
    free = ~cand.cell_id.isin(audit_cells)
    lab = pd.Series(np.nan, index=cand.index)
    pos = free & (cand.iou_osm >= e["positive_iou"])
    lab[pos] = 1
    if ng["rejected"] and "verify_reason" in f:
        rej = free & (cand.iou_osm < 0.1) & f.verify_reason.reindex(cand.index).isin(HARD_REJECT)
        lab[rej & ~pos] = 0
    if ng["lowscore_max"] is not None:
        low = free & (cand.score < ng["lowscore_max"]) & (osm_dist.reindex(cand.index) >= ng["lowscore_min_dist_m"])
        lab[low & ~pos] = 0
    return lab


# ---------------------------------------------------------------- etapa
def run(g, cand_idx, f: pd.DataFrame, chip_paths: dict, chip_bnds: dict, sample: pd.DataFrame,
        osm_metric, audit_cells: set, cfg: dict, log, tile_fn, save_path=None) -> tuple[pd.DataFrame, dict]:
    """Nota de embedding para cada candidata (índices de `g`). Devolve (colunas novas, calibração)."""
    from .grid import tile_bounds
    from .imagery import download_chips
    from .verify import chip_bounds

    e = merged_cfg(cfg["verify"].get("embed"))
    seed = cfg["seed"]
    gr = cfg["grid"]
    cand = g.loc[cand_idx]
    xy0 = sample.set_index("cell_id")[["x0", "y0"]]

    def tile_item(cell, center, u):
        x0, y0 = xy0.loc[cell]
        return (str(tile_fn(cell)), tile_bounds(x0, y0, gr["cell_m"], gr["margin_m"]), center, u)

    # 1. candidatas
    items, idx = [], []
    for i, r in cand.iterrows():
        center, u, _, _ = obb_frame(r.geometry)
        if e["source"] == "tile":
            items.append(tile_item(r.cell_id, center, u))
        elif i in chip_paths:
            items.append((str(chip_paths[i]), chip_bnds[i], center, u))
        else:
            continue          # sem recorte ampliado: fica sem nota (não descarta)
        idx.append(i)
    t0 = time.perf_counter()
    Xc_raw, tc = embed_items(items, e, log)
    t_cand = time.perf_counter() - t0

    # 2. negativas aleatórias (células fora da auditoria, longe de OSM e de detecções)
    # sorteio estável entre variantes (evita só o OSM); depois tira os pontos perto de detecções
    osm_c = osm_metric.geometry.centroid
    det_c = g.geometry.centroid
    md = e["negatives"]["random_min_dist_m"]
    free_cells = sample[~sample.cell_id.isin(audit_cells)].sort_values("cell_id")
    n_rnd = int(e["negatives"]["random"])
    neg_sites = random_negative_sites(free_cells, 2 * n_rnd, np.c_[osm_c.x, osm_c.y], md, gr["cell_m"], seed)
    dxy = np.c_[det_c.x, det_c.y]
    far = [len(dxy) == 0 or np.hypot(dxy[:, 0] - r.cx, dxy[:, 1] - r.cy).min() >= md for r in neg_sites.itertuples()]
    neg_sites = neg_sites[np.asarray(far, bool)].head(n_rnd).reset_index(drop=True)
    rnd_items = []
    if len(neg_sites):
        if e["source"] == "tile":
            rnd_items = [tile_item(r.cell_id, (r.cx, r.cy), np.array([r.ux, r.uy])) for r in neg_sites.itertuples()]
        else:
            jobs = [(k, chip_bounds((r.cx, r.cy), 0.0, cfg["verify"]["min_side_m"]))
                    for k, r in enumerate(neg_sites.itertuples())]
            got = download_chips(jobs, cfg, log)
            jb = dict(jobs)
            rnd_items = [(str(got[k]), jb[k], (r.cx, r.cy), np.array([r.ux, r.uy]))
                         for k, r in enumerate(neg_sites.itertuples()) if k in got]
            neg_sites = neg_sites.iloc[[k for k in range(len(neg_sites)) if k in got]]
    Xn_raw, tn = embed_items(rnd_items, e, log)

    # 3. referência e nota
    osm_poly = osm_metric[osm_metric.geom_type != "Point"]
    osm_dist = cand.geometry.centroid.apply(lambda p: float(osm_poly.distance(p).min()) if len(osm_poly) else np.inf)
    lab = build_reference(cand, f, osm_dist, audit_cells, e).loc[idx]
    Xc = pool(Xc_raw, e["pool"]) if len(idx) else np.zeros((0, 1))
    Xn = pool(Xn_raw, e["pool"]) if len(rnd_items) else np.zeros((0, Xc.shape[1]))
    in_ref = lab.notna().to_numpy()
    Xr = np.vstack([Xc[in_ref], Xn])
    yr = np.concatenate([lab[in_ref].to_numpy(), np.zeros(len(Xn))]).astype(int)
    groups = np.concatenate([cand.loc[idx].cell_id.to_numpy()[in_ref], neg_sites.cell_id.to_numpy()])
    oof, q = score_reference_and_queries(Xr, yr, groups, Xc[~in_ref], e, seed)
    score = np.empty(len(idx))
    score[in_ref] = oof[:in_ref.sum()]
    score[~in_ref] = q
    pos_oof = oof[yr == 1]
    t = float(np.quantile(pos_oof, 1 - e["target_recall_osm"])) if len(pos_oof) else -np.inf

    if save_path is not None:   # insumos para comparar configurações só com rótulos fracos
        cc = cand.loc[idx]
        np.savez_compressed(save_path, Xc_raw=Xc_raw, Xn_raw=Xn_raw, det_index=np.asarray(idx),
                            cell_id=cc.cell_id.to_numpy().astype(str), score=cc.score.to_numpy(),
                            iou_osm=cc.iou_osm.to_numpy(), osm_dist=osm_dist.loc[idx].to_numpy(),
                            verify_reason=f.verify_reason.reindex(idx).fillna("").to_numpy().astype(str),
                            audit=cc.cell_id.isin(audit_cells).to_numpy(),
                            neg_cell=neg_sites.cell_id.to_numpy().astype(str))
    out = pd.DataFrame(index=cand.index)
    out["embed_score"] = pd.Series(score, index=idx)
    out["embed_ref"] = lab.map({1.0: "pos", 0.0: "neg"}).reindex(cand.index).fillna("")
    out["embed_pass"] = out.embed_score.isna() | (out.embed_score >= t)
    neg_parts = {"random": int(len(Xn)), "candidates": int((yr[:in_ref.sum()] == 0).sum())}
    cal = {"threshold": t, "n_pos": int((yr == 1).sum()), "n_neg": int((yr == 0).sum()), "negatives": neg_parts,
           "oof_auc_pos_vs_neg": auc(pos_oof, oof[yr == 0]),
           "oof_auc_pos_vs_random": auc(pos_oof, oof[len(Xr) - len(Xn):]),
           "pos_kept_share": float((pos_oof >= t).mean()) if len(pos_oof) else float("nan"),
           "candidates_scored": int(len(idx)), "candidates_no_chip": int(len(cand) - len(idx)),
           "candidates_pass": int(out.embed_pass.sum()),
           "seconds_candidates": round(t_cand, 1), "timing_candidates": tc, "timing_random": tn,
           "audit_cells_excluded": int(cand.cell_id.isin(audit_cells).sum()),
           "config": {k: v for k, v in e.items() if k != "enabled"}}
    return out, cal
