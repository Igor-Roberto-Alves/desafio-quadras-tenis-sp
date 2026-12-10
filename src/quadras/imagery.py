"""Etapa 3. Download das ortofotos (GeoSampa WMS) com cache, retomada, limite de taxa e log.

Fonte: Prefeitura de São Paulo, GeoSampa, camada ORTO_RGB_2020 (ortofoto RGB 2020),
servida em EPSG:31983. Cada recorte cobre a célula de 250 m + 25 m de borda.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

UA = {"User-Agent": "quadras-tenis-research/0.1 (academic exercise)"}


class RateLimiter:
    """Limite global de requisições por segundo, seguro entre threads."""

    def __init__(self, per_sec: float):
        self.min_dt, self.next_t, self.lock = 1.0 / per_sec, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.min_dt
        time.sleep(max(0.0, t - now))


def tile_path(cache_dir: str | Path, cell_id: str, layer: str, px: int) -> Path:
    return Path(cache_dir) / f"{layer}_{px}" / f"{cell_id}.jpg"


def wms_url(cfg: dict, bounds, crs: str) -> tuple[str, dict]:
    im = cfg["imagery"]
    return im["wms_url"], {
        "service": "WMS", "version": "1.3.0", "request": "GetMap",
        "layers": im["layer"], "styles": "", "crs": crs,
        "bbox": ",".join(f"{b:.2f}" for b in bounds),
        "width": im["px"], "height": im["px"], "format": im["format"],
    }


def fetch_one(session, url, params, out: Path, limiter: RateLimiter, retries: int) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    for k in range(retries + 1):
        limiter.wait()
        try:
            r = session.get(url, params=params, timeout=60, headers=UA)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                tmp = out.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(out)  # escrita atômica = retomada segura
                return "ok", len(r.content), time.perf_counter() - t0
            err = f"http {r.status_code} {r.headers.get('content-type')}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(2 ** k)
    return f"fail:{err}", 0, time.perf_counter() - t0


def chip_path(cache_dir: str | Path, layer: str, res: float, bounds) -> Path:
    minx, miny, maxx, maxy = bounds
    key = f"{(minx + maxx) / 2:.1f}_{(miny + maxy) / 2:.1f}_{maxx - minx:.1f}"
    return Path(cache_dir) / f"{layer}_r{int(round(res * 100)):03d}" / f"{key}.jpg"


def download_chips(jobs: list[tuple[object, tuple]], cfg: dict, log) -> dict:
    """Recortes ampliados para a verificação. jobs = [(chave, bounds métricos)].
    Mesma fonte, cache, retomada e limite de taxa do download dos tiles.
    Devolve {chave: caminho} só dos recortes disponíveis."""
    im, v = cfg["imagery"], cfg["verify"]
    res = v["res_m"]
    limiter = RateLimiter(im["max_requests_per_sec"])
    paths, todo = {}, []
    for key, b in jobs:
        out = chip_path(v["cache_dir"], im["layer"], res, b)
        paths[key] = out
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            px = int(round((b[2] - b[0]) / res))
            url, params = wms_url(cfg, b, cfg["crs_metric"])
            params.update(width=px, height=px)
            todo.append((key, url, params, out))
    log.log("zoom_plan", total=len(jobs), cached=len(jobs) - len(todo), todo=len(todo), res_m=res)
    stats, t0 = {"ok": 0, "fail": 0, "bytes": 0}, time.perf_counter()
    with requests.Session() as sess, ThreadPoolExecutor(im["workers"]) as ex:
        futs = {ex.submit(fetch_one, sess, url, p, out, limiter, im["retries"]): key for key, url, p, out in todo}
        for i, f in enumerate(as_completed(futs), 1):
            status, nbytes, _ = f.result()
            if status == "ok":
                stats["ok"] += 1
                stats["bytes"] += nbytes
            else:
                stats["fail"] += 1
                log.log("zoom_fail", key=str(futs[f]), status=status)
            if i % 200 == 0:
                log.log("zoom_progress", done=i, of=len(todo), elapsed_s=round(time.perf_counter() - t0, 1))
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    log.log("zoom_done", **stats)
    return {k: p for k, p in paths.items() if p.exists()}


def download(cells, cfg: dict, log, cell_m: float, margin_m: float) -> dict:
    from .grid import tile_bounds

    im = cfg["imagery"]
    limiter = RateLimiter(im["max_requests_per_sec"])
    todo, cached = [], 0
    for r in cells.itertuples():
        out = tile_path(im["cache_dir"], r.cell_id, im["layer"], im["px"])
        if out.exists():
            cached += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        todo.append((r.cell_id, tile_bounds(r.x0, r.y0, cell_m, margin_m), out))
    log.log("download_plan", total=len(cells), cached=cached, todo=len(todo))
    stats = {"ok": 0, "fail": 0, "bytes": 0}
    t0 = time.perf_counter()
    with requests.Session() as sess, ThreadPoolExecutor(im["workers"]) as ex:
        futs = {ex.submit(fetch_one, sess, *wms_url(cfg, b, cfg["crs_metric"]), out, limiter, im["retries"]): cid
                for cid, b, out in todo}
        for i, f in enumerate(as_completed(futs), 1):
            status, nbytes, dt = f.result()
            if status == "ok":
                stats["ok"] += 1
                stats["bytes"] += nbytes
            else:
                stats["fail"] += 1
                log.log("download_fail", cell_id=futs[f], status=status)
            if i % 200 == 0:
                log.log("download_progress", done=i, of=len(todo), elapsed_s=round(time.perf_counter() - t0, 1))
    stats.update(cached=cached, seconds=round(time.perf_counter() - t0, 1))
    log.log("download_done", **stats)
    return stats
