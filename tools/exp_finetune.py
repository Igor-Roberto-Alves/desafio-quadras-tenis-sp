"""Experimento: ajuste fino do YOLO11s-OBB em SP + reavaliação com o MESMO desenho e rótulos. Um comando:

  make experiments-finetune             # = uv run python tools/exp_finetune.py all

Subcomandos:
  all        dataset + treino (ambos pulados se models/yolo11s-obb-sp.pt existir; --retrain força) ->
             val zero-shot no mesmo split -> detect (uma vez, conf 0,05; pula se já houver) ->
             postprocess -> verify -> estimate em cada variante -> report
  estimate   só re-roda `estimate` nas variantes (ex.: labels.csv mudou) -> report
  report     escreve outputs/experiments/RESULTS_finetune.md e finetune_summary.csv

REGRA DURA: as 154 células auditadas (data/labels/main/labels.csv) nunca entram no treino nem na
validação (nem como margem de recorte vizinho: o núcleo auditado é pintado de cinza). O report
verifica isso de novo e falha se alguma aparecer.

Escreve só em data/finetune/, models/yolo11s-obb-sp.pt, outputs/experiments/finetune*/ e nos dois
arquivos de resultado (mais o cache de recortes data/zoom). Lê outputs/interim/ e data/labels/main/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

EXP = Path("outputs/experiments")
MAIN = Path("outputs/interim")
INPUTS = ["sample_phase2a.csv", "sample_phase2b.csv", "cells.gpkg"]
LABELS = Path("data/labels/main/labels.csv")
DATA = Path("data/finetune")
WEIGHTS = Path("models/yolo11s-obb-sp.pt")
TRAIN_DIR = EXP / "finetune" / "train"
ZS_VAL = EXP / "finetune" / "val_zeroshot.json"
CONCLUSIONS = Path("tools/exp_finetune_conclusions.md")
DETECT_FROM = "finetune"
# (variante, config, min_score)
VARIANTS = [("finetune", "configs/exp_finetune.yaml", 0.25),
            ("finetune_conf010", "configs/exp_finetune_conf010.yaml", 0.10)]
# referência zero-shot (lida, nunca escrita): run principal e o experimento de confiança, se existir
ZERO_SHOT = [("zeroshot (run principal)", Path("outputs"), 0.25),
             ("zeroshot_conf010 (experimento conf)", EXP / "conf010", 0.10)]
THREADS = "4"
ENV = {**os.environ, "OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}


def sh(*args):
    print("==", " ".join(args), flush=True)
    subprocess.run(list(args), check=True, env=ENV)


def cli(cfg: str, step: str):
    sh(sys.executable, "-m", "quadras.cli", "--config", cfg, step)


def prepare(name: str):
    d = EXP / name / "interim"
    d.mkdir(parents=True, exist_ok=True)
    for f in INPUTS:
        shutil.copy2(MAIN / f, d / f)
    if name != DETECT_FROM:
        shutil.copy2(EXP / DETECT_FROM / "interim" / "detections_raw.csv", d / "detections_raw.csv")


def zeroshot_val():
    """Métricas do modelo zero-shot no MESMO split de validação (referência para o mAP do ajuste)."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(int(THREADS))
    r = YOLO("models/yolo11s-obb.pt").val(data=str(DATA / "dataset.yaml"), imgsz=1024, batch=4, device="cpu",
                                          workers=2, project=str((EXP / "finetune").resolve()), name="val_zeroshot",
                                          exist_ok=True, plots=False, verbose=False)
    ZS_VAL.write_text(json.dumps(r.results_dict, indent=2))


def run_all(retrain: bool = False):
    if retrain or not WEIGHTS.exists():      # dataset e pesos andam juntos: só reconstrói se for treinar
        sh(sys.executable, "-m", "quadras.finetune", "build")
        sh(sys.executable, "-m", "quadras.finetune", "train", "--hours", "3", "--threads", THREADS, "--workers", "2")
    if not ZS_VAL.exists():
        zeroshot_val()
    prepare(DETECT_FROM)
    if not (EXP / DETECT_FROM / "interim" / "detections_raw.csv").exists():
        cli(VARIANTS[0][1], "detect")
    for name, cfg, _ in VARIANTS:
        prepare(name)
        for step in ("postprocess", "verify", "estimate"):
            cli(cfg, step)
    report()


def run_estimates():
    for name, cfg, _ in VARIANTS:
        prepare(name)                 # recopia a amostra auditada atual (pode ter crescido)
        cli(cfg, "estimate")
    report()


# ---------------------------------------------------------------- relatório
def _last(exp: Path, step: str, stage: str) -> dict:
    for p in reversed(sorted((exp / "logs").glob(f"{step}_*.jsonl"))):
        hit = [json.loads(x) for x in p.read_text().splitlines()]
        hit = [e for e in hit if e["stage"] == stage]
        if hit:
            return hit[-1]
    return {}


def _as_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).lower() in ("true", "1")).astype(bool)


def row(name: str, model: str, d: Path, conf: float) -> dict:
    import geopandas as gpd
    est = json.loads((d / "tables" / "estimate.json").read_text())
    m = est["detector_metrics"]
    raw = pd.read_csv(d / "interim" / "detections_raw.csv")
    g = gpd.read_file(d / "interim" / "detections.gpkg")
    s = pd.read_csv(d / "interim" / "sample_with_pred.csv")
    ci = est["ci95_difference_bootstrap"]
    kept = _as_bool(g.kept)
    return {
        "variant": name, "model": model, "conf": conf,
        "raw_detections": int((raw.score >= conf - 1e-9).sum()),
        "after_geometry": int(_as_bool(g.kept_geom).sum()) if "kept_geom" in g else int(kept.sum()),
        "after_verify": int(kept.sum()), "y_pred_total": int(s.y_pred.sum()),
        "estimate_difference": est["estimate_difference"], "ci95_low": ci[0], "ci95_high": ci[1],
        "ci_width": round(ci[1] - ci[0], 1),
        "recall_count_weighted": round(m["recall_count_weighted"], 4),
        "precision_count_weighted": round(m["precision_count_weighted"], 4),
        "cell_mae": round(m["cell_mae"], 4), "exact_cells_share": round(m["exact_cells_share"], 4),
        "same_model_as_labels": m["same_model_as_labels"],
        "osm_recall_A": json.loads((d / "tables" / "eval_vs_osm.json").read_text()).get("recall_vs_osm"),
        "estimate_mtime_after_labels": (d / "tables" / "estimate.json").stat().st_mtime >= LABELS.stat().st_mtime,
    }


def _md_table(df: pd.DataFrame) -> str:
    t = df.astype(object).where(df.notna(), "")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for _, r in t.iterrows()]
    return "\n".join(lines)


def dataset_audit() -> dict:
    """Confere de novo a exclusão das células auditadas e conta recortes com núcleo auditado na margem."""
    man = pd.read_csv(DATA / "manifest.csv")
    aud = pd.read_csv(LABELS)[["cell_id"]]
    s = pd.read_csv(MAIN / "sample_phase2a.csv").set_index("cell_id")
    inter = sorted(set(man.cell_id) & set(aud.cell_id))
    if inter:
        raise SystemExit(f"CÉLULAS AUDITADAS NO DATASET: {inter}")
    ax = s.loc[aud.cell_id, ["x0", "y0"]].to_numpy()
    near = 0
    for c in man.cell_id:
        x0, y0 = s.loc[c, ["x0", "y0"]]
        # o recorte (núcleo ± 25 m) toca o núcleo de uma célula auditada vizinha?
        near += bool((((abs(ax[:, 0] - x0) <= 250) & (abs(ax[:, 1] - y0) <= 250))).any())
    return {"audited_in_dataset": len(inter), "audited_cells": int(len(aud)), "tiles_with_audited_margin_masked": near,
            "by_stratum_split": man.groupby(["stratum", "split"]).size().unstack(fill_value=0)}


def report():
    md5 = hashlib.md5(LABELS.read_bytes()).hexdigest()
    rows = [row(n, "zero-shot (DOTA)", d, c) for n, d, c in ZERO_SHOT if (d / "tables" / "estimate.json").exists()
            and (d / "interim" / "detections.gpkg").exists()]
    rows += [row(n, "fine-tuned SP", EXP / n, c) for n, _, c in VARIANTS if (EXP / n / "tables" / "estimate.json").exists()]
    df = pd.DataFrame(rows)
    df.to_csv(EXP / "finetune_summary.csv", index=False)
    st = json.loads((DATA / "stats.json").read_text())
    au = dataset_audit()
    tr = json.loads((TRAIN_DIR / "summary.json").read_text()) if (TRAIN_DIR / "summary.json").exists() else {}
    res = pd.read_csv(TRAIN_DIR / "results.csv") if (TRAIN_DIR / "results.csv").exists() else pd.DataFrame()
    args = (TRAIN_DIR / "args.yaml").read_text() if (TRAIN_DIR / "args.yaml").exists() else ""
    zs = json.loads(ZS_VAL.read_text()) if ZS_VAL.exists() else {}
    man = pd.read_csv(DATA / "manifest.csv")
    main_cols = ["variant", "model", "conf", "raw_detections", "after_geometry", "after_verify", "y_pred_total",
                 "estimate_difference", "ci95_low", "ci95_high", "ci_width", "recall_count_weighted",
                 "precision_count_weighted", "cell_mae", "exact_cells_share", "same_model_as_labels"]
    met = ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]
    md = [
        "# Experimento: ajuste fino do YOLO11s-OBB em São Paulo",
        "",
        "Gerado por `make experiments-finetune` (`tools/exp_finetune.py`); a última seção (conclusões) vem de",
        "`tools/exp_finetune_conclusions.md`.",
        "",
        f"**Rótulos:** todas as estimativas das variantes ajustadas foram (re)calculadas com o "
        f"`data/labels/main/labels.csv` ATUAL (md5 `{md5}`, já com a adjudicação dos 6 casos). As linhas zero-shot "
        "são lidas de `outputs/tables/estimate.json` (run principal) e de `outputs/experiments/conf010` (experimento "
        "de confiança, se existir); a coluna `estimate_mtime_after_labels` do CSV diz se cada estimate.json é "
        "posterior à última mudança de labels.csv.",
        "",
        "## 1. Exclusão das células auditadas (viés do desenho)",
        "",
        f"- Células auditadas (fase 2b, `labels.csv`): **{au['audited_cells']}**. Células auditadas no treino ou na "
        f"validação: **{au['audited_in_dataset']}** (conferido de novo neste report; o build também faz `assert`).",
        f"- O recorte de 300 m de uma célula vizinha inclui 25 m da célula auditada; nesses "
        f"**{au['tiles_with_audited_margin_masked']}** recortes a parte do núcleo auditado foi pintada de cinza "
        "(114,114,114) e nenhum rótulo foi tirado dali. Assim o detector não viu nenhum pixel do núcleo das 154 células da 1ª rodada do sorteio. As 240 das rodadas 2 e 3 foram sorteadas fora do manifesto de treino, então nenhuma delas foi imagem de treino (a borda de 25 m de um recorte vizinho pode tocá-las).",
        "- O verificador recalibra os limiares nas positivas fracas do OSM (todas as candidatas, inclusive as das "
        "células auditadas, como no run principal) — isso não usa a auditoria. Mas as células do estrato A usadas "
        "no treino têm os polígonos OSM como rótulo: `osm_recall_A`/`eval_vs_osm` ficam **otimistas** para o modelo "
        "ajustado (vê-se o próprio treino). Só as métricas da auditoria são honestas.",
        "- Com detector novo `same_model_as_labels = false`: `n_tp` foi rotulado sobre as caixas do zero-shot, "
        "então só valem as métricas por contagem (recall/precision_count_weighted, cell_mae, exact_cells_share).",
        "- Células usadas: `data/finetune/manifest.csv` (cell_id, estrato, split, tipo, nº de rótulos). Lista completa "
        "no Apêndice.",
        "",
        "Imagens por estrato e split:",
        "",
        _md_table(au["by_stratum_split"].reset_index()),
        "",
        "## 2. Dataset (`data/finetune/`, `uv run python -m quadras.finetune build`)",
        "",
        f"- Imagens: **{st['images']}** (train {st['train']}, val {st['val']}; split 85/15 por célula, seed "
        f"{st['seed']}, estratificado por tipo). Recortes da fase 2a disponíveis fora da auditoria: "
        f"{st['phase2a_tiles_available_non_audited']}.",
        f"- Com quadra: {st['pos_images']}; fundo: {st['hard_bg_images']} com candidatas rejeitadas pelo verificador "
        f"(sem rótulo) + {st['easy_bg_images']} B/C sem detecção e sem OSM → {st['bg_frac']:.0%} das imagens.",
        f"- Rótulos: **{st['labels_osm']} OSM** (polígono → retângulo orientado mínimo; uma quadra perto da borda "
        f"conta em mais de um recorte) + **{st['labels_pseudo']} pseudo** (de {st['pseudo_detections_selected']} "
        f"detecções zero-shot com `verify_reason == linhas`, `line_score ≥ {st['pseudo_min_line']}`, fora do OSM e "
        "fora das células auditadas).",
        f"- Regiões ignoradas (pintadas de cinza, nem positivo nem negativo): {st['ambiguous_detections_ignored']} "
        "detecções aprovadas pelo verificador mas sem confiança para pseudo-rótulo, pontos OSM sem polígono (quadrado "
        f"de 40 m), quadras com < {st['min_inside']:.0%} dentro do recorte e os núcleos auditados. "
        f"Imagens com alguma máscara: {st['images_with_masks']}.",
        f"- Classes: os 15 nomes do DOTA, rótulos só na classe {st['class_id']} = `tennis court`. Assim todos os pesos "
        "(inclusive a última camada de classificação) são herdados e `detect.class_id` acha a classe pelo nome. "
        "As outras 14 classes não têm rótulo (são empurradas para fundo); o detect filtra só `tennis court`.",
        "",
        "## 3. Treino",
        "",
        f"- CPU, {tr.get('threads', THREADS)} threads (`OMP_NUM_THREADS`, `torch.set_num_threads`), workers 2; "
        f"imgsz {tr.get('imgsz', 1024)}, batch {tr.get('batch', 4)}, freeze {tr.get('freeze', 10)} (backbone), "
        "AdamW lr0 0,002, flips H/V, escala ±20 %, mosaic com close_mosaic 3, `time=3` h, patience 8.",
        "- Ponto de partida: `models/yolo11s-obb.pt`. Melhor época (mAP50-95 de validação) copiada para "
        "`models/yolo11s-obb-sp.pt`; run do ultralytics em `outputs/experiments/finetune/train/`.",
        f"- Tempo de parede: **{tr.get('wall_s', float('nan')) / 3600:.2f} h**, épocas: {tr.get('epochs_run')} "
        f"(melhor: {tr.get('best_epoch')}). Obs.: a máquina estava compartilhada com dois outros processos de "
        "inferência YOLO (carga ~20 em 8 núcleos), então cada época levou 30–60 min e o `time=3` cortou o número "
        "de épocas (o ultralytics recalcula `epochs` para caber no tempo).",
        "",
        "Validação (split de 57 imagens, rótulos OSM + pseudo, portanto ruidosos; conf 0,001 do `val`):",
        "",
    ]
    vt = []
    if zs:
        vt.append({"modelo": "zero-shot (mesmo split)", **{k.split("/")[1]: round(zs[k], 4) for k in met}})
    if len(res):
        res.columns = [c.strip() for c in res.columns]
        for _, r in res.iterrows():
            vt.append({"modelo": f"ajustado, época {int(r.epoch)}", **{k.split("/")[1]: round(r[k], 4) for k in met}})
    if vt:
        md += [_md_table(pd.DataFrame(vt)), ""]
    md += [
        "## 4. Pipeline com o modelo ajustado (mesma fase 2a, mesmo desenho congelado, mesmos rótulos)",
        "",
        "Detect uma vez com conf 0,05 (`configs/exp_finetune.yaml`); cada variante filtra `postprocess.min_score` "
        "(0,25 em `exp_finetune.yaml`, 0,10 em `exp_finetune_conf010.yaml`) e roda postprocess → verify → estimate.",
        "raw = detecções com score ≥ conf; after_geometry = centróide no núcleo + no município + área/aspecto; "
        "after_verify = aprovadas pelo verificador (= y_pred_total). recall/precision_count_weighted = Σmin(y,ŷ)/Σy e "
        "Σmin(y,ŷ)/Σŷ ponderadas pelo inverso da probabilidade de inclusão (nível de célula).",
        "",
        _md_table(df[main_cols]) if len(df) else "(sem resultados ainda)",
        "",
        _md_table(df[["variant", "osm_recall_A", "estimate_mtime_after_labels"]]) if len(df) else "",
        "",
        "## 5. Como reproduzir",
        "",
        "```bash",
        "make experiments-finetune                     # tudo; pula o treino se models/yolo11s-obb-sp.pt existir",
        "uv run python tools/exp_finetune.py all --retrain   # força re-treinar (~3 h de CPU)",
        "uv run python tools/exp_finetune.py estimate  # só re-estima (labels.csv mudou) e regenera este arquivo",
        "uv run python tools/exp_finetune.py report    # só regenera este arquivo e o CSV",
        "make finetune-data && make finetune-train     # só dataset / só treino",
        "uv run pytest -q",
        "```",
        "",
        "Censo com o modelo ajustado (não rodado aqui): `make census-finetune` (`configs/census_finetune.yaml`).",
        "",
    ]
    if CONCLUSIONS.exists():
        md += [CONCLUSIONS.read_text().strip(), ""]
    md += ["## Apêndice: células do dataset (data/finetune/manifest.csv)", ""]
    for sp in ("train", "val"):
        for k in ("pos", "hard_bg", "easy_bg"):
            ids = sorted(man[(man.split == sp) & (man.kind == k)].cell_id)
            md.append(f"**{sp} / {k} ({len(ids)})**: " + ", ".join(ids))
            md.append("")
    (EXP / "RESULTS_finetune.md").write_text("\n".join(md))
    if len(df):
        print(_md_table(df[main_cols]))
    print(f"-> {EXP / 'RESULTS_finetune.md'}, {EXP / 'finetune_summary.csv'} (labels md5 {md5})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        run_all("--retrain" in sys.argv)
    else:
        {"estimate": run_estimates, "report": report}[cmd]()
