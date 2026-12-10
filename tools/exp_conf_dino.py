"""Experimentos: confiança do YOLO baixa + re-pontuação DINOv2 (opcional). Um comando:

  make experiments-conf-dino            # = uv run python tools/exp_conf_dino.py all

Subcomandos:
  all        detect (só se faltar) -> postprocess -> verify -> estimate em todas as variantes -> report
  estimate   só re-roda `estimate` em todas as variantes (ex.: depois de mudar labels.csv) -> report
  report     escreve outputs/experiments/RESULTS_conf_dino.md e conf_dino_summary.csv

O detector roda UMA vez com conf 0,05 (outputs/experiments/conf005). Cada variante copia esse
detections_raw.csv e filtra o score no postprocess (`postprocess.min_score` do config).
Entradas da fase 2a/2b são copiadas de outputs/interim/ (somente leitura). Nada é escrito fora
de outputs/experiments/ (exceto o cache de recortes data/zoom e de embeddings data/embed).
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
CONCLUSIONS = Path("tools/exp_conf_dino_conclusions.md")
DETECT_FROM = "conf005"
# (variante, conf, guardas)
VARIANTS = [
    ("conf005", 0.05, "verify"),
    ("conf010", 0.10, "verify"),
    ("conf015", 0.15, "verify"),
    ("conf025", 0.25, "verify"),
    ("conf005_embed_only", 0.05, "embed"),
    ("conf005_embed_and", 0.05, "verify+embed"),
    ("conf010_embed_only", 0.10, "embed"),
    ("conf010_embed_and", 0.10, "verify+embed"),
]
ENV = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}


def cli(name: str, step: str):
    cfg = f"configs/exp_{name}.yaml"
    print(f"== {name}: {step}", flush=True)
    subprocess.run([sys.executable, "-m", "quadras.cli", "--config", cfg, step], check=True, env=ENV)


def prepare(name: str):
    d = EXP / name / "interim"
    d.mkdir(parents=True, exist_ok=True)
    for f in INPUTS:
        shutil.copy2(MAIN / f, d / f)
    if name != DETECT_FROM:
        shutil.copy2(EXP / DETECT_FROM / "interim" / "detections_raw.csv", d / "detections_raw.csv")


def run_all():
    prepare(DETECT_FROM)
    if not (EXP / DETECT_FROM / "interim" / "detections_raw.csv").exists():
        cli(DETECT_FROM, "detect")
    for name, _, _ in VARIANTS:
        prepare(name)
        for step in ("postprocess", "verify", "estimate"):
            cli(name, step)
    report()


def run_estimates():
    for name, _, _ in VARIANTS:
        prepare(name)                 # recopia a amostra auditada atual (pode ter crescido)
        cli(name, "estimate")
    report()


# ---------------------------------------------------------------- relatório
def _events(exp: Path, step: str, stage: str) -> list[dict]:
    """Eventos `stage` do log mais recente da etapa."""
    logs = sorted((exp / "logs").glob(f"{step}_*.jsonl"))
    for p in reversed(logs):
        ev = [json.loads(x) for x in p.read_text().splitlines()]
        hit = [e for e in ev if e["stage"] == stage]
        if hit:
            return hit
    return []


def _last(exp, step, stage) -> dict:
    ev = _events(exp, step, stage)
    return ev[-1] if ev else {}


def row(name: str, conf: float, guards: str) -> dict:
    e = EXP / name
    est = json.loads((e / "tables" / "estimate.json").read_text())
    m = est["detector_metrics"]
    pp = _last(e, "postprocess", "postprocess")
    ms = _last(e, "postprocess", "min_score")
    vf = _last(e, "verify", "verify")
    ed = _last(e, "verify", "embed_decision")
    s = pd.read_csv(e / "interim" / "sample_with_pred.csv")
    ci = est["ci95_difference_bootstrap"]
    out = {
        "variant": name, "conf": conf, "guards": guards,
        "raw_detections": ms.get("kept", pp.get("raw")), "after_geometry": pp.get("kept"),
        "verify_pass": vf.get("passed"), "embed_pass": ed.get("embed_pass"), "y_pred_total": int(s.y_pred.sum()),
        "detector_raw_expanded": est["detector_raw_expanded"],
        "estimate_difference": est["estimate_difference"], "ci95_low": ci[0], "ci95_high": ci[1],
        "ci_width": round(ci[1] - ci[0], 1),
        "ci95_analytic_low": est["ci95_difference_analytic"][0], "ci95_analytic_high": est["ci95_difference_analytic"][1],
        "estimate_expansion": est["estimate_expansion"],
        "recall_count_weighted": round(m["recall_count_weighted"], 4),
        "precision_count_weighted": round(m["precision_count_weighted"], 4),
        "cell_mae": round(m["cell_mae"], 4), "cell_bias_mean": round(m["cell_bias_mean"], 4),
        "exact_cells_share": round(m["exact_cells_share"], 4), "same_model_as_labels": m["same_model_as_labels"],
        "osm_recall_A": json.loads((e / "tables" / "eval_vs_osm.json").read_text()).get("recall_vs_osm"),
    }
    out["verify_reasons"] = {k[len("reason_"):]: v for k, v in vf.items() if k.startswith("reason_")}
    if ed:
        cal = json.loads((e / "tables" / "embed_calibration.json").read_text())
        vfe = pd.read_csv(e / "interim" / "verify_features.csv")
        out["embed"] = {"threshold": round(cal["threshold"], 4), "n_pos": cal["n_pos"], "n_neg": cal["n_neg"],
                        "neg_parts": cal["negatives"], "auc_pos_vs_neg": round(cal["oof_auc_pos_vs_neg"], 4),
                        "auc_pos_vs_random": round(cal["oof_auc_pos_vs_random"], 4),
                        "pos_kept_share": round(cal["pos_kept_share"], 4),
                        "verify_and_embed": {f"verify={a},embed={b}": int(((vfe.verify_pass == a) & (vfe.embed_pass == b)).sum())
                                             for a in (True, False) for b in (True, False)}}
        prog = _events(e, "verify", "embed_progress")
        if prog:
            out["embed"]["s_per_crop"] = prog[-1]["s_per_crop"]
            out["embed"]["crops_computed"] = prog[-1]["of"]
    return out


def _md_table(df: pd.DataFrame) -> str:
    t = df.astype(object).where(df.notna(), "")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for _, r in t.iterrows()]
    return "\n".join(lines)


def report():
    rows = [row(*v) for v in VARIANTS if (EXP / v[0] / "tables" / "estimate.json").exists()]
    df = pd.DataFrame(rows)
    flat = df.drop(columns=[c for c in ("verify_reasons", "embed") if c in df])
    flat.to_csv(EXP / "conf_dino_summary.csv", index=False)
    md5 = hashlib.md5(LABELS.read_bytes()).hexdigest()
    main_est = json.loads(Path("outputs/tables/estimate.json").read_text())
    cv = ""
    npz = EXP / "conf005_embed_only" / "interim" / "embed_reference.npz"
    if npz.exists():
        cv = subprocess.run([sys.executable, "tools/embed_cv.py", str(npz)], capture_output=True, text=True,
                            env=ENV).stdout
    main_cols = ["variant", "guards", "raw_detections", "after_geometry", "verify_pass", "embed_pass", "y_pred_total",
                 "estimate_difference", "ci95_low", "ci95_high", "ci_width", "recall_count_weighted",
                 "precision_count_weighted", "cell_mae", "exact_cells_share"]
    md = [
        "# Experimentos: confiança do YOLO e re-pontuação DINOv2",
        "",
        "Gerado por `make experiments-conf-dino` (`tools/exp_conf_dino.py`). Seções 1–3 são geradas;",
        "a seção 4 (conclusões) vem de `tools/exp_conf_dino_conclusions.md`.",
        "",
        f"**Rótulos:** todas as estimativas abaixo foram (re)calculadas com o `data/labels/main/labels.csv` "
        f"ATUAL (md5 `{md5}`), já com a adjudicação dos 6 casos após o re-rotulamento cego. "
        f"Run principal (`outputs/tables/estimate.json`, lido só para referência): "
        f"estimativa {main_est['estimate_difference']}, IC95 {main_est['ci95_difference_bootstrap']}.",
        "",
        "## 1. Como reproduzir",
        "",
        "```bash",
        "make experiments-conf-dino                       # tudo (detect só roda se faltar o detections_raw do conf005)",
        "uv run python tools/exp_conf_dino.py estimate    # só re-estima (rótulos mudaram) e regenera este arquivo",
        "uv run python tools/exp_conf_dino.py report      # só regenera este arquivo e o CSV",
        "uv run python tools/embed_cv.py outputs/experiments/conf005_embed_only/interim/embed_reference.npz",
        "uv run pytest -q",
        "```",
        "",
        "Cada variante = `configs/exp_<variante>.yaml` (`base: default.yaml`, `outputs: outputs/experiments/<variante>`,",
        "`imagery.max_requests_per_sec: 2`, `postprocess.min_score: <conf>`; as de embedding ligam `verify.embed`).",
        "Detecção: uma vez, `yolo11s-obb.pt`, conf 0,05, 4 threads. Etapas por variante: postprocess → verify → estimate,",
        "com o MESMO desenho congelado (`design_phase2a.csv`) e os mesmos rótulos. Saída por variante em",
        "`outputs/experiments/<variante>/` e tabela legível por máquina em `outputs/experiments/conf_dino_summary.csv`.",
        "",
        "## 2. Tabela principal",
        "",
        "raw = detecções com score ≥ conf; after_geometry = centróide no núcleo + no município + área/aspecto; "
        "y_pred_total = contadas na fase 2a (após guardas). recall/precision_count_weighted = Σmin(y,ŷ)/Σy e "
        "Σmin(y,ŷ)/Σŷ ponderadas pelo inverso da probabilidade de inclusão (limites superiores, nível de célula).",
        "",
        _md_table(df[main_cols]),
        "",
        "## 3. Detalhes",
        "",
        "### Motivos de rejeição do verificador (todas as candidatas pós-geometria)",
        "",
    ]
    for r in rows:
        md.append(f"- **{r['variant']}**: {r['verify_reasons']}")
    md += ["", "### Embedding (DINOv2-small)", ""]
    for r in rows:
        if "embed" in r:
            md.append(f"- **{r['variant']}**: {json.dumps(r['embed'], ensure_ascii=False)}")
    md += ["", "### Outras colunas", "", _md_table(flat[["variant", "detector_raw_expanded", "estimate_expansion",
                                                           "ci95_analytic_low", "ci95_analytic_high", "cell_bias_mean",
                                                           "osm_recall_A", "same_model_as_labels"]]), ""]
    if cv:
        md += ["### Comparação de configurações do embedding só com rótulos fracos (OSM)", "",
               "`tools/embed_cv.py` sobre as candidatas do conf005 (positivas OSM fora da auditoria vs recortes "
               "aleatórios + rejeitadas duras; AUC fora da dobra, dobras por célula; pass_other = fração das "
               "candidatas fora da referência que passam no limiar de 97% das positivas).", "", "```", cv.strip(), "```", ""]
    if CONCLUSIONS.exists():
        md += [CONCLUSIONS.read_text().strip(), ""]
    (EXP / "RESULTS_conf_dino.md").write_text("\n".join(md))
    print(_md_table(df[main_cols]))
    print(f"-> {EXP / 'RESULTS_conf_dino.md'}, {EXP / 'conf_dino_summary.csv'} (labels md5 {md5})")


if __name__ == "__main__":
    {"all": run_all, "estimate": run_estimates, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "all"]()
