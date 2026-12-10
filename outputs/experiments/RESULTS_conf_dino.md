# Experimentos: confiança do YOLO e re-pontuação DINOv2

Gerado por `make experiments-conf-dino` (`tools/exp_conf_dino.py`). Seções 1–3 são geradas;
a seção 4 (conclusões) vem de `tools/exp_conf_dino_conclusions.md`.

**Rótulos:** todas as estimativas abaixo foram (re)calculadas com o `data/labels/main/labels.csv` ATUAL (md5 `c974f1f74884caa04767811a6951e60c`), já com a adjudicação dos 6 casos após o re-rotulamento cego. Run principal (`outputs/tables/estimate.json`, lido só para referência): estimativa 1039.4, IC95 [859.3, 1246.5].

## 1. Como reproduzir

```bash
make experiments-conf-dino                       # tudo (detect só roda se faltar o detections_raw do conf005)
uv run python tools/exp_conf_dino.py estimate    # só re-estima (rótulos mudaram) e regenera este arquivo
uv run python tools/exp_conf_dino.py report      # só regenera este arquivo e o CSV
uv run python tools/embed_cv.py outputs/experiments/conf005_embed_only/interim/embed_reference.npz
uv run pytest -q
```

Cada variante = `configs/exp_<variante>.yaml` (`base: default.yaml`, `outputs: outputs/experiments/<variante>`,
`imagery.max_requests_per_sec: 2`, `postprocess.min_score: <conf>`; as de embedding ligam `verify.embed`).
Detecção: uma vez, `yolo11s-obb.pt`, conf 0,05, 4 threads. Etapas por variante: postprocess → verify → estimate,
com o MESMO desenho congelado (`design_phase2a.csv`) e os mesmos rótulos. Saída por variante em
`outputs/experiments/<variante>/` e tabela legível por máquina em `outputs/experiments/conf_dino_summary.csv`.

## 2. Tabela principal

raw = detecções com score ≥ conf; after_geometry = centróide no núcleo + no município + área/aspecto; y_pred_total = contadas na fase 2a (após guardas). recall/precision_count_weighted = Σmin(y,ŷ)/Σy e Σmin(y,ŷ)/Σŷ ponderadas pelo inverso da probabilidade de inclusão (limites superiores, nível de célula).

| variant | guards | raw_detections | after_geometry | verify_pass | embed_pass | y_pred_total | estimate_difference | ci95_low | ci95_high | ci_width | recall_count_weighted | precision_count_weighted | cell_mae | exact_cells_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conf005 | verify | 988 | 627 | 601 |  | 601 | 1092.5 | 898.4 | 1312.5 | 414.1 | 0.7136 | 0.819 | 0.1472 | 0.8756 |
| conf010 | verify | 900 | 597 | 572 |  | 572 | 1069.7 | 877.1 | 1283.8 | 406.7 | 0.6906 | 0.8258 | 0.1523 | 0.8756 |
| conf015 | verify | 847 | 573 | 549 |  | 549 | 1023.4 | 833.0 | 1234.2 | 401.2 | 0.6906 | 0.8316 | 0.1497 | 0.8782 |
| conf025 | verify | 782 | 543 | 524 |  | 524 | 1039.4 | 859.3 | 1246.5 | 387.2 | 0.6678 | 0.8733 | 0.1497 | 0.8832 |
| conf005_embed_only | embed | 988 | 627 | 601 | 591.0 | 591 | 1074.9 | 868.8 | 1304.3 | 435.5 | 0.6776 | 0.7946 | 0.1701 | 0.8731 |
| conf005_embed_and | verify+embed | 988 | 627 | 601 | 591.0 | 568 | 1062.0 | 865.7 | 1276.7 | 411.0 | 0.6776 | 0.8293 | 0.1548 | 0.8782 |
| conf010_embed_only | embed | 900 | 597 | 572 | 567.0 | 567 | 1062.5 | 866.5 | 1288.7 | 422.2 | 0.6607 | 0.8017 | 0.1726 | 0.8706 |
| conf010_embed_and | verify+embed | 900 | 597 | 572 | 567.0 | 544 | 1040.6 | 846.1 | 1255.0 | 408.9 | 0.6607 | 0.8318 | 0.1599 | 0.8756 |

## 3. Detalhes

### Motivos de rejeição do verificador (todas as candidatas pós-geometria)

- **conf005**: {'linhas': 582, 'poliesportiva?': 20, 'geometria+cor': 19, 'sem_geometria': 2, 'cor_estranha': 2, 'vegetacao?': 2}
- **conf010**: {'linhas': 555, 'poliesportiva?': 19, 'geometria+cor': 17, 'sem_geometria': 3, 'vegetacao?': 2, 'cor_estranha': 1}
- **conf015**: {'linhas': 532, 'geometria+cor': 17, 'poliesportiva?': 17, 'sem_geometria': 3, 'cor_estranha': 2, 'vegetacao?': 2}
- **conf025**: {'linhas': 507, 'geometria+cor': 17, 'poliesportiva?': 13, 'sem_geometria': 2, 'cor_estranha': 2, 'vegetacao?': 2}
- **conf005_embed_only**: {'linhas': 582, 'poliesportiva?': 20, 'geometria+cor': 19, 'sem_geometria': 2, 'cor_estranha': 2, 'vegetacao?': 2}
- **conf005_embed_and**: {'linhas': 582, 'poliesportiva?': 20, 'geometria+cor': 19, 'sem_geometria': 2, 'cor_estranha': 2, 'vegetacao?': 2}
- **conf010_embed_only**: {'linhas': 555, 'poliesportiva?': 19, 'geometria+cor': 17, 'sem_geometria': 3, 'vegetacao?': 2, 'cor_estranha': 1}
- **conf010_embed_and**: {'linhas': 555, 'poliesportiva?': 19, 'geometria+cor': 17, 'sem_geometria': 3, 'vegetacao?': 2, 'cor_estranha': 1}

### Embedding (DINOv2-small)

- **conf005_embed_only**: {"threshold": 0.0186, "n_pos": 339, "n_neg": 615, "neg_parts": {"random": 600, "candidates": 15}, "auc_pos_vs_neg": 0.9935, "auc_pos_vs_random": 0.9989, "pos_kept_share": 0.9676, "verify_and_embed": {"verify=True,embed=True": 568, "verify=True,embed=False": 33, "verify=False,embed=True": 23, "verify=False,embed=False": 3}, "s_per_crop": 0.4605, "crops_computed": 1}
- **conf005_embed_and**: {"threshold": 0.0186, "n_pos": 339, "n_neg": 615, "neg_parts": {"random": 600, "candidates": 15}, "auc_pos_vs_neg": 0.9935, "auc_pos_vs_random": 0.9989, "pos_kept_share": 0.9676, "verify_and_embed": {"verify=True,embed=True": 568, "verify=True,embed=False": 33, "verify=False,embed=True": 23, "verify=False,embed=False": 3}}
- **conf010_embed_only**: {"threshold": 0.0158, "n_pos": 331, "n_neg": 614, "neg_parts": {"random": 600, "candidates": 14}, "auc_pos_vs_neg": 0.9942, "auc_pos_vs_random": 0.9987, "pos_kept_share": 0.9698, "verify_and_embed": {"verify=True,embed=True": 544, "verify=True,embed=False": 28, "verify=False,embed=True": 23, "verify=False,embed=False": 2}}
- **conf010_embed_and**: {"threshold": 0.0158, "n_pos": 331, "n_neg": 614, "neg_parts": {"random": 600, "candidates": 14}, "auc_pos_vs_neg": 0.9942, "auc_pos_vs_random": 0.9987, "pos_kept_share": 0.9698, "verify_and_embed": {"verify=True,embed=True": 544, "verify=True,embed=False": 28, "verify=False,embed=True": 23, "verify=False,embed=False": 2}}

### Outras colunas

| variant | detector_raw_expanded | estimate_expansion | ci95_analytic_low | ci95_analytic_high | cell_bias_mean | osm_recall_A | same_model_as_labels |
|---|---|---|---|---|---|---|---|
| conf005 | 960.6 | 1025.0 | 909.0 | 1276.1 | 0.0457 | 0.643 | False |
| conf010 | 901.9 | 1025.0 | 888.6 | 1250.8 | 0.0609 | 0.628 | False |
| conf015 | 849.6 | 1025.0 | 845.4 | 1201.4 | 0.0635 | 0.617 | False |
| conf025 | 798.2 | 1025.0 | 869.5 | 1209.4 | 0.0838 | 0.596 | True |
| conf005_embed_only | 923.9 | 1025.0 | 886.8 | 1262.9 | 0.0533 | 0.643 | False |
| conf005_embed_and | 874.5 | 1025.0 | 882.4 | 1241.6 | 0.0685 | 0.643 | False |
| conf010_embed_only | 882.1 | 1025.0 | 876.4 | 1248.6 | 0.066 | 0.628 | False |
| conf010_embed_and | 829.8 | 1025.0 | 862.6 | 1218.7 | 0.0787 | 0.628 | False |

### Comparação de configurações do embedding só com rótulos fracos (OSM)

`tools/embed_cv.py` sobre as candidatas do conf005 (positivas OSM fora da auditoria vs recortes aleatórios + rejeitadas duras; AUC fora da dobra, dobras por célula; pass_other = fração das candidatas fora da referência que passam no limiar de 97% das positivas).

```
pos=339 rej=15 low=8 random=600 candidatas fora da ref=273 (auditadas=143)
cls   knn    k= 5 low=n  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.711  pass_other=0.879
cls   knn    k= 5 low=y  AUC(pos|rnd+rej)=0.994  AUC(pos|rej)=0.802  pass_other=0.901
cls   knn    k=15 low=n  AUC(pos|rnd+rej)=0.991  AUC(pos|rej)=0.668  pass_other=0.923
cls   knn    k=15 low=y  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.744  pass_other=0.919
cls   logreg k= - low=n  AUC(pos|rnd+rej)=0.989  AUC(pos|rej)=0.598  pass_other=0.912
cls   logreg k= - low=y  AUC(pos|rnd+rej)=0.990  AUC(pos|rej)=0.626  pass_other=0.916
mean  knn    k= 5 low=n  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.714  pass_other=0.949
mean  knn    k= 5 low=y  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.765  pass_other=0.941
mean  knn    k=15 low=n  AUC(pos|rnd+rej)=0.991  AUC(pos|rej)=0.685  pass_other=0.952
mean  knn    k=15 low=y  AUC(pos|rnd+rej)=0.991  AUC(pos|rej)=0.724  pass_other=0.952
mean  logreg k= - low=n  AUC(pos|rnd+rej)=0.990  AUC(pos|rej)=0.642  pass_other=0.938
mean  logreg k= - low=y  AUC(pos|rnd+rej)=0.990  AUC(pos|rej)=0.654  pass_other=0.934
both  knn    k= 5 low=n  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.714  pass_other=0.894
both  knn    k= 5 low=y  AUC(pos|rnd+rej)=0.993  AUC(pos|rej)=0.796  pass_other=0.919
both  knn    k=15 low=n  AUC(pos|rnd+rej)=0.991  AUC(pos|rej)=0.677  pass_other=0.923
both  knn    k=15 low=y  AUC(pos|rnd+rej)=0.992  AUC(pos|rej)=0.742  pass_other=0.923
both  logreg k= - low=n  AUC(pos|rnd+rej)=0.990  AUC(pos|rej)=0.625  pass_other=0.930
both  logreg k= - low=y  AUC(pos|rnd+rej)=0.990  AUC(pos|rej)=0.648  pass_other=0.930
```

## 4. Conclusões

1. **Baixar o limiar troca precisão por pouca revocação.** De 0,25 para 0,05, a revocação ponderada por contagem sobe de 0,67 para 0,71 e a precisão cai de 0,87 para 0,82. O erro médio por célula quase não muda (0,150 contra 0,147). A YOLO zero-shot não chega a *propor* boa parte das quadras perdidas.
2. **O IC não estreita.** A largura fica entre 387 e 436 em todas as variantes, e a menor é a da rodada principal (0,25). A incerteza vem sobretudo da correção nas células sem detecção do estrato B.
3. **As estimativas são compatíveis entre si.** Vão de 1.023 a 1.093, todas dentro do IC umas das outras. Com o desenho congelado, a diferença entre elas é ruído amostral da correção.
4. **O DINOv2 não acrescenta ao verificador geométrico.** Contra recortes aleatórios, separa quadras quase perfeitamente (AUC ≈ 0,99). Contra as candidatas difíceis (poliesportivas, quadras apagadas), que são o que um guarda precisa barrar, cai para AUC 0,60–0,80. Sozinho, tem precisão menor que o verificador de linhas e cor (0,79–0,80 contra 0,82–0,85 no mesmo limiar). Combinado ("and"), perde acertos sem ganho de precisão.
5. **Recomendação:** manter o principal (zero-shot, 0,25, guardas de geometria e cor). Para ganhar revocação, é preciso um detector treinado em quadras de São Paulo (ajuste fino, REPORT seção 8). O DINO ficou implementado como guarda opcional (`verify.embed`), desligado por padrão.
