# Experimento: ajuste fino do YOLO11s-OBB em São Paulo

Gerado por `make experiments-finetune` (`tools/exp_finetune.py`); a última seção (conclusões) vem de
`tools/exp_finetune_conclusions.md`.

**Rótulos:** todas as estimativas das variantes ajustadas foram (re)calculadas com o `data/labels/main/labels.csv` ATUAL (md5 `c974f1f74884caa04767811a6951e60c`, já com a adjudicação dos 6 casos). As linhas zero-shot são lidas de `outputs/tables/estimate.json` (run principal) e de `outputs/experiments/conf010` (experimento de confiança, se existir); a coluna `estimate_mtime_after_labels` do CSV diz se cada estimate.json é posterior à última mudança de labels.csv.

## 1. Exclusão das células auditadas (viés do desenho)

- Células auditadas (fase 2b, `labels.csv`): **394**. Células auditadas no treino ou na validação: **0** (conferido de novo neste report; o build também faz `assert`).
- O recorte de 300 m de uma célula vizinha inclui 25 m da célula auditada; nesses **111** recortes a parte do núcleo auditado foi pintada de cinza (114,114,114) e nenhum rótulo foi tirado dali. Assim o detector não viu nenhum pixel do núcleo das 154 células da 1ª rodada do sorteio. As 240 das rodadas 2 e 3 foram sorteadas fora do manifesto de treino, então nenhuma delas foi imagem de treino (a borda de 25 m de um recorte vizinho pode tocá-las).
- O verificador recalibra os limiares nas positivas fracas do OSM (todas as candidatas, inclusive as das células auditadas, como no run principal) — isso não usa a auditoria. Mas as células do estrato A usadas no treino têm os polígonos OSM como rótulo: `osm_recall_A`/`eval_vs_osm` ficam **otimistas** para o modelo ajustado (vê-se o próprio treino). Só as métricas da auditoria são honestas.
- Com detector novo `same_model_as_labels = false`: `n_tp` foi rotulado sobre as caixas do zero-shot, então só valem as métricas por contagem (recall/precision_count_weighted, cell_mae, exact_cells_share).
- Células usadas: `data/finetune/manifest.csv` (cell_id, estrato, split, tipo, nº de rótulos). Lista completa no Apêndice.

Imagens por estrato e split:

| stratum | train | val |
|---|---|---|
| A | 229 | 40 |
| B | 60 | 12 |
| C | 29 | 5 |

## 2. Dataset (`data/finetune/`, `uv run python -m quadras.finetune build`)

- Imagens: **375** (train 318, val 57; split 85/15 por célula, seed 20261205, estratificado por tipo). Recortes da fase 2a disponíveis fora da auditoria: 3180.
- Com quadra: 300; fundo: 4 com candidatas rejeitadas pelo verificador (sem rótulo) + 71 B/C sem detecção e sem OSM → 20% das imagens.
- Rótulos: **682 OSM** (polígono → retângulo orientado mínimo; uma quadra perto da borda conta em mais de um recorte) + **33 pseudo** (de 29 detecções zero-shot com `verify_reason == linhas`, `line_score ≥ 0.6`, fora do OSM e fora das células auditadas).
- Regiões ignoradas (pintadas de cinza, nem positivo nem negativo): 36 detecções aprovadas pelo verificador mas sem confiança para pseudo-rótulo, pontos OSM sem polígono (quadrado de 40 m), quadras com < 70% dentro do recorte e os núcleos auditados. Imagens com alguma máscara: 121.
- Classes: os 15 nomes do DOTA, rótulos só na classe 4 = `tennis court`. Assim todos os pesos (inclusive a última camada de classificação) são herdados e `detect.class_id` acha a classe pelo nome. As outras 14 classes não têm rótulo (são empurradas para fundo); o detect filtra só `tennis court`.

## 3. Treino

- CPU, 4 threads (`OMP_NUM_THREADS`, `torch.set_num_threads`), workers 2; imgsz 1024, batch 4, freeze 10 (backbone), AdamW lr0 0,002, flips H/V, escala ±20 %, mosaic com close_mosaic 3, `time=3` h, patience 8.
- Ponto de partida: `models/yolo11s-obb.pt`. Melhor época (mAP50-95 de validação) copiada para `models/yolo11s-obb-sp.pt`; run do ultralytics em `outputs/experiments/finetune/train/`.
- Tempo de parede: **2.67 h**, épocas: 5 (melhor: 5). Obs.: a máquina estava compartilhada com dois outros processos de inferência YOLO (carga ~20 em 8 núcleos), então cada época levou 30–60 min e o `time=3` cortou o número de épocas (o ultralytics recalcula `epochs` para caber no tempo).

Validação (split de 57 imagens, rótulos OSM + pseudo, portanto ruidosos; conf 0,001 do `val`):

| modelo | precision(B) | recall(B) | mAP50(B) | mAP50-95(B) |
|---|---|---|---|---|
| zero-shot (mesmo split) | 0.612 | 0.3925 | 0.2861 | 0.113 |
| ajustado, época 1 | 0.5314 | 0.4206 | 0.3066 | 0.1053 |
| ajustado, época 2 | 0.6299 | 0.5409 | 0.4289 | 0.148 |
| ajustado, época 3 | 0.6225 | 0.4766 | 0.3874 | 0.1426 |
| ajustado, época 4 | 0.634 | 0.5019 | 0.3896 | 0.1359 |
| ajustado, época 5 | 0.6807 | 0.5179 | 0.4099 | 0.1602 |

## 4. Pipeline com o modelo ajustado (mesma fase 2a, mesmo desenho congelado, mesmos rótulos)

Detect uma vez com conf 0,05 (`configs/exp_finetune.yaml`); cada variante filtra `postprocess.min_score` (0,25 em `exp_finetune.yaml`, 0,10 em `exp_finetune_conf010.yaml`) e roda postprocess → verify → estimate.
raw = detecções com score ≥ conf; after_geometry = centróide no núcleo + no município + área/aspecto; after_verify = aprovadas pelo verificador (= y_pred_total). recall/precision_count_weighted = Σmin(y,ŷ)/Σy e Σmin(y,ŷ)/Σŷ ponderadas pelo inverso da probabilidade de inclusão (nível de célula).

| variant | model | conf | raw_detections | after_geometry | after_verify | y_pred_total | estimate_difference | ci95_low | ci95_high | ci_width | recall_count_weighted | precision_count_weighted | cell_mae | exact_cells_share | same_model_as_labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zeroshot (run principal) | zero-shot (DOTA) | 0.25 | 782 | 543 | 524 | 524 | 1039.4 | 859.3 | 1246.5 | 387.2 | 0.6678 | 0.8733 | 0.1497 | 0.8832 | True |
| zeroshot_conf010 (experimento conf) | zero-shot (DOTA) | 0.1 | 900 | 597 | 572 | 572 | 1069.7 | 877.1 | 1283.8 | 406.7 | 0.6906 | 0.8258 | 0.1523 | 0.8756 | False |
| finetune | fine-tuned SP | 0.25 | 1339 | 767 | 703 | 703 | 990.6 | 356.5 | 1465.3 | 1108.8 | 0.7768 | 0.5347 | 0.1878 | 0.8655 | False |
| finetune_conf010 | fine-tuned SP | 0.1 | 2284 | 1183 | 1066 | 1066 | 900.7 | -44.8 | 1672.4 | 1717.2 | 0.8307 | 0.2943 | 0.3401 | 0.7741 | False |

| variant | osm_recall_A | estimate_mtime_after_labels |
|---|---|---|
| zeroshot (run principal) | 0.596 | True |
| zeroshot_conf010 (experimento conf) | 0.628 | True |
| finetune | 0.611 | True |
| finetune_conf010 | 0.662 | True |

## 5. Como reproduzir

```bash
make experiments-finetune                     # tudo; pula o treino se models/yolo11s-obb-sp.pt existir
uv run python tools/exp_finetune.py all --retrain   # força re-treinar (~3 h de CPU)
uv run python tools/exp_finetune.py estimate  # só re-estima (labels.csv mudou) e regenera este arquivo
uv run python tools/exp_finetune.py report    # só regenera este arquivo e o CSV
make finetune-data && make finetune-train     # só dataset / só treino
uv run pytest -q
```

Censo com o modelo ajustado (não rodado aqui): `make census-finetune` (`configs/census_finetune.yaml`).

## 6. Conclusões

1. **O ajuste acha mais quadras.** No limiar 0,25, a revocação ponderada por contagem sobe de 0,67 para 0,78, e o mAP50 de validação de 0,29 para 0,41.
2. **Mas inventa muito mais.** A precisão cai de 0,87 para 0,53 e o erro médio por célula sobe de 0,15 para 0,19.
3. **O IC fica quase três vezes mais largo** (1.109 contra 387). Uma caixa falsa numa célula sem detecção de B ou C entra na correção com peso de cerca de 26 ou 250.
4. **A estimativa continua compatível** (991 contra 1.039), como esperado: a auditoria corrige o viés de qualquer detector.
5. **Decisão: não adotar.** O modelo principal continua o zero-shot. Por isso o censo com o modelo ajustado (`make census-finetune`) não foi rodado.
6. **Limite do experimento.** Foram só 5 épocas em CPU, com rótulos fracos do OSM. Isso não mostra que ajuste fino não funciona, só que esta versão curta não serve. Um treino mais longo em GPU (`notebooks/finetune_colab.ipynb`) é o próximo passo.

## Apêndice: células do dataset (data/finetune/manifest.csv)

**train / pos (255)**: 316000_7389500, 316250_7389000, 316250_7389250, 316250_7407000, 316500_7389250, 316500_7407000, 316500_7407250, 317000_7407750, 319000_7407500, 320250_7395750, 320500_7386500, 320750_7383500, 321000_7383000, 322000_7392500, 322000_7396750, 322250_7390000, 322500_7393750, 322500_7397750, 322500_7404000, 322750_7387250, 322750_7404000, 323000_7380750, 323000_7385000, 323000_7386500, 323000_7386750, 323000_7396750, 323000_7397500, 323250_7380750, 323250_7381000, 323250_7385250, 323250_7386250, 323250_7386500, 323250_7386750, 323250_7387250, 323500_7381750, 323500_7384750, 323500_7386000, 323500_7386250, 323500_7386500, 323500_7397750, 323750_7387750, 323750_7392250, 323750_7410750, 324000_7400250, 324250_7394250, 324250_7394500, 324250_7394750, 324250_7396750, 324250_7397000, 324500_7383000, 324500_7388500, 324500_7394250, 324500_7394500, 324500_7394750, 324500_7395000, 324500_7396750, 324500_7397000, 324750_7385750, 324750_7390250, 324750_7390500, 324750_7393250, 325000_7380250, 325000_7391750, 325000_7394000, 325000_7394500, 325250_7382750, 325250_7391750, 325500_7378000, 325500_7379250, 325500_7385250, 325750_7388250, 325750_7388750, 325750_7389000, 325750_7390000, 325750_7398250, 326000_7376250, 326000_7385250, 326000_7388500, 326000_7388750, 326250_7369500, 326500_7354750, 326500_7391000, 326750_7381000, 326750_7386750, 326750_7388000, 326750_7390250, 327000_7391250, 327000_7401750, 327250_7391250, 327250_7396750, 327500_7390750, 327500_7391000, 327500_7391250, 327500_7396750, 327750_7383500, 327750_7384000, 327750_7384750, 327750_7391250, 327750_7395500, 328000_7383750, 328000_7384000, 328000_7396000, 328250_7382250, 328250_7383750, 328250_7384000, 328250_7384250, 328250_7391500, 328500_7382500, 328500_7397000, 328500_7397750, 328750_7385000, 328750_7386500, 328750_7392500, 328750_7392750, 328750_7398000, 329000_7384500, 329000_7396500, 329000_7397000, 329250_7385750, 329250_7386000, 329250_7389250, 329250_7389500, 329250_7391750, 329250_7393250, 329500_7383500, 329500_7386000, 329750_7383750, 329750_7385000, 329750_7390500, 329750_7392500, 330000_7389250, 330000_7398000, 330000_7398750, 330250_7389250, 330500_7387750, 330500_7389000, 330500_7389250, 330500_7395750, 330750_7388000, 330750_7389250, 330750_7391250, 331000_7388000, 331000_7388250, 331000_7388500, 331000_7391000, 331000_7391250, 331000_7393500, 331250_7388500, 331250_7389000, 331250_7390500, 331250_7391000, 331250_7391250, 331250_7394250, 331250_7394500, 331500_7389500, 331500_7389750, 331500_7394250, 331500_7399000, 331500_7400250, 331750_7400250, 332000_7389250, 332000_7398750, 332250_7386000, 332250_7390750, 332500_7389500, 332500_7400000, 332750_7389500, 332750_7391500, 332750_7392000, 332750_7399750, 332750_7400000, 332750_7400500, 333000_7389250, 333000_7391500, 333000_7398250, 333000_7403250, 333250_7397750, 333250_7398000, 333250_7398250, 333250_7401500, 333500_7383250, 333500_7385000, 333500_7392250, 333500_7392500, 333500_7400500, 333500_7401250, 333500_7401500, 333750_7392750, 333750_7395250, 333750_7397500, 333750_7397750, 333750_7401500, 333750_7402000, 333750_7402250, 333750_7404750, 334250_7397000, 334250_7398250, 334250_7400500, 334500_7386250, 334500_7397500, 334750_7386500, 334750_7397500, 334750_7399250, 334750_7402000, 335000_7400750, 335500_7389000, 335750_7389500, 336000_7390500, 336000_7391250, 336000_7392000, 336250_7383250, 336250_7391500, 336500_7391500, 336500_7398000, 336750_7394500, 337000_7392000, 337000_7394500, 337250_7393000, 337250_7394250, 337500_7402000, 337500_7408250, 337750_7404750, 338000_7393000, 338000_7395250, 338250_7385750, 338250_7393000, 338250_7395000, 338250_7395250, 338500_7393000, 338750_7389500, 339500_7390500, 339500_7392750, 339500_7393000, 339500_7394750, 339750_7393250, 340000_7395250, 340000_7398500, 340000_7402000, 340250_7397250, 340750_7393750, 340750_7394250, 340750_7398000, 341000_7394750, 341000_7397500, 341000_7398000, 341250_7393500, 341250_7397500, 341250_7397750, 342250_7394500, 345500_7395750, 346000_7401250, 349250_7396250, 349500_7391000, 349500_7391250, 352500_7393000

**train / hard_bg (3)**: 320500_7395500, 327250_7372250, 330750_7390000

**train / easy_bg (60)**: 314250_7410750, 316250_7390000, 317000_7408750, 317750_7407250, 319000_7381750, 320750_7382250, 320750_7403500, 321000_7395250, 321500_7390000, 321750_7350500, 323000_7366750, 323750_7387000, 323750_7410500, 324000_7383750, 324250_7365500, 324250_7387750, 324500_7387500, 325500_7382500, 325750_7372000, 326000_7363000, 326000_7369750, 326250_7370250, 327500_7369250, 327500_7370750, 328000_7382750, 328500_7358000, 328750_7365500, 328750_7373500, 329000_7389750, 329500_7354250, 329500_7395500, 329750_7395500, 330750_7388250, 331000_7356000, 331500_7371750, 332500_7355250, 332750_7362000, 333500_7387000, 333500_7388750, 333500_7395000, 333500_7402000, 335250_7391750, 335250_7401750, 336750_7404500, 337250_7408250, 338500_7393750, 339750_7406000, 341500_7393750, 341500_7394750, 342750_7396000, 343500_7398750, 344500_7388750, 346750_7399500, 347750_7395000, 349250_7386000, 352750_7388500, 353500_7394750, 356000_7400250, 356750_7393250, 358500_7390750

**val / pos (45)**: 317250_7380250, 321500_7391750, 321750_7390250, 322250_7390250, 323000_7387500, 323500_7385750, 324000_7407000, 324250_7396500, 324500_7395250, 324500_7396500, 324750_7379750, 325000_7391500, 325000_7393250, 325500_7393500, 325750_7387500, 326750_7391500, 326750_7401750, 327000_7382500, 327250_7396000, 327750_7390250, 328250_7395750, 328500_7386750, 328750_7382000, 328750_7385250, 328750_7396000, 328750_7397500, 329500_7392500, 329750_7384750, 330000_7389000, 330750_7393000, 330750_7396250, 331250_7387750, 331750_7389750, 332000_7392500, 333000_7401000, 333250_7401250, 333750_7392250, 334500_7399250, 335750_7401250, 336250_7390500, 337250_7385750, 337250_7396500, 337750_7391750, 338000_7390750, 338000_7391000

**val / hard_bg (1)**: 335250_7401250

**val / easy_bg (11)**: 321250_7389250, 321500_7383500, 323500_7406250, 324750_7354250, 325750_7346750, 327000_7366500, 330000_7385500, 337000_7408000, 342500_7394750, 342750_7392000, 346500_7401750
