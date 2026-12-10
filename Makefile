CONFIG ?= configs/default.yaml
RUN = uv run python -m quadras.cli --config $(CONFIG)

.PHONY: setup weights osm grid sample download detect postprocess verify audit estimate report explorer census census-finetune estimate_census finetune-pack experiments-finetune-gpu census-finetune-gpu census-conf005 reestimate summary reproduce \
        phase1 phase2 all pilot test finetune-data finetune-train experiments-finetune experiments-conf-dino
setup:       ; uv sync
weights:     ## baixa os pesos YOLO OBB (DOTA) para models/
	mkdir -p models && cd models && uv run python -c "from ultralytics import YOLO; YOLO('yolo11s-obb.pt')"
osm:         ; $(RUN) osm          # 1  OSM (Overpass) + limite municipal (IBGE)
grid:        ; $(RUN) grid         # 2  células 250 m + estratos A/B/C
sample:      ; $(RUN) sample       # 2  fase 2a: células que recebem imagem
download:    ; $(RUN) download     # 3  ortofotos GeoSampa (cache + retomada)
detect:      ; $(RUN) detect       # 5  YOLO OBB zero-shot
postprocess: ; $(RUN) postprocess  # 6  metros, centróide na célula, filtros, avaliação vs OSM
verify:      ; $(RUN) verify       # 6b recorte ampliado: gradiente/planta das linhas + paleta de cor
audit:       ; $(RUN) audit        # 7  fase 2b: mosaicos + planilha de rótulos
estimate:    ; $(RUN) estimate     # 8  estimadores + IC (exige rótulos preenchidos)
explorer:    ; $(RUN) explorer     # 10 HTML interativo: pipeline + três etapas com exemplos
report:      ; $(RUN) report       # 9  mapa + figuras
phase1: osm grid sample download detect postprocess verify audit   ## até gerar a planilha de auditoria
phase2: estimate report explorer                                      ## depois de preencher os rótulos
all: setup weights phase1 phase2                                      ## ponta a ponta (rótulos já em data/labels/)
census:      ## censo: YOLO zero-shot nas 25.142 células + correção pela auditoria (~8 h em CPU)
	$(MAKE) grid sample download detect postprocess verify estimate_census report CONFIG=configs/census.yaml
census-finetune: ## censo com a YOLO ajustada (exige models/yolo11s-obb-sp.pt e o censo zero-shot)
	$(MAKE) grid sample download detect postprocess verify estimate_census report CONFIG=configs/census_finetune.yaml
estimate_census: ; $(RUN) estimate_census
pilot:       ; $(MAKE) phase1 CONFIG=configs/pilot.yaml
test:        ; uv run pytest -q

# Experimento de ajuste fino (células auditadas ficam FORA do treino/validação; ver src/quadras/finetune.py)
finetune-data:  ; uv run python -m quadras.finetune build
finetune-train: ; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m quadras.finetune train --hours 3 --threads 4 --workers 2
# Um comando: dataset -> treino (pulados se models/yolo11s-obb-sp.pt existir; tools/exp_finetune.py all --retrain força)
# -> detect (conf 0,05) -> postprocess/verify/estimate nas variantes 0,25 e 0,10 -> RESULTS_finetune.md +
# finetune_summary.csv. Só re-estimar (rótulos mudaram): uv run python tools/exp_finetune.py estimate
experiments-finetune: ; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python tools/exp_finetune.py all

# Experimento: YOLO conf 0,05/0,10/0,15/0,25 + re-pontuação DINOv2 opcional (verify.embed). Detect roda uma vez
# (conf 0,05) e cada variante filtra o score no postprocess. Escreve outputs/experiments/RESULTS_conf_dino.md
# e conf_dino_summary.csv. Só re-estimar (rótulos mudaram): uv run python tools/exp_conf_dino.py estimate
experiments-conf-dino: ; OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python tools/exp_conf_dino.py all

# Ajuste fino em GPU (Google Colab): empacota o dataset, treina no notebook, avalia aqui
finetune-pack: ; uv run python tools/pack_colab.py          ## dist/finetune_dataset.zip -> notebooks/finetune_colab.ipynb
experiments-finetune-gpu:  ## avalia models/yolo11s-obb-sp-gpu.pt na amostra principal (mesmos rótulos da principal)
	mkdir -p outputs/experiments/finetune_gpu/interim
	cp outputs/interim/cells.gpkg outputs/interim/sample_phase2a.csv outputs/interim/sample_phase2b.csv outputs/experiments/finetune_gpu/interim/
	$(MAKE) detect postprocess verify estimate CONFIG=configs/exp_finetune_gpu.yaml
census-finetune-gpu:       ## censo com a YOLO ajustada em GPU
	$(MAKE) grid sample download detect postprocess verify estimate_census report CONFIG=configs/census_finetune_gpu.yaml

# Censo zero-shot com limiar 0,05 (sem detectar de novo: copia a detecção do censo)
census-conf005:
	mkdir -p outputs/census_conf005/interim
	cp outputs/census/interim/cells.gpkg outputs/census/interim/sample_phase2a.csv outputs/census/interim/detections_raw.csv outputs/census_conf005/interim/
	$(MAKE) postprocess verify estimate_census report CONFIG=configs/census_conf005.yaml

# Re-estima todas as rodadas com os rótulos atuais (segundos/minutos; não detecta de novo)
reestimate:
	$(MAKE) estimate
	uv run python tools/exp_conf_dino.py estimate
	uv run python tools/exp_finetune.py estimate
	for c in census census_conf005 census_finetune census_finetune_gpu; do \
	  if [ -f outputs/$$c/interim/sample_with_pred.csv ]; then $(MAKE) estimate_census CONFIG=configs/$$c.yaml; fi; done
	if [ -f outputs/experiments/finetune_gpu/interim/sample_with_pred.csv ]; then $(MAKE) estimate CONFIG=configs/exp_finetune_gpu.yaml; fi
	$(MAKE) summary

summary: ; uv run python tools/summary.py      ## outputs/SUMMARY.md + outputs/tables/summary_runs.csv

# TUDO, do zero, com um comando (~18-20 h em CPU). Cada etapa é retomável (cache de tiles, checkpoint).
# O ajuste em GPU (Colab) entra se models/yolo11s-obb-sp-gpu.pt existir.
reproduce:
	$(MAKE) all
	$(MAKE) experiments-conf-dino
	$(MAKE) experiments-finetune
	$(MAKE) census
	$(MAKE) census-conf005
	$(MAKE) census-finetune
	if [ -f models/yolo11s-obb-sp-gpu.pt ]; then $(MAKE) experiments-finetune-gpu census-finetune-gpu; fi
	$(MAKE) summary

