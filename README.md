# Quantas quadras de tênis descobertas existem em São Paulo?

> CloudWalk × IMPA Tech · Desafio 2

**Cerca de 1.030 quadras, com intervalo de confiança de 95% entre 884 e 1.213** (município de São Paulo, ortofoto de 2020).

| | Quadras |
|---|---:|
| **Estimativa final** (detector no município inteiro + auditoria manual) | **1.031** · IC 95% [884, 1.213] |
| A mesma conta usando só uma amostra de 3.334 células | 1.039 · IC 95% [859, 1.246] |
| O que o detector sozinho contou | 808 |
| O que está mapeado no OpenStreetMap | 663 |

O enunciado pede o "número exato", mas nenhuma foto aérea permite isso: há sombras, árvores e casos de fronteira.
Por isso a resposta é uma estimativa com a incerteza declarada, um mapa de cada quadra encontrada e a medida de quanto o
método erra.

**Neste documento:** [a ideia](#a-ideia) · [o que rodar](#o-que-rodar) · [conferir o resultado](#1-conferir-o-resultado-poucos-minutos) ·
[testar o pipeline](#2-testar-o-pipeline-num-pedaço-da-cidade) · [refazer tudo](#3-refazer-a-rodada-principal) ·
[censo](#4-passar-o-detector-na-cidade-inteira) · [experimentos](#5-experimentos) · [a amostra](#a-amostra-auditada) ·
[a conta](#como-o-número-é-calculado) · [limitações](#quanto-confiar-no-número)

## O que está na entrega

| Item pedido no desafio | Onde está |
|---|---|
| Código e configurações | `src/`, `configs/`, `tools/`, `tests/`, `Makefile` |
| Checkpoints | [`models/yolo11s-obb.pt`](models) (usado no resultado, pré-treinado no DOTA) e `models/yolo11s-obb-sp.pt` (ajuste fino, testado e não adotado) |
| Documentação técnica | este README e [`REPORT.md`](REPORT.md) |
| Gráficos | `outputs/figures/`, `outputs/census/figures/`, curvas de treino em `outputs/experiments/finetune/train/` |
| Logs | `outputs/logs/` e `outputs/*/logs/` (um por etapa); saída completa de execuções em [`outputs/evidence/`](outputs/evidence) |
| Mapa e explorador | `outputs/census/maps/quadras.html`, `outputs/explorer/index.html` |

Relatório técnico: [`REPORT.md`](REPORT.md). Regras de contagem: [`docs/definicoes.md`](docs/definicoes.md).

## A ideia

Olhar as 25.142 células da cidade à mão não é viável, e confiar só num detector automático dá um número errado sem aviso.
A solução combina os dois:

1. **Um detector propõe.** Uma rede neural (YOLO11s-OBB, já treinada em imagens aéreas) marca retângulos que parecem quadras.
2. **Filtros descartam.** Tamanho e proporção precisam fazer sentido, e um recorte ampliado precisa ter as linhas de uma quadra de tênis.
3. **Uma auditoria corrige.** 394 células sorteadas são conferidas uma a uma. A diferença entre o que existe e o que o detector contou, medida ali, é somada de volta no total, e é daí que sai o intervalo de confiança.

O passo 3 é o centro do trabalho. O detector sozinho conta 808 e erra para os dois lados: inventa algumas quadras e,
principalmente, deixa de ver cerca de um terço delas.

| Quadra aprovada, com a planta oficial por cima | As linhas que o filtro enxerga | Poliesportiva, que não conta |
|---|---|---|
| ![Quadra de tênis com a planta oficial sobreposta](docs/img/quadra_planta.jpg) | ![Mapa das linhas pintadas](docs/img/quadra_linhas.jpg) | ![Quadra poliesportiva](docs/img/poliesportiva.jpg) |

**O que conta como quadra:** descoberta (sem telhado nem balão), com marcação de tênis visível, dentro do município, na
data da foto. Um clube com 6 quadras conta 6. Poliesportivas, beach tennis, padel e quadras abandonadas não contam.

## O que rodar

Requisitos: Linux, [`uv`](https://docs.astral.sh/uv/) e `make`. Não precisa de GPU. Todos os comandos são rodados na
raiz do repositório.

| Quero... | Comandos | Internet | Tempo em CPU | Disco |
|---|---|---|---|---|
| [conferir o número](#1-conferir-o-resultado-poucos-minutos) | `make setup test estimate` | só para instalar | minutos | ambiente Python |
| [ver o pipeline funcionando](#2-testar-o-pipeline-num-pedaço-da-cidade) | `make weights pilot` | sim | poucos minutos | pouco |
| [refazer a rodada principal](#3-refazer-a-rodada-principal) | `make all` | sim | ~1 h 15 | ~5 GB |
| [refazer o censo](#4-passar-o-detector-na-cidade-inteira) | `make census` | sim | 5 a 8 h | vários GB |
| [refazer absolutamente tudo](#5-experimentos) | `make reproduce` | sim | a maior parte de um dia | ~12 GB |

Os resultados e os rótulos já estão no repositório, então o primeiro caminho não precisa baixar nenhuma imagem.

## 1. Conferir o resultado (poucos minutos)

| Comando | Por que rodar | O que faz | O que esperar |
|---|---|---|---|
| `make setup` | primeira vez | instala as bibliotecas nas versões fixadas em `uv.lock` (o PyTorch é o maior download) | termina sem erro |
| `make test` | saber se o código está íntegro | testa o estimador, o sorteio, a geometria e o verificador em dados sintéticos | todos os testes passam |
| `make estimate` | conferir a estimativa pela amostra | lê a contagem do detector e os rótulos, aplica o estimador e faz 2.000 reamostragens | `estimate_difference=1039.4` |
| `make estimate_census CONFIG=configs/census.yaml` | conferir o número principal | a mesma conta, com o detector conhecido nas 25.142 células | `1030.9`, IC [883.7, 1212.9] |
| `make summary` | comparar todas as rodadas | junta os resultados já salvos numa tabela | `outputs/SUMMARY.md` |

Para ver as quadras no mapa, abra no navegador `outputs/census/maps/quadras.html`. Para ver o pipeline etapa por etapa,
com os exemplos descartados e o motivo, abra `outputs/explorer/index.html`.

## 2. Testar o pipeline num pedaço da cidade

```bash
make weights pilot
```

- **Por que:** ver todas as etapas rodando em poucos minutos, antes de gastar horas na cidade inteira.
- **O que faz:** baixa os pesos do detector e roda, num retângulo de Pinheiros e Morumbi, tudo até gerar a planilha de auditoria.
- **O que esperar:** saídas em `outputs/pilot/`. Os mosaicos para rotular ficam em `data/labels/pilot/`. A estimativa não sai, porque depende de alguém rotular.

## 3. Refazer a rodada principal

```bash
make all
```

É a soma das etapas abaixo, na ordem. Cada uma é um comando que pode ser rodado sozinho, grava um log em `outputs/logs/`
e usa a saída da anterior.

```mermaid
flowchart LR
  OSM[osm<br>663 quadras] --> G[grid<br>25.142 células]
  G --> S[sample<br>3.334 células]
  S --> I[download<br>ortofotos]
  I --> D[detect<br>YOLO11s-OBB]
  D --> P[postprocess<br>geometria]
  P --> V[verify<br>linhas e cor]
  V --> A[audit<br>394 células]
  A --> E[estimate<br>total e IC 95%]
```

| Comando | Por que essa etapa existe | O que faz | Saída |
|---|---|---|---|
| `make setup weights` | preparar o ambiente | instala as bibliotecas e baixa a rede já treinada | `models/` |
| `make osm` | saber onde já se conhece quadra | busca as quadras do OpenStreetMap e o limite do município | `data/raw/` |
| `make grid` | transformar a cidade numa população que se possa sortear | corta o município em células de 250 m e separa em três grupos: com quadra no OSM (A), perto de uma (B) e o resto (C) | `outputs/interim/cells.gpkg` |
| `make sample` | não precisar baixar a cidade inteira | pega todas as células A e sorteia 1.500 de B e 1.500 de C | `outputs/interim/sample_phase2a.csv` |
| `make download` | ter o que olhar | baixa a ortofoto de cada célula, com 25 m de borda para não cortar quadras | `data/tiles/` |
| `make detect` | achar candidatas | roda o YOLO11s-OBB, que devolve retângulos girados | `outputs/interim/detections_raw.csv` |
| `make postprocess` | tirar o que não tem tamanho de quadra e não contar duas vezes | converte para metros, filtra área e proporção, e conta a quadra só na célula do seu centro | `detections.gpkg` |
| `make verify` | tirar o que tem o tamanho certo mas não é quadra de tênis | amplia o recorte a 12 cm por pixel e procura a planta oficial, o círculo central e a cor | `sample_with_pred.csv` |
| `make audit` | medir quanto o detector erra | monta a lista de células a conferir, os mosaicos e a planilha | `data/labels/main/` |
| `make estimate` | chegar ao número | corrige a contagem pelo erro medido e calcula o intervalo | `outputs/tables/estimate.json` |
| `make report explorer` | enxergar o resultado | gera o mapa, as figuras e o explorador | `outputs/maps/`, `outputs/explorer/` |

A planilha de rótulos já vem preenchida, então `make all` vai até o fim sem intervenção. Para auditar de novo, preencha
em `data/labels/main/labels.csv` as colunas `n_tp` (caixas do detector que são quadras) e `n_missed` (quadras que ele não
viu) e rode `make estimate`.

Se o processo for interrompido, rode de novo: o download e a detecção continuam de onde pararam. O OSM usado está salvo
em `data/raw/`, então o resultado não muda quando o mapa online muda. Uma execução limpa reproduziu a estimativa com
diferença de uma quadra (uma caixa no limite do verificador).

## 4. Passar o detector na cidade inteira

```bash
make census
```

- **Por que:** a rodada principal olha 3.334 das 25.142 células. O censo olha todas, produz o mapa completo e tira a incerteza que vinha do sorteio das imagens.
- **O que faz:** repete as etapas de imagem, detecção e filtros em todas as células e corrige o total com a mesma auditoria.
- **O que esperar:** `outputs/census/`, com 808 quadras contadas pelo detector e estimativa de 1.031.

Antes de rodar o censo, a amostra previa 798 detecções. Ele contou 808.

## 5. Experimentos

Cada um responde a uma dúvida sobre o método. Nenhum entra no número final.

| Comando | Pergunta | O que faz | Resposta |
|---|---|---|---|
| `make experiments-conf-dino` | Aceitar caixas menos confiantes acha mais quadras? Comparar com imagens de quadra (DINOv2) filtra melhor? | testa quatro limiares e o filtro por embeddings | [pouco ganho](outputs/experiments/RESULTS_conf_dino.md) |
| `make census-conf005` | E na cidade inteira, com limiar 0,05? | reaproveita a detecção do censo e filtra de novo (precisa do `make census`) | 1.131 [972, 1.306] |
| `make experiments-finetune` | Treinar o detector com quadras de São Paulo melhora? | monta o conjunto de treino, treina 5 épocas e avalia | [não](outputs/experiments/RESULTS_finetune.md): acha mais, mas inventa demais |
| `make census-finetune` | O mesmo, na cidade inteira | censo com o modelo ajustado | não foi rodado, porque o modelo foi rejeitado |
| `make reproduce` | tudo de uma vez | rodada principal, experimentos e censos, em sequência | todas as saídas |
| `make reestimate` | mudei um rótulo e já rodei o pipeline aqui | recalcula todas as rodadas sem detectar de novo (usa arquivos que o `make all` gera e que não vão para o Git) | tabelas atualizadas |

| Tentativa (mesma amostra, mesmos rótulos) | Revocação | Precisão | IC 95% | Decisão |
|---|---:|---:|---|---|
| Confiança 0,25 | 0,67 | 0,87 | [859, 1.246] | **adotada** |
| Confiança 0,05 | 0,71 | 0,82 | [898, 1.313] | ganha pouco e perde precisão |
| Confiança 0,05 + DINOv2 | 0,68 | 0,83 | [866, 1.277] | não supera o filtro de linhas |
| Ajuste fino do YOLO (5 épocas em CPU) | 0,78 | 0,53 | [357, 1.465] | acha mais, mas inventa demais |

No censo, o limiar 0,05 leva a estimativa a 1.131. Boa parte da diferença vem de caixas em regiões onde a auditoria quase
não tem amostra, por isso o resultado principal continua o de 0,25 (REPORT, seção 8.3).

**Ajuste fino em GPU (opcional, sem resultado neste trabalho):** depois de `make all`, rode
`make finetune-data finetune-pack`, suba `dist/finetune_dataset.zip` para a raiz do Google Drive, rode
[`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) com GPU, copie os pesos para
`models/yolo11s-obb-sp-gpu.pt` e rode `make experiments-finetune-gpu`.

## A amostra auditada

É uma única amostra de **394 células**, listada em
[`data/labels/main/audit_sample.csv`](data/labels/main/audit_sample.csv). Dentro de cada estrato, as células com detecção e
sem detecção são sorteadas separadamente, ao acaso.

| Estrato | Com detecção: auditadas / total | Sem detecção: auditadas / total |
|---|---:|---:|
| A | 30 / 181 | 30 / 153 |
| B | 30 / 47 | 225 / 1.453 |
| C | 4 / 4 | 75 / 1.496 |

O sorteio foi feito em três rodadas (154, 90 e 150 células, coluna `rodada`). A primeira tem até 30 células por grupo. As
outras duas acrescentaram células sem detecção, que são as de maior peso, **depois de ver que o intervalo estava largo**.
Todas foram sorteadas ao acaso entre as ainda não auditadas e nenhuma foi trocada ou descartada. As sementes estão em
`configs/default.yaml`. Como a decisão de ampliar veio depois de ver o resultado, a alocação é adaptativa (REPORT, seções
4 e 7).

## Como o número é calculado

| Estrato | Critério | Células | Detector | Correção da auditoria | Estimativa |
|---|---|---:|---:|---:|---:|
| A | tem quadra no OSM | 334 | 446 | +133 | 579 |
| B | sem quadra, mas a até 1 km de uma | 5.945 | 263 | +148 | 411 |
| C | o resto | 18.863 | 99 | −58 | 41 |
| **Total** | | **25.142** | **808** | **+223** | **1.031** |

Para cada célula auditada, anota-se `y` (quadras que existem) e compara-se com `ŷ` (quadras que o detector contou). Em
cada grupo (estrato e com/sem detecção), a média de `y − ŷ` é multiplicada pelo número de células do grupo:

```
total = Σ ŷ  (todas as células)  +  Σ grupos [ nº de células × média de (y − ŷ) na auditoria ]
```

Esse é o **estimador por diferença**. Ele continua válido mesmo com um detector ruim: um detector pior apenas deixa o
intervalo mais largo. O intervalo vem de um bootstrap com 2.000 reamostragens.

![Distribuição bootstrap das estimativas do censo](docs/img/bootstrap_censo.png)

**Detector, medido na auditoria do censo:** precisão 0,85 (das quadras que ele aponta, quantas são reais) e revocação 0,67
(das quadras reais, quantas ele encontra).

## Quanto confiar no número

- **Os rótulos da auditoria foram feitos por um assistente de IA (Claude) e ainda não têm conferência humana.** Numa segunda rotulagem cega de 30 células, os totais foram 31 e 24 quadras; as divergências eram quadras poliesportivas e foram decididas pela definição.
- **O intervalo mede o erro do sorteio, não o de rotulagem.**
- **Quadras escondidas sob árvores ficam de fora.** Nem o detector nem a auditoria as veem, então o número tende a ser um piso para elas.
- **Quadras raras pesam muito.** No estrato C, as 75 células sem detecção conferidas não tinham quadra; se houver alguma entre as demais, o intervalo não a reflete bem.
- **A resposta vale para 2020.**

## Onde está cada coisa

| Caminho | Conteúdo |
|---|---|
| `src/quadras/` | código do pipeline, um módulo por etapa (`cli.py` liga os comandos) |
| `configs/` | um YAML por rodada; os demais herdam de `default.yaml` |
| `tools/` | experimentos, tabela-resumo e utilitários |
| `tests/` | testes do estimador, do sorteio, da geometria e do verificador |
| `data/raw/` | OSM e limite municipal |
| `data/labels/main/` | `audit_sample.csv` (quais células) e `labels.csv` (o que há em cada uma) |
| `outputs/tables/estimate.json` | estimativa pela amostra, intervalos e métricas |
| `outputs/census/tables/estimate.json` | estimativa pelo município inteiro |
| `outputs/census/maps/` | mapa e GeoJSON de todas as detecções |
| `outputs/explorer/index.html` | explorador do pipeline |

Região, tamanho das células, detector, limiares e tamanho da auditoria mudam em `configs/`, sem mexer no código.

## Problemas comuns

- **Erro 502 em `make weights`:** o download vem das releases do GitHub e às vezes falha. Rode de novo.
- **Overpass indisponível:** só acontece se `data/raw/osm_tennis_overpass.json` for apagado.
- **`recortes ausentes`:** o download foi interrompido. Rode `make download` de novo.

## Créditos

Imagens: ortofotos GeoSampa, Prefeitura de São Paulo. Dados vetoriais: © colaboradores do OpenStreetMap.
Detector: Ultralytics YOLO11 (AGPL-3.0), pesos pré-treinados no conjunto DOTA.
