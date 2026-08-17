# NSFW ASCII Art Detection

Pipeline completo de benchmark para classificar arte baseada em texto (ASCII Art) como **NSFW** (Not Safe For Work) ou **SFW** (Safe For Work). O projeto avalia e compara arquiteturas de Deep Learning de Visão Computacional 2D, um Transformer de texto e baselines Zero-Shot com LLM/VLM — todos medidos pelo mesmo motor de métricas, de modo que os resultados são diretamente comparáveis.

---

### 📂 Estrutura do Repositório

```text
├── data/                      # Dados base em .csv + datasets materializados (gerados, não versionados)
├── prepare_data/              # Geração de splits, exportação de textos e renderização das imagens
├── finetunings/               # Pipelines de treinamento e ajuste fino das redes
│   ├── utils.py               # Motor único de métricas (comparabilidade entre modelos)
│   ├── data_augs.py           # Engine centralizada de augmentations
│   ├── ResNet/                # Pipeline de visão para ResNet50 e MobileNetV3-Large
│   ├── YOLO/                  # Pipeline de classificação com a arquitetura YOLO
│   └── LongFormer/            # Pipeline de NLP baseado no Longformer-base-4096
├── Zero-Shot_LLM/             # Avaliação Zero-Shot com modelos Qwen2.5 (texto e VLM)
├── reports/                   # Métricas sintetizadas e análise estatística
├── test_kfold.py              # Estatística e testes de significância sobre a validação cruzada
├── run_full_pipeline.sh       # Orquestrador do split único (70/20/10)
├── run_cv_pipeline.sh         # Orquestrador da validação cruzada 10-fold
├── set_global_seed.py         # Semente global para reprodutibilidade determinística
└── environment.yml            # Configuração do ambiente Conda
```

---

### 🛠️ Como Rodar

#### 1. Instale o Ambiente Virtual

Para configurar todas as dependências com suporte a aceleração por hardware (CUDA):

```bash
# Cria o ambiente virtual Conda (o environment.yml já o nomeia como "venv")
conda env create -f environment.yml

# Ative o ambiente criado
conda activate venv
```

> O ambiente usado pelos dois orquestradores (`run_full_pipeline.sh` e `run_cv_pipeline.sh`) é o **`venv`**.

#### 2. Execute o Pipeline

Os orquestradores em shell gerenciam o pipeline de ponta a ponta — da preparação dos dados ao treinamento e avaliação sequencial das arquiteturas.

**Split único (70/20/10):**

```bash
chmod +x run_full_pipeline.sh
./run_full_pipeline.sh                    # todos os modelos (padrão)
./run_full_pipeline.sh resnet             # só ResNet50
./run_full_pipeline.sh mobilenet longformer yolo  # tudo, exceto ResNet50
./run_full_pipeline.sh --skip-prep yolo   # sem regerar os dados
./run_full_pipeline.sh --help
```

**Validação cruzada 10-fold estratificada:**

```bash
chmod +x run_cv_pipeline.sh
./run_cv_pipeline.sh                      # todos os modelos (padrão)
./run_cv_pipeline.sh resnet               # só ResNet50
./run_cv_pipeline.sh mobilenet longformer yolo    # tudo, exceto ResNet50
./run_cv_pipeline.sh --skip-prep yolo     # sem rematerializar os folds
./run_cv_pipeline.sh --n-folds 5          # número de folds diferente
./run_cv_pipeline.sh --help
```

Os modelos aceitos por ambos são `resnet` (só ResNet50), `mobilenet` (só MobileNetV3-Large), `yolo` e `longformer` — independentes entre si (para rodar ResNet50 e MobileNet juntos, passe as duas chaves: `resnet mobilenet`). Sem argumentos, **todos** são executados. A falha de um modelo não interrompe os demais.

#### 3. Analise os Resultados da Validação Cruzada

Ao final, `run_cv_pipeline.sh` já dispara a análise estatística. Para rodá-la manualmente a qualquer momento:

```bash
python3 test_kfold.py                     # métrica padrão: f1_macro
python3 test_kfold.py --metric accuracy
python3 test_kfold.py --all-metrics --latex
python3 test_kfold.py --from-runs         # reconstrói os agregados varrendo finetunings/
```

O script reporta duas coisas:

1. **Por modelo**: média, desvio padrão amostral (ddof=1) e intervalo de confiança de 95%.
2. **Entre modelos**: **t-test pareado** aplicado a cada par, fold a fold. Com *m* modelos são *m(m-1)/2* pares, todos calculados automaticamente. Os p-valores recebem correção de Holm-Bonferroni (coluna `p ajustado`), que é a que define o veredito.

`--corrigido` troca o teste pela variante de **Nadeau & Bengio (2003)**, mais conservadora, que infla a variância para compensar a sobreposição dos conjuntos de treino entre folds.

Saídas em `reports/kfold_statistical_analysis.json`, com uma cópia dentro da pasta de cada varredura de runs.

---

### [Download dos modelos treinados e dos dados originais](https://drive.google.com/drive/folders/1bcZPS_DbrDhuhUAi6OMl-m46PUQ5E_UB?usp=drive_link)
