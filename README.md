# Trabalho de IA - NSFW ASCII Art Classification

> 📄 **Este projeto deu origem a um artigo publicado no WebMedia 2026:** [Arte ou Abuso? Uma Abordagem Comparativa para Classificação de ASCII Art NSFW na Steam](https://sol.sbc.org.br/index.php/webmedia/article/view/46082). O código do artigo, com validação cruzada e testes de significância, está na branch [`webmedia26`](../../tree/webmedia26). Esta branch (`main`) contém o trabalho original da disciplina de IA.

Este repositório contém o pipeline completo de benchmark para classificar arte baseada em texto (ASCII Art) nas categorias NSFW (Not Safe For Work) ou SFW (Safe For Work). O projeto avalia e compara abordagens de Machine Learning clássico, arquiteturas de Deep Learning de Visão Computacional 2D e Transformers de Texto.

---

### 📂 Estrutura do Repositório

```text
├── data/                      # Dados base em formato .csv
├── prepare_data/              # Scripts de pipeline e tratamento dos dados (geração de splits, imagens e textos)
├── finetunings/               # Pipelines de treinamento e ajuste fino das redes
│   ├── data_augs.py           # Engine centralizada de augmentations
│   ├── ResNet/                # Pipeline de visão para ResNet50 e MobileNetV3 Large
│   ├── YOLO/                  # Pipeline de classificação utilizando a arquitetura YOLO
│   └── LongFormer/            # Pipeline de NLP baseado no Longformer-base-4096
├── MLP_BoVW/                  # Notebook da abordagem clássica (Bag of Visual Words + MLP)
├── Zero-Shot_LLM/             # Scripts de avaliação Zero-Shot utilizando modelos Qwen2.5 (Text e VLM)
├── reports/                   # Relatórios com os resultados e métricas sintetizadas do projeto
├── set_global_seed.py         # Script raiz para garantia de reprodutibilidade determinística
└── environment.yml            # Arquivo de configuração do ambiente virtual Conda
```


### 🛠️ Como Rodar

#### 1. Instale o Ambiente Virtual
Para configurar todas as dependências do projeto com suporte a aceleração por hardware (CUDA), baixe o arquivo `environment.yml` presente na raiz do repositório e execute:

```
# Cria o ambiente virtual Conda
conda env create -f environment.yml

# Ative o ambiente criado
conda activate ascii
```

#### 2. Execute o Pipeline Completo
O repositório possui um orquestrador em shell script que gerencia de forma automatizada o pipeline de ponta a ponta — desde a preparação dos dados até o treinamento e avaliação sequencial das arquiteturas.

Para disparar todos os experimentos configurados de uma vez, basta executar:

```
chmod +x run_full_pipeline.sh # da acesso ao .sh
./run_full_pipeline.sh
```

### [Download dos modelos treinados e dos dados originais](https://drive.google.com/drive/folders/1bcZPS_DbrDhuhUAi6OMl-m46PUQ5E_UB?usp=drive_link)



