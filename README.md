# NSFW ASCII Art Classification

> 📄 **Código do artigo publicado no WebMedia 2026:** [Arte ou Abuso? Uma Abordagem Comparativa para Classificação de ASCII Art NSFW na Steam](https://sol.sbc.org.br/index.php/webmedia/article/view/46082). Esta branch (`webmedia26`) estende o trabalho original da disciplina de IA, disponível na branch [`main`](../../tree/main).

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
├── run.sh                     # Orquestrador único: split único ou validação cruzada, seleção de modelos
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

> O ambiente usado por `run.sh` é o **`venv`**.

#### 2. Execute o Pipeline

Um único script orquestra tudo — preparação dos dados, split único ou validação cruzada, e treino/avaliação das arquiteturas escolhidas.

```bash
chmod +x run.sh
./run.sh                                    # menu interativo (pergunta modo e modelos)
./run.sh cv                                 # validação cruzada, todos os modelos
./run.sh cv mobilenet longformer yolo       # validação cruzada, tudo exceto ResNet50
./run.sh split resnet                       # split único (70/20/10), só ResNet50
./run.sh --skip-prep cv yolo                # sem regerar os dados/folds
./run.sh --n-folds 5 cv                     # k diferente (só em modo cv)
./run.sh --foreground cv longformer         # roda preso ao terminal, sem desacoplar
./run.sh --help
```

Os modelos aceitos são `resnet` (só ResNet50), `mobilenet` (só MobileNetV3-Large), `yolo` e `longformer` — independentes entre si, mesmo os dois primeiros vivendo no mesmo `finetunings/ResNet/main.py` (para rodar ResNet50 e MobileNet juntos, passe as duas chaves: `resnet mobilenet`). Sem modelos explícitos, **todos** são executados. A falha de um modelo não interrompe os demais.

Por padrão o treino roda **desacoplado** da sessão atual (`setsid`, sem nada gravado em disco): se o terminal, o SSH ou o tmux caírem, o treino continua rodando. Use `--foreground` para acompanhar ao vivo, presa ao terminal; sem isso, acompanhe inspecionando `finetunings/*/runs/` diretamente (quantos folds cada modelo já completou) ou rode `test_kfold.py --from-runs` a qualquer momento para reconstruir os agregados a partir do que já estiver em disco.

#### 3. Analise os Resultados da Validação Cruzada

Ao final de `./run.sh cv`, a análise estatística já roda automaticamente. Para rodá-la manualmente a qualquer momento:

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

---

### 📚 Como Citar

```bibtex
@inproceedings{lage2026arte,
  title     = {Arte ou Abuso? Uma Abordagem Comparativa para Classificação de ASCII Art NSFW na Steam},
  author    = {Lage, Kayo M. and Fernandes, Thúlio M. O. and Gibrim, Paula T. M. and Ribeiro, Marcus V. G. and Silva, Michel M. and Melo, Philipe de F. and Reis, Julio C. S.},
  booktitle = {Brazilian Symposium on Multimedia and the Web (WebMedia)},
  year      = {2026},
  pages     = {104--113},
  publisher = {SBC},
  doi       = {10.5753/webmedia.2026.30982},
  url       = {https://sol.sbc.org.br/index.php/webmedia/article/view/46082}
}
```
