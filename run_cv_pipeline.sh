#!/bin/bash

# Pipeline de validação cruzada 10-fold estratificada (recomendação de revisor
# SIBGRAPI 2026). Materializa os 10 folds em data/dataset_10folds/ (dataset_txt/
# e dataset_imgs/) e treina/avalia as arquiteturas escolhidas em cada um deles.
# Ao final, um resumo com média ±
# desvio padrão vai para reports/test_metrics_<modelo>_cv.json e a análise
# estatística completa (IC 95%, t-test pareado, correção de Nadeau & Bengio,
# Wilcoxon) para reports/kfold_statistical_analysis.json — com uma cópia dentro
# da pasta de cada varredura de runs.
#
# USO
#   ./run_cv_pipeline.sh                    # todos os modelos (padrão)
#   ./run_cv_pipeline.sh resnet              # só ResNet50
#   ./run_cv_pipeline.sh mobilenet longformer yolo   # tudo, exceto ResNet50
#   ./run_cv_pipeline.sh resnet mobilenet    # ResNet50 + MobileNetV3-Large (os dois, cada um isolado)
#   ./run_cv_pipeline.sh --skip-prep yolo   # pula a materialização dos folds
#   ./run_cv_pipeline.sh --help

set -e

RAIZ_PROJETO="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ_PROJETO"

# Modelos disponíveis. "resnet" e "mobilenet" são independentes um do outro —
# escolher um não implica o outro (os dois vivem no mesmo finetunings/ResNet/
# main.py, mas cada chave isola seu próprio modelo via CV_SOMENTE_MODELO, o
# filtro suportado por esse main.py). Para rodar os dois juntos, selecione
# ambas as chaves: "./run_cv_pipeline.sh resnet mobilenet".
MODELOS_DISPONIVEIS=("resnet" "mobilenet" "yolo" "longformer")
declare -A PASTA_DO_MODELO=(
    [resnet]="ResNet"
    [mobilenet]="ResNet"
    [yolo]="YOLO"
    [longformer]="LongFormer"
)
declare -A DESCRICAO_DO_MODELO=(
    [resnet]="ResNet50"
    [mobilenet]="MobileNetV3-Large"
    [yolo]="YOLO26x-cls"
    [longformer]="Longformer-base"
)
# Valor de CV_SOMENTE_MODELO para cada chave — é isso que isola cada modelo
# dentro do EXPERIMENTOS de finetunings/ResNet/main.py. yolo/longformer não
# usam essa variável (main.py deles não tem essa noção de "vários modelos").
declare -A FILTRO_MODELO=(
    [resnet]="resnet50"
    [mobilenet]="mobilenet_v3_large"
)

N_FOLDS=10
PULAR_PREP=0
SELECIONADOS=()

mostrar_ajuda() {
    cat <<EOF
Pipeline de validação cruzada ${N_FOLDS}-fold (SIBGRAPI 2026).

Uso: ./run_cv_pipeline.sh [opções] [modelo ...]

Modelos disponíveis (padrão: todos):
EOF
    for m in "${MODELOS_DISPONIVEIS[@]}"; do
        printf "  %-12s %s\n" "$m" "${DESCRICAO_DO_MODELO[$m]}"
    done
    cat <<EOF

Opções:
  --skip-prep     Não materializa os folds (usa data/dataset_${N_FOLDS}folds/ como está)
  --n-folds N     Número de folds a materializar (padrão: ${N_FOLDS})
  -h, --help      Mostra esta ajuda

Exemplos:
  ./run_cv_pipeline.sh                             # tudo
  ./run_cv_pipeline.sh resnet                      # só ResNet50
  ./run_cv_pipeline.sh mobilenet longformer yolo    # tudo, exceto ResNet50
  ./run_cv_pipeline.sh resnet mobilenet             # ResNet50 + MobileNetV3 (os dois)
  ./run_cv_pipeline.sh yolo longformer              # dois modelos
EOF
}

# ----------------------------- Argumentos -----------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            mostrar_ajuda; exit 0 ;;
        --skip-prep)
            PULAR_PREP=1; shift ;;
        --n-folds)
            N_FOLDS="$2"; shift 2 ;;
        -*)
            echo "❌ Opção desconhecida: $1"; echo; mostrar_ajuda; exit 1 ;;
        *)
            chave="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
            if [[ -z "${PASTA_DO_MODELO[$chave]:-}" ]]; then
                echo "❌ Modelo desconhecido: '$1'"
                echo "   Disponíveis: ${MODELOS_DISPONIVEIS[*]}"
                exit 1
            fi
            SELECIONADOS+=("$chave"); shift ;;
    esac
done

# Sem modelos explícitos -> roda todos
if [[ ${#SELECIONADOS[@]} -eq 0 ]]; then
    SELECIONADOS=("${MODELOS_DISPONIVEIS[@]}")
fi

echo "=================================================="
echo "Configurando o ambiente..."
echo "=================================================="
eval "$(conda shell.bash hook)"
echo "Ativando ambiente Conda 'venv'..."
conda activate venv

echo "Modelos selecionados: ${SELECIONADOS[*]}"

# ------------------------- Materialização dos folds -------------------------
if [[ $PULAR_PREP -eq 0 ]]; then
    cd "prepare_data"
    echo "=================================================="
    echo "Materializando os ${N_FOLDS} folds (texto + imagem)..."
    echo "=================================================="
    python3 prepare_kfold_data.py --modo both --n-folds "$N_FOLDS"
    cd ..
else
    echo "⏭️  --skip-prep: usando data/dataset_${N_FOLDS}folds/ como está."
fi

# ------------------------------ Treinamentos ------------------------------
cd "finetunings"
export PYTHONPATH=$PWD
# Propaga o k para os main.py, senão eles procurariam data/dataset_10folds/
# enquanto a materialização gerou outro número de folds.
export CV_N_FOLDS="$N_FOLDS"

echo "=================================================="
echo "Iniciando a validação cruzada em lote..."
echo "=================================================="

# Falha de um modelo não deve abortar os demais nem impedir a análise final
set +e
FALHARAM=()

for chave in "${SELECIONADOS[@]}"; do
    pasta="${PASTA_DO_MODELO[$chave]}"
    filtro="${FILTRO_MODELO[$chave]:-}"
    echo "[$(date +'%H:%M:%S')] Entrando em ${pasta}/ (${DESCRICAO_DO_MODELO[$chave]}) e iniciando main.py..."
    (cd "$pasta" && CV_SOMENTE_MODELO="$filtro" python main.py)
    if [[ $? -ne 0 ]]; then
        echo "⚠️  ${pasta}/main.py terminou com erro — seguindo para o próximo modelo."
        FALHARAM+=("$chave")
    fi
    echo "--------------------------------------------------"
done

cd ..

# --------------------------- Análise estatística ---------------------------
echo "=================================================="
echo "[$(date +'%H:%M:%S')] Analisando estatisticamente os resultados dos folds..."
echo "=================================================="
python3 test_kfold.py --metric f1_macro --latex
set -e

echo "=================================================="
echo "  Validação cruzada ${N_FOLDS}-fold concluída!"
echo "  Modelos rodados:  ${SELECIONADOS[*]}"
if [[ ${#FALHARAM[@]} -gt 0 ]]; then
    echo "  ⚠️  Com erro:      ${FALHARAM[*]}"
fi
echo "  Resumos por modelo:     reports/test_metrics_*_cv.json"
echo "  Análise estatística:    reports/kfold_statistical_analysis.json"
echo "                          (+ cópia na pasta de cada varredura de runs)"
echo "=================================================="
