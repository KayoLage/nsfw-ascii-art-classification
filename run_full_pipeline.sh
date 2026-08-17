#!/bin/bash

# Pipeline de split único (70/20/10): prepara os dados e treina/avalia as
# arquiteturas escolhidas. Para a validação cruzada 10-fold, use run_cv_pipeline.sh.
#
# USO
#   ./run_full_pipeline.sh                    # todos os modelos (padrão)
#   ./run_full_pipeline.sh resnet             # só ResNet50
#   ./run_full_pipeline.sh mobilenet longformer yolo   # tudo, exceto ResNet50
#   ./run_full_pipeline.sh resnet mobilenet   # ResNet50 + MobileNetV3-Large (os dois)
#   ./run_full_pipeline.sh --skip-prep yolo   # pula a preparação dos dados
#   ./run_full_pipeline.sh --help

set -e

RAIZ_PROJETO="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ_PROJETO"

# "resnet" e "mobilenet" são independentes um do outro — escolher um não
# implica o outro (os dois vivem no mesmo finetunings/ResNet/main.py, mas cada
# chave isola seu próprio modelo via CV_SOMENTE_MODELO). Para rodar os dois
# juntos, selecione ambas: "./run_full_pipeline.sh resnet mobilenet".
MODELOS_DISPONIVEIS=("yolo" "resnet" "mobilenet" "longformer")
declare -A PASTA_DO_MODELO=(
    [yolo]="YOLO"
    [resnet]="ResNet"
    [mobilenet]="ResNet"
    [longformer]="LongFormer"
)
declare -A DESCRICAO_DO_MODELO=(
    [yolo]="YOLO26x-cls"
    [resnet]="ResNet50"
    [mobilenet]="MobileNetV3-Large"
    [longformer]="Longformer-base"
)
# Valor de CV_SOMENTE_MODELO para cada chave — é isso que isola cada modelo
# dentro do EXPERIMENTOS de finetunings/ResNet/main.py.
declare -A FILTRO_MODELO=(
    [resnet]="resnet50"
    [mobilenet]="mobilenet_v3_large"
)

PULAR_PREP=0
SELECIONADOS=()

mostrar_ajuda() {
    cat <<EOF
Pipeline de split único (70/20/10) — SIBGRAPI 2026.

Uso: ./run_full_pipeline.sh [opções] [modelo ...]

Modelos disponíveis (padrão: todos):
EOF
    for m in "${MODELOS_DISPONIVEIS[@]}"; do
        printf "  %-12s %s\n" "$m" "${DESCRICAO_DO_MODELO[$m]}"
    done
    cat <<EOF

Opções:
  --skip-prep     Não regera data/dataset_txt/ e data/dataset_res224/
  -h, --help      Mostra esta ajuda

Para a validação cruzada 10-fold, use: ./run_cv_pipeline.sh
EOF
}

# ----------------------------- Argumentos -----------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            mostrar_ajuda; exit 0 ;;
        --skip-prep)
            PULAR_PREP=1; shift ;;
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

# --------------------------- Preparação dos dados ---------------------------
if [[ $PULAR_PREP -eq 0 ]]; then
    cd "prepare_data"
    echo "=================================================="
    echo "Preparando os dados (texto + imagem)..."
    echo "=================================================="
    python3 create_txt_data.py
    python3 ascii_to_img.py
    cd ..
else
    echo "⏭️  --skip-prep: usando data/dataset_txt/ e data/dataset_res224/ como estão."
fi

# ------------------------------ Treinamentos ------------------------------
cd "finetunings"

# Mesmo mudando de pasta lá embaixo, o PYTHONPATH continua sabendo onde o utils.py está!
export PYTHONPATH=$PWD

echo "=================================================="
echo "Iniciando o pipeline de execução em lote..."
echo "=================================================="

# Falha de um modelo não deve abortar os demais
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
set -e

cd ..

echo "=================================================="
echo "  Todos os experimentos em lote foram concluídos! "
echo "  Modelos rodados: ${SELECIONADOS[*]}"
if [[ ${#FALHARAM[@]} -gt 0 ]]; then
    echo "  ⚠️  Com erro:     ${FALHARAM[*]}"
fi
echo "=================================================="
