#!/bin/bash
# Fila (roda depois de LongFormer + Qwen texto, que usam a mesma GPU):
#   1. MobileNetV3-Large 10-fold, lr=3e-4 corrigido (ResNet50 NÃO é retreinado —
#      já tinha os hiperparâmetros certos e treino aqui é determinístico, seed=0)
#   2. Análise estatística final (t-test pareado entre os 4 modelos treinados;
#      zero-shot entra só na tabela descritiva)

RAIZ="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ"

LOG="$RAIZ/reports/cv_restante.log"
MARCADOR="=== FIM ==="

registrar() { echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }

registrar "[fila] Aguardando LongFormer + Qwen texto terminarem (reports/cv_restante.log)..."
while ! grep -q "$MARCADOR" "$LOG" 2>/dev/null; do
    sleep 60
done
registrar "[fila] Job anterior concluído. Iniciando MobileNetV3-Large."

eval "$(conda shell.bash hook)"
conda activate venv

# ---------------- MobileNetV3-Large (só ela, via CV_SOMENTE_MODELO) ----------------
registrar ">>> MobileNetV3-Large 10-fold (lr=3e-4)"
export CV_SOMENTE_MODELO="mobilenet_v3_large"
./run_cv_pipeline.sh --skip-prep resnet 2>&1 | tee -a "$LOG"
registrar "<<< MobileNetV3-Large terminou (exit=${PIPESTATUS[0]})"
unset CV_SOMENTE_MODELO

# ---------------- Análise estatística final ----------------
registrar ">>> Análise estatística final (t-test pareado, 4 modelos treinados)"
python3 test_kfold.py --all-metrics --latex \
    --pairwise-models resnet50 mobilenet_v3_large yolo26x-cls longformer-base \
    2>&1 | tee -a "$LOG"
registrar "<<< Análise terminou (exit=${PIPESTATUS[0]})"

registrar "=== TUDO CONCLUÍDO ==="
registrar "Resultados: reports/test_metrics_*_cv.json"
registrar "Análise:    reports/kfold_statistical_analysis.json"
