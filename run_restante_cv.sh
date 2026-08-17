#!/bin/bash
# Roda o que falta da validação cruzada, em sequência (compartilham a mesma GPU):
#   1. LongFormer 10-fold (weight_decay corrigido para 1e-2)
#   2. Zero-shot Qwen2.5-7B-Instruct (texto) — passada única sobre o dataset
#
# YOLO já tem os 10 folds completos e corretos (hiperparâmetros conferidos
# contra o artigo em 2026-08-17) e NÃO é retreinado aqui.
#
# ATENÇÃO: mobilenet_v3_large também já tem 10 folds completos, mas foram
# treinados com lr=5e-4 (o valor do ResNet50) em vez do lr=3e-4 confirmado do
# artigo — esse bug foi corrigido no código, mas os resultados já salvos em
# reports/test_metrics_mobilenet_v3_large_cv.json continuam com o valor errado
# e precisam ser retreinados (rode: ./run_cv_pipeline.sh --skip-prep resnet).
#
# Os folds já estão materializados, por isso --skip-prep.

RAIZ="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ"

LOG="$RAIZ/reports/cv_restante.log"
mkdir -p "$RAIZ/reports"

registrar() { echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }

registrar "=== INICIO: LongFormer (weight_decay corrigido) -> Qwen texto ==="

# ---------------- 1. LongFormer ----------------
registrar ">>> [1/2] LongFormer 10-fold (weight_decay=1e-2)"
./run_cv_pipeline.sh --skip-prep longformer 2>&1 | tee -a "$LOG"
registrar "<<< [1/2] LongFormer terminou (exit=${PIPESTATUS[0]})"

# ---------------- 2. Zero-shot texto ----------------
# Baixa ~15 GB do Qwen2.5-7B na primeira execução.
registrar ">>> [2/2] Zero-shot Qwen2.5-7B-Instruct (texto)"
eval "$(conda shell.bash hook)"
conda activate venv
( cd Zero-Shot_LLM && python3 zero_shot_kfold.py \
    --dominio texto --model Qwen/Qwen2.5-7B-Instruct \
    --nome-modelo Qwen2.5-7B-Text ) 2>&1 | tee -a "$LOG"
registrar "<<< [2/2] zero-shot texto terminou (exit=${PIPESTATUS[0]})"

registrar "=== FIM ==="
registrar "Resultados: reports/test_metrics_*_cv.json"
registrar "ATENCAO: mobilenet_v3_large ainda precisa ser retreinada (lr estava errado)."
registrar "Analise:    python3 test_kfold.py --all-metrics --latex"
