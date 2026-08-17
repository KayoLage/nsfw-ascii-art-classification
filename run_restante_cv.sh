#!/bin/bash
# Roda o que falta da validação cruzada, na ordem, num único processo:
#   YOLO -> LongFormer -> Qwen2.5-7B (texto) -> Qwen2.5-VL-7B (visual) -> análise
# ResNet50 e MobileNetV3-L já têm os 10 folds e são apenas reaproveitados.
#
# Os modelos Qwen são os 7B, para bater com a Tabela 1 do artigo submetido.

RAIZ="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$RAIZ"

eval "$(conda shell.bash hook)"
conda activate venv

LOG="$RAIZ/reports/cv_restante.log"
mkdir -p "$RAIZ/reports"

registrar() { echo "[$(date +'%F %T')] $*" | tee -a "$LOG"; }

registrar "=== INICIO: YOLO + LongFormer + Qwen (texto/visual) ==="

export PYTHONPATH="$RAIZ/finetunings"

# ---------------- 1. YOLO (10 folds) ----------------
registrar ">>> YOLO 10-fold"
( cd finetunings/YOLO && python main.py ) >> "$LOG" 2>&1
registrar "<<< YOLO terminou (exit=$?)"

# ---------------- 2. LongFormer (10 folds) ----------------
registrar ">>> LongFormer 10-fold"
( cd finetunings/LongFormer && python main.py ) >> "$LOG" 2>&1
registrar "<<< LongFormer terminou (exit=$?)"

# ---------------- 3. Zero-shot texto ----------------
registrar ">>> Qwen2.5-7B-Instruct (texto) — passada unica sobre o dataset"
( cd Zero-Shot_LLM && python3 zero_shot_kfold.py \
    --dominio texto --model Qwen/Qwen2.5-7B-Instruct \
    --nome-modelo Qwen2.5-7B-Text ) >> "$LOG" 2>&1
registrar "<<< zero-shot texto terminou (exit=$?)"

# ---------------- 4. Zero-shot visual ----------------
registrar ">>> Qwen2.5-VL-7B-Instruct (visual) — passada unica sobre o dataset"
( cd Zero-Shot_LLM && python3 zero_shot_kfold.py \
    --dominio visual --model Qwen/Qwen2.5-VL-7B-Instruct \
    --nome-modelo Qwen2.5-7B-VLM ) >> "$LOG" 2>&1
registrar "<<< zero-shot visual terminou (exit=$?)"

# ---------------- 5. Análise estatística final ----------------
# Pares só entre os modelos treinados; os zero-shot entram na descritiva.
registrar ">>> Analise estatistica final"
python3 test_kfold.py --metric f1_macro --all-metrics --latex \
    --pairwise-models resnet50 mobilenet_v3_large yolo26x-cls longformer-base \
    >> "$LOG" 2>&1
registrar "<<< analise terminou (exit=$?)"

registrar "=== FIM ==="
