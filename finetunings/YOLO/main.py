# main.py

"""
Run a train using train/ and val/ splits
and do an evaluation using test/ split to check model metrics
"""

import os
from train import run_training
from evaluate import run_evaluation

# ==============================================================================
# HIPERPARAMETROS COMPARTILHADOS E CENTRALIZADOS
# ==============================================================================
MODELO_BASE   = "../../yolo26x-cls.pt"

EPOCHS = 200
WARMUP_EPOCHS = 5
IMGSZ = 1024 # 1024 ou 224
BATCH = 16 if IMGSZ == 1024 else 32
OPTIMIZER = "AdamW"
LR0 = 5e-4
LRF = 1e-3
PATIENCE = 40
FREEZE = 6
WEIGHT_DECAY = 5e-2
MOMENTUM = 0.9

if __name__ == "__main__":
    print("============================================================")
    print("🚀 INICIANDO DISPARO INTEGRADO: TREINO + AVALIAÇÃO DE TESTE")
    print("============================================================")
    
    DATASET_RAIZ = f"../../dataset_yolo_res{IMGSZ}"
    DATASET_TESTE = os.path.join(DATASET_RAIZ, "test")

    # 1. Roda o treino e captura dinamicamente a pasta criada (ex: /home/.../runs/run_2026...)
    pasta_output_run = run_training(
        dataset_path=DATASET_RAIZ,
        modelo_base=MODELO_BASE,
        epochs=EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        patience=PATIENCE,
        freeze=FREEZE
    )
    
    # 2. Roda a avaliação de teste puxando o 'best.pt' de dentro da pasta capturada acima
    run_evaluation(
        run_path=pasta_output_run,
        dataset_test_path=DATASET_TESTE,
        imgsz=IMGSZ
    )
    
    print("\n============================================================")
    print("🏁 PIPELINE COMPLETO EXECUTADO COM SUCESSO SEM REPETIÇÃO!")
    print("============================================================")