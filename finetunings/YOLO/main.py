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
DATASET_RAIZ = "../../dataset_yolo"
DATASET_TESTE = os.path.join(DATASET_RAIZ, "test")
MODELO_BASE   = "../../yolo26x-cls.pt"

EPOCHS = 100
IMGSZ = 224
BATCH = 32
OPTIMIZER = "AdamW"
LR0 = 5e-4
PATIENCE = 40

if __name__ == "__main__":
    print("============================================================")
    print("🚀 INICIANDO DISPARO INTEGRADO: TREINO + AVALIAÇÃO DE TESTE")
    print("============================================================")
    
    # 1. Roda o treino e captura dinamicamente a pasta criada (ex: /home/.../runs/run_2026...)
    pasta_output_run = run_training(
        dataset_path=DATASET_RAIZ,
        modelo_base=MODELO_BASE,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        optimizer=OPTIMIZER,
        lr0=LR0,
        patience=PATIENCE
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