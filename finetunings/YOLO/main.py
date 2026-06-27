# YOLO/main.py

import os
import sys
import time
import torch
from datetime import datetime

# 1. Garante que o Python encontre o data_augs e set_global_seed na raiz (2 níveis acima)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# 2. Garante que encontre scripts na pasta pai (1 nível acima, se necessário)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# 3. Garante o escopo da pasta local do ResNet
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from data_augs import AugmentedClassificationDataset 
from train import run_training
from test import run_evaluation
from set_global_seed import set_global_seed

# ============================================================ #
# HIPERPARÂMETROS CONFIGURADOS COMO GLOBAIS / FIXOS
# ============================================================ #
MODELO_BASE     = "../../yolo26x-cls.pt"
EPOCHS          = 150
WARMUP_EPOCHS   = 5
OPTIMIZER       = "AdamW"
LR0_DEFAULT     = 5e-5
LRF             = 1e-8
PATIENCE        = 40
WEIGHT_DECAY    = 5e-2
MOMENTUM        = 0.937
LABEL_SMOOTHING = 0

# ======= HIPERPARÂMETROS GLOBAIS DE AUMENTAÇÃO (AUGS) ======= #
H_FLIP_GLOBAL     = 0.50
V_FLIP_GLOBAL     = 0.50
SCALE_GLOBAL      = 0.10
CROPPING          = (0.5, 0.10)
P_ERASING_GLOBAL  = 0.20
P_ROTATE_GLOBAL   = 0.50
P_LEVELS_GLOBAL   = 0.30
P_EXPOSURE_GLOBAL = 0.30
# ============================================================= #

# Grid focado unicamente na variação matemática da Loss
EXPERIMENTOS = [
    
    {
        "imgsz": 224,
        "freeze": 2,
        "batch": 32,
        "loss_type": "focal",
        "alpha_focal": 0.6,
        "gamma_focal": 2.0,
    },
    
    {
        "imgsz": 224,
        "freeze": 2,
        "batch": 32,
        "loss_type": "focal",
        "alpha_focal": 0.7,
        "gamma_focal": 2.0,
    },
    
    {
        "imgsz": 224,
        "freeze": -1,
        "batch": 32,
        "loss_type": "focal",
        "alpha_focal": 0.80,
        "gamma_focal": 2.0,
    },
    
    {
        "imgsz": 1024,
        "freeze": -1,
        "batch": 16,
        "loss_type": "focal",
        "alpha_focal": 0.80,
        "gamma_focal": 2.0,
    },
]
 

if __name__ == "__main__":

    # seta seed global
    set_global_seed()

    historico_runs = []

    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        imgsz       = exp["imgsz"]
        freeze      = exp["freeze"]
        batch       = exp.get("batch", 32)
        lr0         = exp.get("lr0", LR0_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)

        # Injeta com segurança as configurações globais de aumento no barramento estático do Dataset
        AugmentedClassificationDataset.rotate_p   = P_ROTATE_GLOBAL
        AugmentedClassificationDataset.crop_p     = CROPPING
        AugmentedClassificationDataset.erasing_p  = P_ERASING_GLOBAL
        AugmentedClassificationDataset.levels_p   = P_LEVELS_GLOBAL
        AugmentedClassificationDataset.exposure_p = P_EXPOSURE_GLOBAL
        
        if loss_type == "focal":
            loss_details = f"FOCAL LOSS (alpha={alpha_focal}, gamma={gamma_focal})"
        elif loss_type == "weighted_ce":
            loss_details = "WEIGHTED CROSS-ENTROPY (pesos via raiz quadrada)"
        else:
            loss_details = "CROSS-ENTROPY PADRÃO (sem ponderação)"

        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] CONFIG:")
        print(f"   ➔ LOSS: {loss_details}")
        print(f"   ➔ LR0: {lr0:.2e} | BATCH: {batch} | IMGSZ: {imgsz} | FREEZE: {freeze}")
        print(f"   ➔ AUGS FIXAS: Rotate90 p={P_ROTATE_GLOBAL} | Crop={CROPPING} | Levels p={P_LEVELS_GLOBAL} | Exposure p={P_EXPOSURE_GLOBAL} | Erasing P&B p={P_ERASING_GLOBAL}")
        print("-" * 60)

        DATASET_RAIZ = f"../../dataset_res{imgsz}"

        if not os.path.exists(DATASET_RAIZ):
            print(f"❌ Dataset {DATASET_RAIZ} não encontrado. Pulando.")
            continue

        t_inicio = time.time()

        try:
            # ======================================================== #
            # TREINAMENTO
            # ======================================================== #
            pasta_output_run = run_training(
                dataset_path=DATASET_RAIZ,
                modelo_base=MODELO_BASE,
                epochs=EPOCHS,
                warmup_epochs=WARMUP_EPOCHS,
                imgsz=imgsz,
                batch=batch,
                weight_decay=WEIGHT_DECAY,
                momentum=MOMENTUM,
                optimizer=OPTIMIZER,
                lr0=lr0,
                lrf=LRF,
                patience=PATIENCE,
                freeze=freeze,
                label_smoothing=LABEL_SMOOTHING,
                loss_type=loss_type,
                alpha_focal=alpha_focal,
                gamma_focal=gamma_focal,
                H_FLIP=H_FLIP_GLOBAL,
                V_FLIP=V_FLIP_GLOBAL,
                scale=SCALE_GLOBAL,
                rotate_p=P_ROTATE_GLOBAL,
                crop_p=CROPPING,
                erasing_p=P_ERASING_GLOBAL,
                levels_p=P_LEVELS_GLOBAL,
                exposure_p=P_EXPOSURE_GLOBAL
                # 🟢 Parâmetro 'seed' removido por completo!
            )

            # ======================================================== #
            # TESTE
            # ======================================================== #
            print(f"\n🔎 Iniciando avaliação cega de teste para a run: {pasta_output_run}")
            dataset_test_path = os.path.join(DATASET_RAIZ, "test")
            
            run_evaluation(
                run_path=pasta_output_run,
                dataset_test_path=dataset_test_path,
                target_threshold=0.5,
                imgsz=imgsz
            )

            duracao = (time.time() - t_inicio) / 60

            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"LOSS={loss_type.upper()} | IMGSZ={imgsz}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min"
            })

        except Exception as e:
            print(f"\n💥 [ERRO FATAL NA RODADA]: {e}")
            historico_runs.append({
                "status": f"Erro ❌ ({type(e).__name__})",
                "config": f"LOSS={loss_type.upper()} | BS={batch}",
                "path": "N/A",
                "tempo": "N/A"
            })
            torch.cuda.empty_cache()
            continue

    print("\n" + "=" * 75)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (MÉTRICAS DA SIBGRAPI):")
    print("=" * 75)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}")
        if run['path'] != "N/A":
            print(f"   └── Pasta: {run['path']}")
    print("=" * 75)