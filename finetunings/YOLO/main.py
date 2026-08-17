# YOLO/main.py

import os
import sys
import json
import time
import torch
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from data_augs import AugmentedClassificationDataset
from train import run_training
from test import run_evaluation
from set_global_seed import set_global_seed
from utils import aggregate_cv_metrics  # 🟢 Agregador de métricas da validação cruzada K-Fold

# ============================================================ #
# HIPERPARÂMETROS CONFIGURADOS COMO GLOBAIS / FIXOS
# ============================================================ #

MODELO_BASE     = "yolo26x-cls"
MODELO_PATH     = f"../../{MODELO_BASE}.pt"
BATCH_SIZE      = 32
FREEZE          = None
EPOCHS          = 150
WARMUP_EPOCHS   = 5
OPTIMIZER       = "AdamW"
LR0_DEFAULT     = 5e-5
LRF             = 1e-8
PATIENCE        = 40
WEIGHT_DECAY    = 5e-2
MOMENTUM        = 0.9

# ============================================================
# VALIDAÇÃO CRUZADA K-FOLD (recomendação de revisor SIBGRAPI 2026)
# ============================================================
# Espera pastas "data/dataset_{N_FOLDS}folds/dataset_imgs/fold{k}" geradas por
# prepare_data/prepare_kfold_data.py (mesmos IDs de teste em todos os modelos).
# Número de folds; o run_cv_pipeline.sh propaga sua opção --n-folds por aqui,
# garantindo que a materialização e o treino usem sempre o mesmo k.
N_FOLDS = int(os.environ.get("CV_N_FOLDS", 10))
CV_DATASET_TEMPLATE = f"../../data/dataset_{N_FOLDS}folds/dataset_imgs/fold{{fold}}"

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

# Grid limpo focado puramente na variação da perda (Loss)
EXPERIMENTOS = [
    {
        "imgsz": 224,
        "freeze": None,
        "lr0": 5e-5,
        "batch": 32,
        "loss_type": "ce",
    },
]

if __name__ == "__main__":
    set_global_seed()

    reports_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../reports"))
    os.makedirs(reports_dir, exist_ok=True)

    historico_runs = []

    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        imgsz       = exp["imgsz"]
        freeze      = exp.get("freeze", FREEZE)
        batch       = exp.get("batch", BATCH_SIZE)
        lr0         = exp.get("lr0", LR0_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)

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

        fold_metrics = []

        # Nome único da varredura, calculado UMA vez antes do laço para que os
        # N_FOLDS folds deste experimento caiam todos na mesma pasta
        # runs/<modelo>/runs_<timestamp>_<k>folds/.
        run_group = f"runs_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{N_FOLDS}folds"
        print(f"📁 Varredura de CV agrupada em: runs/{MODELO_BASE}/{run_group}/")

        for fold in range(N_FOLDS):
            DATASET_RAIZ = CV_DATASET_TEMPLATE.format(fold=fold)

            print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)} | FOLD {fold + 1}/{N_FOLDS}] CONFIG:")
            print(f"   ➔ LOSS: {loss_details}")
            print(f"   ➔ LR0: {lr0:.2e} | BATCH: {batch} | IMGSZ: {imgsz} | FREEZE: {freeze}")
            print("-" * 60)

            if not os.path.exists(DATASET_RAIZ):
                print(f"❌ Dataset {DATASET_RAIZ} não encontrado (rode prepare_data/prepare_kfold_data.py). Pulando fold.")
                continue

            t_inicio = time.time()

            try:
                pasta_output_run = run_training(
                    dataset_path=DATASET_RAIZ,
                    modelo_base=MODELO_PATH,
                    modelo_nome=MODELO_BASE,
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
                    exposure_p=P_EXPOSURE_GLOBAL,
                    fold=fold,
                    run_group=run_group
                )

                print(f"\n🔎 Iniciando avaliação cega de teste para a run: {pasta_output_run} (fold {fold})")
                dataset_test_path = os.path.join(DATASET_RAIZ, "test")

                run_evaluation(
                    run_path=pasta_output_run,
                    dataset_test_path=dataset_test_path,
                    target_threshold=0.5,
                    imgsz=imgsz
                )

                with open(os.path.join(pasta_output_run, "test_metrics.json"), "r", encoding="utf-8") as f:
                    fold_metrics.append({**json.load(f), "fold": fold})

                duracao = (time.time() - t_inicio) / 60
                historico_runs.append({
                    "status": "Sucesso ✅",
                    "config": f"LOSS={loss_type.upper()} | IMGSZ={imgsz} | FOLD={fold}",
                    "path": pasta_output_run,
                    "tempo": f"{duracao:.1f} min"
                })

            except Exception as e:
                print(f"\n💥 [ERRO FATAL NA RODADA]: {e}")
                historico_runs.append({
                    "status": f"Erro ❌ ({type(e).__name__})",
                    "config": f"LOSS={loss_type.upper()} | BS={batch} | FOLD={fold}",
                    "path": "N/A",
                    "tempo": "N/A"
                })
                torch.cuda.empty_cache()
                continue

        # ------------------------------------------------------------
        # Agregação da validação cruzada para este experimento (média ± std)
        # ------------------------------------------------------------
        if fold_metrics:
            cv_summary = aggregate_cv_metrics(fold_metrics)
            # Registra a pasta da varredura para que test_kfold.py saiba onde
            # depositar a cópia da análise estatística.
            cv_summary["run_group_dir"] = os.path.abspath(f"runs/{MODELO_BASE}/{run_group}")
            cv_path = os.path.join(reports_dir, f"test_metrics_{MODELO_BASE}_cv.json")
            with open(cv_path, "w", encoding="utf-8") as f:
                json.dump(cv_summary, f, indent=4, ensure_ascii=False)

            print(f"\n📊 [CV] {MODELO_BASE.upper()} — {len(fold_metrics)}/{N_FOLDS} folds concluídos:")
            print(f"   F1-Macro:  {cv_summary['f1_macro_mean']:.4f} ± {cv_summary['f1_macro_std']:.4f}")
            print(f"   Accuracy:  {cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}")
            print(f"   💾 Resumo salvo em: {cv_path}")
        else:
            print(f"\n⚠️ [CV] Nenhum fold concluído com sucesso para {MODELO_BASE.upper()}. Resumo não gerado.")

    print("\n" + "=" * 75)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (MÉTRICAS DA SIBGRAPI):")
    print("=" * 75)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}")
        if run['path'] != "N/A":
            print(f"    └── Pasta: {run['path']}")
    print("=" * 75)
