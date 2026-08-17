# LongFormer/main.py

import os
import sys
import json
import time
import torch
from datetime import datetime

# Garante que o Python encontre o utils.py localizado na pasta pai (finetunings/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Garante que o Python encontre o set_global_seed.py na raiz do projeto (dois níveis acima)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from train import run_training
from test import run_evaluation
from set_global_seed import set_global_seed
from utils import aggregate_cv_metrics  # 🟢 Agregador de métricas da validação cruzada K-Fold

# ============================================================
# CONFIGURAÇÕES PADRÃO (VALORES DE FALLBACK)
# ============================================================
DATASET_PATH        = "../../data/dataset_txt"  # usado apenas fora do modo K-Fold
EPOCHS              = 150
WARMUP_EPOCHS       = 5
LR_DEFAULT          = 5e-5
WEIGHT_DECAY        = 1e-2  # confirmado com os hiperparâmetros originais do artigo (não é 5e-2)
PATIENCE            = 40
MAX_SEQUENCE_LENGTH = 4096

# ============================================================
# VALIDAÇÃO CRUZADA K-FOLD (recomendação de revisor SIBGRAPI 2026)
# ============================================================
# Espera pastas "data/dataset_{N_FOLDS}folds/dataset_txt/fold{k}" geradas por
# prepare_data/prepare_kfold_data.py (mesmos IDs de teste em todos os modelos).
# Número de folds; o run_cv_pipeline.sh propaga sua opção --n-folds por aqui,
# garantindo que a materialização e o treino usem sempre o mesmo k.
N_FOLDS = int(os.environ.get("CV_N_FOLDS", 10))
CV_DATASET_TEMPLATE = f"../../data/dataset_{N_FOLDS}folds/dataset_txt/fold{{fold}}"

EXPERIMENTOS = [
    {
        "unfreeze": 2,
        "batch": 16,
        "lr": 5e-5,
        "loss_type": "ce",
    },
]

if __name__ == "__main__":

    set_global_seed()

    reports_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../reports"))
    os.makedirs(reports_dir, exist_ok=True)

    historico_runs = []

    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        unfreeze    = exp["unfreeze"]
        batch       = exp["batch"]
        lr          = exp.get("lr", LR_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)

        # 🟢 Correção na árvore de exibição dos logs de Loss no terminal
        if loss_type == "focal":
            loss_details = f"FOCAL LOSS (alpha={alpha_focal}, gamma={gamma_focal})"
        elif loss_type == "weighted_ce":
            loss_details = "WEIGHTED CROSS-ENTROPY"
        else:
            loss_details = "CROSS-ENTROPY PADRÃO (sem ponderação)"

        fold_metrics = []

        # Nome único da varredura, calculado UMA vez antes do laço para que os
        # N_FOLDS folds deste experimento caiam todos na mesma pasta
        # runs/<modelo>/runs_<timestamp>_<k>folds/.
        run_group = f"runs_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{N_FOLDS}folds"
        print(f"📁 Varredura de CV agrupada em: runs/longformer-base/{run_group}/")

        for fold in range(N_FOLDS):
            dataset_path_fold = CV_DATASET_TEMPLATE.format(fold=fold)

            print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)} | FOLD {fold + 1}/{N_FOLDS}] RANGER CONFIG:")
            print(f"   ➔ LOSS:     {loss_details}")
            print(f"   ➔ LR:        {lr:.2e} | BATCH: {batch} | UNFREEZE: {unfreeze}")
            print("-" * 60)

            if not os.path.exists(dataset_path_fold):
                print(f"❌ Dataset {dataset_path_fold} não encontrado (rode prepare_data/prepare_kfold_data.py). Pulando fold.")
                continue

            t_inicio = time.time()

            try:
                # 1. Dispara a Etapa de Treinamento Isolada
                pasta_output_run = run_training(
                    dataset_path=dataset_path_fold,
                    epochs=EPOCHS,
                    warmup_epochs=WARMUP_EPOCHS,
                    batch_size=batch,
                    lr=lr,
                    weight_decay=WEIGHT_DECAY,
                    patience=PATIENCE,
                    unfreeze_layers=unfreeze,
                    max_sequence_length=MAX_SEQUENCE_LENGTH,
                    loss_type=loss_type,
                    alpha_focal=alpha_focal,
                    gamma_focal=gamma_focal,
                    fold=fold,
                    run_group=run_group
                )

                # 2. Dispara a Etapa de Teste Desvinculada de forma Sequencial
                f1_final = run_evaluation(
                    run_path=pasta_output_run,
                    dataset_path=dataset_path_fold,
                    loss_type=loss_type,
                    threshold=0.5,
                    max_sequence_length=MAX_SEQUENCE_LENGTH
                )

                with open(os.path.join(pasta_output_run, "test_metrics.json"), "r", encoding="utf-8") as f:
                    fold_metrics.append({**json.load(f), "fold": fold})

                duracao = (time.time() - t_inicio) / 60
                historico_runs.append({
                    "status": "Sucesso ✅",
                    "config": f"UNFREEZE={unfreeze} | LOSS={loss_type.upper()} | BS={batch} | FOLD={fold}",
                    "path": pasta_output_run,
                    "tempo": f"{duracao:.1f} min",
                    "f1_macro": f1_final
                })

            except Exception as e:
                print(f"\n💥 [ERRO NO EXPERIMENTO]: {e}")
                historico_runs.append({
                    "status": f"Erro ❌ ({type(e).__name__})",
                    "config": f"UNFREEZE={unfreeze} | LOSS={loss_type.upper()} | FOLD={fold}",
                    "path": "N/A",
                    "tempo": "N/A",
                    "f1_macro": 0.0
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
            cv_summary["run_group_dir"] = os.path.abspath(f"runs/longformer-base/{run_group}")
            # O nome precisa bater com o "model_architecture" gravado em
            # test.py, senão test_kfold.py --from-runs geraria um segundo
            # arquivo para o MESMO modelo e ele entraria duas vezes na análise.
            cv_path = os.path.join(reports_dir, "test_metrics_longformer-base_cv.json")
            with open(cv_path, "w", encoding="utf-8") as f:
                json.dump(cv_summary, f, indent=4, ensure_ascii=False)

            print(f"\n📊 [CV] LONGFORMER — {len(fold_metrics)}/{N_FOLDS} folds concluídos:")
            print(f"   F1-Macro:  {cv_summary['f1_macro_mean']:.4f} ± {cv_summary['f1_macro_std']:.4f}")
            print(f"   Accuracy:  {cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}")
            print(f"   💾 Resumo salvo em: {cv_path}")
        else:
            print("\n⚠️ [CV] Nenhum fold concluído com sucesso para LONGFORMER. Resumo não gerado.")

    print("\n" + "=" * 80)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (LONGFORMER SIBGRAPI):")
    print("=" * 80)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']} | Test F1-Macro: {run['f1_macro']:.4f}")
        if run['path'] != "N/A":
            print(f"      └── Salvo em: {run['path']}")
    print("=" * 80)
