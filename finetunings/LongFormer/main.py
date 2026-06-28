# LongFormer/main.py

import os
import sys
import time
import torch

# Garante que o Python encontre o utils.py localizado na pasta pai (finetunings/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Garante que o Python encontre o set_global_seed.py na raiz do projeto (dois níveis acima)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from train import run_training
from test import run_evaluation
from set_global_seed import set_global_seed

# ============================================================
# CONFIGURAÇÕES PADRÃO (VALORES DE FALLBACK)
# ============================================================
DATASET_PATH        = "../../dataset_txt"
EPOCHS              = 150
WARMUP_EPOCHS       = 5
LR_DEFAULT          = 5e-5
WEIGHT_DECAY        = 1e-2
PATIENCE            = 40
LABEL_SMOOTHING     = 0
MAX_SEQUENCE_LENGTH = 4096

EXPERIMENTOS = [
    {
        "unfreeze": -1, 
        "batch": 2, 
        "lr": 1e-4, 
        "loss_type": "ce", 
    },

    {
        "unfreeze": 2, 
        "batch": 12, 
        "lr": 5e-5, 
        "loss_type": "ce", 
    },
]

if __name__ == "__main__":
    
    set_global_seed()
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        unfreeze    = exp["unfreeze"]
        batch       = exp["batch"]
        lr          = exp.get("lr", LR_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)
        
        loss_details = f"{loss_type.upper()} (a={alpha_focal}, g={gamma_focal})" if loss_type == "focal" else "WEIGHTED CE"
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] RANGER CONFIG:")
        print(f"   ➔ LOSS:     {loss_details}")
        print(f"   ➔ LR:        {lr:.2e} | BATCH: {batch} | UNFREEZE: {unfreeze}")
        print("-" * 60)
        
        if not os.path.exists(DATASET_PATH):
            print(f"❌ Dataset {DATASET_PATH} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        
        try:
            # 1. Dispara a Etapa de Treinamento Isolada
            pasta_output_run = run_training(
                dataset_path=DATASET_PATH,
                epochs=EPOCHS,
                warmup_epochs=WARMUP_EPOCHS,
                batch_size=batch,
                lr=lr,
                weight_decay=WEIGHT_DECAY,
                patience=PATIENCE,
                unfreeze_layers=unfreeze,
                label_smoothing=LABEL_SMOOTHING,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
                loss_type=loss_type,
                alpha_focal=alpha_focal,
                gamma_focal=gamma_focal
            )
            
            # 2. Dispara a Etapa de Teste Desvinculada de forma Sequencial
            f1_final = run_evaluation(
                run_path=pasta_output_run,
                dataset_path=DATASET_PATH,
                loss_type=loss_type,
                threshold=0.5,
                max_sequence_length=MAX_SEQUENCE_LENGTH
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"UNFREEZE={unfreeze} | LOSS={loss_type.upper()} | BS={batch}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min",
                "f1_macro": f1_final
            })
            
        except Exception as e:
            print(f"\n💥 [ERRO NO EXPERIMENTO]: {e}")
            historico_runs.append({
                "status": f"Erro ❌ ({type(e).__name__})",
                "config": f"UNFREEZE={unfreeze} | LOSS={loss_type.upper()}",
                "path": "N/A",
                "tempo": "N/A",
                "f1_macro": 0.0
            })
            torch.cuda.empty_cache()
            continue

    # ============================================================
    # RELATÓRIO CONSOLIDADO DO PIPELINE
    # ============================================================
    print("\n" + "=" * 80)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (LONGFORMER SIBGRAPI):")
    print("=" * 80)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']} | Test F1-Macro: {run['f1_macro']:.4f}")
        if run['path'] != "N/A":
            print(f"      └── Salvo em: {run['path']}")
    print("=" * 80)