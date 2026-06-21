# main.py

import os
import time
import torch
from train import run_training


MODEL_NAME              = "AdamCodd/vit-base-nsfw-detector"
DATA_DIR_DEFAULT        = "../../dataset_yolo_res224"
EPOCHS                  = 200
BATCH_SIZE_DEFAULT      = 32
LR_DEFAULT              = 5e-5
WEIGHT_DECAY            = 1e-2
LR_SCHEDULER            = "cosine"      
EARLY_STOPPING_PATIENCE = 40
LABEL_SMOOTHING         = 0.0     


EXPERIMENTOS = [
    {
        "unfreeze": 0, 
        "batch": 32, 
        "lr": 5e-5, 
        "loss_type": "ce", 
        "descricao": "Teste CrossEntropy Weighted (uf = 0)"
    },

    {
        "unfreeze": 2, 
        "batch": 32, 
        "lr": 5e-5, 
        "loss_type": "ce", 
        "descricao": "Teste CrossEntropy Weighted (uf = 2)"
    },

    {
        "unfreeze": 0, 
        "batch": 32, 
        "lr": 5e-5, 
        "loss_type": "focal",
        "alpha_focal": 0.80,
        "gamma_focal": 1,
        "descricao": "Focal Loss (uf = 0)"
    },

    {
        "unfreeze": 2, 
        "batch": 32, 
        "lr": 5e-5, 
        "loss_type": "focal",
        "alpha_focal": 0.80, # Fallback neutro
        "gamma_focal": 1,
        "descricao": "Focal Loss (uf = 2)"
    }
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE ViT EM LOTE ATIVADO (SÓ F1-MACRO CONTA)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        unfreeze    = exp["unfreeze"]
        batch       = exp.get("batch", BATCH_SIZE_DEFAULT)
        lr          = exp.get("lr", LR_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)
        descricao   = exp["descricao"]
        
        loss_details = f"{loss_type.upper()} (a={alpha_focal}, g={gamma_focal})" if loss_type == "focal" else "WEIGHTED CE"
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] -> {descricao}")
        print(f"   ➔ LOSS:     {loss_details}")
        print(f"   ➔ LR:       {lr:.2e} | BATCH: {batch} | UNFREEZE: {unfreeze}")
        print("-" * 60)
        
        if not os.path.exists(DATA_DIR_DEFAULT):
            print(f"❌ Dataset {DATA_DIR_DEFAULT} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        
        try:
            # Despacha as configurações da rodada diretamente para o train.py
            pasta_output_run, f1_macro_final = run_training(
                data_dir=DATA_DIR_DEFAULT,
                model_name=MODEL_NAME,
                epochs=EPOCHS,
                batch_size=batch,
                lr=lr,
                weight_decay=WEIGHT_DECAY,
                lr_scheduler=LR_SCHEDULER,
                loss_type=loss_type,
                label_smoothing=LABEL_SMOOTHING,
                alpha_focal=alpha_focal,
                gamma_focal=gamma_focal,
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                unfreeze_blocks=unfreeze
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"UNFREEZE={unfreeze} | LOSS={loss_type.upper()} | BS={batch}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min",
                "f1_macro": f1_macro_final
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
            
        print("\n" + "="*70 + "\n")

    # ============================================================
    # RELATÓRIO CONSOLIDADO DO PIPELINE (SAÍDA SSH)
    # ============================================================
    print("\n" + "=" * 80)
    print("🏁 RESUMO FINAL DO PIPELINE VIT (COMPARAÇÃO EM LOTE):")
    print("=" * 80)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']} | Test F1-Macro: {run['f1_macro']:.4f}")
        if run['path'] != "N/A":
            print(f"    └── Resultados em: {run['path']}")
    print("=" * 80)