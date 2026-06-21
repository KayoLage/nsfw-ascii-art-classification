# main.py

import os
import time
from train import run_training

# ============================================================
# CONFIGURAÇÕES PADRÃO (VALORES DE FALLBACK)
# ============================================================
DATASET_PATH    = "../../dataset_resnet"
EPOCHS          = 200
WARMUP_EPOCHS   = 5
LR_DEFAULT      = 1e-4
WEIGHT_DECAY    = 5e-2
PATIENCE        = 40
LABEL_SMOOTHING = 0
DYNAMIC_JITTER  = 0.15

# Augmentations geométricas (0.0 para manter a integridade estrutural da ASCII art)
P_NEGATIVE      = 0.0
P_CROP          = 0.0
MIN_SCALE_CROP  = 1.0

EXPERIMENTOS = [
    {
        "model_name": "resnet50", 
        "unfreeze": 2, 
        "batch": 32, 
        "lr": 5e-5,
        "loss_type": "focal", 
        "alpha_focal": 0.80, 
        "gamma_focal": 2.0
    },
    {
        "model_name": "resnet50", 
        "unfreeze": 2, 
        "batch": 32, 
        "lr": 5e-5, 
        "loss_type": "ce"
    }
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE RESNET EM LOTE ATIVADO (SÓ F1-MACRO CONTA)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        model_name  = exp["model_name"]
        unfreeze    = exp["unfreeze"]
        batch       = exp["batch"]
        lr          = exp.get("lr", LR_DEFAULT)
        loss_type   = exp.get("loss_type", "focal")
        alpha_focal = exp.get("alpha_focal", 0.80)
        gamma_focal = exp.get("gamma_focal", 2.0)
        
        # Formata os detalhes da Loss para o log do terminal
        loss_details = f"{loss_type.upper()} (a={alpha_focal}, g={gamma_focal})" if loss_type == "focal" else "WEIGHTED CE"
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] RANGER CONFIG:")
        print(f"   ➔ MODELO: {model_name.upper()} | LOSS: {loss_details}")
        print(f"   ➔ LR:     {lr:.2e} | BATCH: {batch} | UNFREEZE: {unfreeze}")
        print("-" * 60)
        
        if not os.path.exists(DATASET_PATH):
            print(f"❌ Dataset {DATASET_PATH} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        
        try:
            # Despacha os parâmetros dinâmicos de perda direto para o orquestrador do train.py
            pasta_output_run = run_training(
                dataset_path=DATASET_PATH,
                model_name=model_name,
                epochs=EPOCHS,
                warmup_epochs=WARMUP_EPOCHS,
                batch_size=batch,
                lr=lr,
                weight_decay=WEIGHT_DECAY,
                patience=PATIENCE,
                unfreeze_layers=unfreeze,
                label_smoothing=LABEL_SMOOTHING,
                dynamic_jitter=DYNAMIC_JITTER,
                p_negative=P_NEGATIVE,
                p_crop=P_CROP,
                min_scale_crop=MIN_SCALE_CROP,
                loss_type=loss_type,
                alpha_focal=alpha_focal,
                gamma_focal=gamma_focal
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"MODEL={model_name.upper()} | LOSS={loss_type.upper()} | BS={batch} | LR={lr:.2e}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min"
            })
            
        except Exception as e:
            print(f"\n💥 [ERRO NO EXPERIMENTO]: {e}")
            historico_runs.append({
                "status": f"Erro ❌ ({type(e).__name__})",
                "config": f"MODEL={model_name.upper()} | LOSS={loss_type.upper()}",
                "path": "N/A",
                "tempo": "N/A"
            })
            import torch
            torch.cuda.empty_cache()
            continue

    # ============================================================
    # RELATÓRIO CONSOLIDADO DO PIPELINE (SAÍDA SSH)
    # ============================================================
    print("\n" + "=" * 75)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (RESNET SIBGRAPI):")
    print("=" * 75)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}")
        if run['path'] != "N/A":
            print(f"    └── Salvo em: {run['path']}")
    print("=" * 75)