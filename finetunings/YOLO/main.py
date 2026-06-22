# main.py
import os
import sys

# Garante que o Python encontre o utils.py localizado na pasta pai (finetunings/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
from datetime import datetime
from train import run_training

# ============================================================
# CONFIGURAÇÕES PADRÃO (VALORES DE FALLBACK)
# ============================================================
MODELO_BASE     = "../../yolo26x-cls.pt"
EPOCHS          = 150
WARMUP_EPOCHS   = 5
OPTIMIZER       = "AdamW"
LR0_DEFAULT     = 3e-5        # Fallback se não definido no experimento
LRF             = 1e-7
PATIENCE        = 40
WEIGHT_DECAY    = 5e-2
MOMENTUM        = 0.9
LABEL_SMOOTHING = 0

# 📋 FILA DE EXPERIMENTOS DINÂMICOS
# Você pode variar qualquer hiperparamâmetro por dicionário individual
EXPERIMENTOS = [
    {
        "imgsz": 224, 
        "freeze": 2, 
        "batch": 32, 
        "lr0": 3e-5, 
        "loss_type": "focal", 
        "alpha_focal": 0.80, 
        "gamma_focal": 2.0
    },
    {
        "imgsz": 224, 
        "freeze": 2, 
        "batch": 64, 
        "lr0": 5e-5, 
        "loss_type": "ce"
    }
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE EM LOTE ATIVADO (MONITORAMENTO TOTAL DE LOSSES)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        # 1. Extração dinâmica com fallback automático para as globais
        imgsz        = exp["imgsz"]
        freeze       = exp["freeze"]
        batch        = exp.get("batch", 32)
        lr0          = exp.get("lr0", LR0_DEFAULT)
        loss_type    = exp.get("loss_type", "focal")
        alpha_focal  = exp.get("alpha_focal", 0.80)
        gamma_focal  = exp.get("gamma_focal", 2.0)
        
        # String formatada para organizar os logs do terminal atual
        loss_details = f"{loss_type.upper()} (a={alpha_focal}, g={gamma_focal})" if loss_type == "focal" else "WEIGHTED CE"
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] RANGER CONFIG:")
        print(f"   ➔ LOSS:  {loss_details}")
        print(f"   ➔ LR0:   {lr0:.2e} | BATCH: {batch} | IMGSZ: {imgsz} | FREEZE: {freeze}")
        print("-" * 60)
        
        DATASET_RAIZ = f"../../dataset_yolo_res{imgsz}"
        
        if not os.path.exists(DATASET_RAIZ):
            print(f"❌ Dataset {DATASET_RAIZ} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        
        try:
            # 2. Repassando as variáveis locais atualizadas para o train.py
            pasta_output_run = run_training(
                dataset_path=DATASET_RAIZ,
                modelo_base=MODELO_BASE,
                epochs=EPOCHS,
                warmup_epochs=WARMUP_EPOCHS,
                imgsz=imgsz,
                batch=batch,           # Dinâmico
                weight_decay=WEIGHT_DECAY,
                momentum=MOMENTUM,
                optimizer=OPTIMIZER,
                lr0=lr0,               # Dinâmico
                lrf=LRF,
                patience=PATIENCE,
                freeze=freeze,
                label_smoothing=LABEL_SMOOTHING,
                loss_type=loss_type,   # Dinâmico (Injetado no Custom Trainer)
                alpha_focal=alpha_focal, # Dinâmico
                gamma_focal=gamma_focal  # Dinâmico
            )
            
            duracao = (time.time() - t_inicio) / 60
            
            # Salva o resumo detalhado para o relatório final do terminal
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"LOSS={loss_type.upper()} | LR={lr0:.2e} | BS={batch} | IMGSZ={imgsz}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min"
            })
            
        except Exception as e:
            print(f"\n💥 [ERRO FATAL NA RODADA]: {e}")
            historico_runs.append({
                "status": f"Erro ❌ ({type(e).__name__})",
                "config": f"LOSS={loss_type.upper()} | LR={lr0:.2e} | BS={batch}",
                "path": "N/A",
                "tempo": "N/A"
            })
            import torch
            torch.cuda.empty_cache()
            continue

    # ============================================================
    # RELATÓRIO CONSOLIDADO DAS RODADAS (TELA SSH)
    # ============================================================
    print("\n" + "=" * 75)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (MÉTRICAS DA SIBGRAPI):")
    print("=" * 75)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}")
        if run['path'] != "N/A":
            print(f"    └── Pasta: {run['path']}")
    print("=" * 75)