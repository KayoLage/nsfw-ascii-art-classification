# main.py

import os
import time
from train import run_training

MODELO_BASE   = "../../yolo26x-cls.pt"
EPOCHS        = 1
WARMUP_EPOCHS = 5
OPTIMIZER     = "AdamW"
LR0           = 5e-4
LRF           = 1e-3
PATIENCE      = 40
WEIGHT_DECAY  = 5e-2
MOMENTUM      = 0.9

EXPERIMENTOS = [
    {"imgsz": 224, "freeze": 0, "batch": 32},
    #{"imgsz": 224, "freeze": 2, "batch": 32},
    #{"imgsz": 224, "freeze": 4, "batch": 32},
    #{"imgsz": 1024, "freeze": 6, "batch": 28},
    #{"imgsz": 1024, "freeze": 2, "batch": 28},
    #{"imgsz": 1024, "freeze": 4, "batch": 28},
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE EM LOTE ATIVADO (SÓ F1-MACRO CONTA)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        imgsz = exp["imgsz"]
        freeze = exp["freeze"]
        batch = exp["batch"]
        
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] RANGER: IMGSZ={imgsz} | FREEZE={freeze} | BATCH={batch}")
        print("-" * 60)
        
        DATASET_RAIZ = f"../../dataset_yolo_res{imgsz}"
        
        if not os.path.exists(DATASET_RAIZ):
            print(f"❌ Dataset {DATASET_RAIZ} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        
        try:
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
                lr0=LR0,
                lrf=LRF,
                patience=PATIENCE,
                freeze=freeze
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"IMGSZ={imgsz} | FREEZE={freeze}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min"
            })
            
        except Exception as e:
            print(f"\n💥 [ERRO]: {e}")
            historico_runs.append({
                "status": "Erro ❌",
                "config": f"IMGSZ={imgsz} | FREEZE={freeze}",
                "path": "N/A",
                "tempo": "N/A"
            })
            import torch
            torch.cuda.empty_cache()
            continue

    print("\n" + "=" * 65)
    print("🏁 RESUMO FINAL DAS RODADAS (FOCO F1-MACRO):")
    print("=" * 65)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> {run['status']} | {run['tempo']}")
        if run['path'] != "N/A":
            print(f"    └── Salvo em: {run['path']}")
    print("=" * 65)