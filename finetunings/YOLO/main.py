# main.py
import os
import time
from train import run_training

# ==============================================================================
# HIPERPARAMETROS FIXOS (COMPARTILHADOS)
# ==============================================================================
MODELO_BASE   = "../../yolo26x-cls.pt"
EPOCHS        = 200
WARMUP_EPOCHS = 5
OPTIMIZER     = "AdamW"
LR0           = 5e-4
LRF           = 1e-3
PATIENCE      = 40
WEIGHT_DECAY  = 5e-2
MOMENTUM      = 0.9

# ==============================================================================
# GRADE DE EXPERIMENTOS (DEFINIÇÃO EXPLÍCITA)
# Ajuste do BATCH cuidadosamente para a sua GPU
# ==============================================================================
EXPERIMENTOS = [
    {"imgsz": 224, "freeze": 0, "batch": 32},
    {"imgsz": 224, "freeze": 2, "batch": 32},
    {"imgsz": 224, "freeze": 4, "batch": 32},
    {"imgsz": 1024, "freeze": 6, "batch": 28},
    {"imgsz": 1024, "freeze": 2, "batch": 28},
    {"imgsz": 1024, "freeze": 4, "batch": 28},
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 INICIANDO PIPELINE DE EXPERIMENTOS EM LOTE (BATCH RUNNER)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        imgsz = exp["imgsz"]
        freeze = exp["freeze"]
        batch = exp["batch"]
        
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] Rodando: IMGSZ={imgsz} | FREEZE={freeze} | BATCH={batch}")
        print("-" * 60)
        
        DATASET_RAIZ = f"../../dataset_yolo_res{imgsz}"
        
        # Garante que o dataset correspondente existe antes de iniciar
        if not os.path.exists(DATASET_RAIZ):
            print(f"❌ Erro: Dataset {DATASET_RAIZ} não encontrado. Pulando este experimento.")
            continue
            
        t_inicio = time.time()
        
        try:
            # 🪐 NOTA: O run_training agora já gerencia e executa internamente 
            # o treino, calibração e teste de AMBAS as estratégias (A e B).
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
                "status": "Erro ❌)",
                "config": f"IMGSZ={imgsz} | FREEZE={freeze}",
                "path": "N/A",
                "tempo": "N/A"
            })
            # Limpa cache do PyTorch para não comprometer a próxima rodada da fila
            import torch
            torch.cuda.empty_cache()
            continue

    # ==============================================================================
    # RELATÓRIO FINAL DE EXECUÇÃO
    # ==============================================================================
    print("\n" + "=" * 65)
    print("🏁 PIPELINE DE EXPERIMENTOS FINALIZADO! RESUMO DAS RODADAS:")
    print("=" * 65)
    for run in historico_runs:
        print(f"🔹 {run['config']} -> Status: {run['status']} | Tempo: {run['tempo']}")
        if run['path'] != "N/A":
            print(f"    └── Última run salva em: {run['path']}")
    print("=" * 65)