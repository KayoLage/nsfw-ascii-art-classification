# main.py
import os
import time
from train import run_training
from evaluate import run_evaluation

# ==============================================================================
# HIPERPARAMETROS FIXOS (COMPARTILHADOS)
# ==============================================================================
MODELO_BASE   = "../../yolo26x-cls.pt"
EPOCHS        = 1
WARMUP_EPOCHS = 5
OPTIMIZER     = "AdamW"
LR0           = 5e-4
LRF           = 1e-3
PATIENCE      = 40
WEIGHT_DECAY  = 5e-2
MOMENTUM      = 0.9

# ==============================================================================
# GRADE DE EXPERIMENTOS (DEFINIÇÃO EXPLÍCITA)
# Ajuste do BATCH cuidadosamente para não clipar os 24GB da RTX 4090
# ==============================================================================
EXPERIMENTOS = [
    # --- Rodadas em Baixa Resolução --- #
    #{"imgsz": 224, "freeze": 0, "batch": 64},
    #{"imgsz": 224, "freeze": 2, "batch": 64},
    

    # --- Rodadas em Alta Resolução --- #
    {"imgsz": 1024, "freeze": 6, "batch": 24},
    #{"imgsz": 1024, "freeze": 4, "batch": 20},
    #{"imgsz": 1024, "freeze": 2, "batch": 16},
    #{"imgsz": 1024, "freeze": 0, "batch": 12},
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
        DATASET_TESTE = os.path.join(DATASET_RAIZ, "test")
        
        # Garante que o dataset correspondente existe antes de iniciar
        if not os.path.exists(DATASET_RAIZ):
            print(f"❌ Erro: Dataset {DATASET_RAIZ} não encontrado. Pulando este experimento.")
            continue
            
        t_inicio = time.time()
        
        try:
            # 1. Executa o Treinamento Customizado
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
            
            # 2. Executa a Avaliação no Split de Teste
            run_evaluation(
                run_path=pasta_output_run,
                dataset_test_path=DATASET_TESTE,
                imgsz=imgsz
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"IMGSZ={imgsz} | FREEZE={freeze}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min"
            })
            
        except Exception as e:
            print(f"\n💥 OBRIGADO POR QUEDAR NO EXP {idx}: Erro reportado: {e}")
            historico_runs.append({
                "status": "Falhou ❌ (Possível OOM/Erro)",
                "config": f"IMGSZ={imgsz} | FREEZE={freeze}",
                "path": "N/A",
                "tempo": "N/A"
            })
            # Limpa cache do PyTorch para tentar salvar o próximo experimento da fila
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
            print(f"   └── Salvo em: {run['path']}")
    print("=" * 65)