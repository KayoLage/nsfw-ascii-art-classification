# ResNet/main.py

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

from train import run_training
from test import run_evaluation
from set_global_seed import set_global_seed  # 🟢 Importação do motor de sementes centralizado

# ============================================================
# CONFIGURAÇÕES DE FALLBACK (PARÂMETROS GLOBAIS)
# ============================================================
EPOCHS          = 150
WARMUP_EPOCHS   = 5
LR_DEFAULT      = 5e-5
WEIGHT_DECAY    = 5e-2
PATIENCE        = 40
LABEL_SMOOTHING = 0
DYNAMIC_JITTER  = 0.15
alpha_focal     = 0.25
gamma_focal     = 2.0

# ======= HIPERPARÂMETROS GLOBAIS DE AUMENTAÇÃO (AUGS) ======= #
H_FLIP_GLOBAL     = 0.50
V_FLIP_GLOBAL     = 0.50
SCALE_GLOBAL      = 0.10
CROPPING          = (0.5, 0.10)   # Tupla customizada: (probabilidade, intensidade)
P_ERASING_GLOBAL  = 0.20          # Ativando o nosso apagador binário customizado (P&B)
P_ROTATE_GLOBAL   = 0.50          # Probabilidade global de rotação discreta de 90°
P_LEVELS_GLOBAL   = 0.30
P_EXPOSURE_GLOBAL = 0.30
TRANSLATE         = 0.00
# ============================================================= #

# Grade de experimentos variando o nível de tunabilidade para ASCII Art
EXPERIMENTOS = [
    # --------------------------------------------------------
    # MOBILENET V3 LARGE
    # --------------------------------------------------------
    {
        "model_name": "mobilenet_v3_large", 
        "unfreeze": -1,              # TREINO COMPLETO (Ideal para adaptar filtros a traços de caracteres)
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 224
    },
    {
        "model_name": "mobilenet_v3_large", 
        "unfreeze": -1, 
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 1024
    },
    {
        "model_name": "mobilenet_v3_large", 
        "unfreeze": 4,               # Fine-tuning profundo das camadas superiores
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 224
    },
    {
        "model_name": "mobilenet_v3_large", 
        "unfreeze": 8, 
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 224
    },
    {
        "model_name": "mobilenet_v3_large", 
        "unfreeze": 1,               # Apenas a camada de classificação (Feature Extractor puro)
        "batch": 32, 
        "lr": 1e-4, 
        "img_res": 224
    },

    # --------------------------------------------------------
    # RESNET 50
    # --------------------------------------------------------
    {
        "model_name": "resnet50", 
        "unfreeze": 2,              # Descongela layer4 e layer3
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 224
    },
    {
        "model_name": "resnet50", 
        "unfreeze": 2, 
        "batch": 32, 
        "lr": 5e-5,
        "img_res": 1024
    }
]

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE MULTI-ARQUITETURA EM LOTE ACTIVATED (SIBGRAPI 2026)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)}")
    print("============================================================")
    
    # seta seed global
    set_global_seed()

    historico_runs = []
    
    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        model_name  = exp["model_name"]
        unfreeze    = exp["unfreeze"]
        batch       = exp["batch"]
        lr          = exp.get("lr", LR_DEFAULT)
        img_res     = exp["img_res"]
        
        fixed_res   = (img_res, img_res)
        current_dataset_path = f"../../dataset_res{img_res}"
        
        unfreeze_str = "FULL BACKBONE (-1)" if unfreeze == -1 else f"{unfreeze} BLOCK(S)"
        
        print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)}] RANGER CONFIG:")
        print(f"   ➔ MODELO: {model_name.upper()} | RES: {img_res}x{img_res} | UNFREEZE: {unfreeze_str}")
        print(f"   ➔ AUGS FIXAS: Rot90 p={P_ROTATE_GLOBAL} | Crop={CROPPING} | Scale={SCALE_GLOBAL} | Levels p={P_LEVELS_GLOBAL} | Exposure p={P_EXPOSURE_GLOBAL} | Erase={P_ERASING_GLOBAL}")
        print(f"   ➔ PASTA DO DATASET: {current_dataset_path}")
        print("-" * 60)
        
        if not os.path.exists(current_dataset_path):
            print(f"❌ Dataset {current_dataset_path} não encontrado. Pulando.")
            continue
            
        t_inicio = time.time()
        pasta_output_run = "N/A"
        
        try:
            pasta_output_run = run_training(
                dataset_path=current_dataset_path,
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
                translate=TRANSLATE,
                scale=SCALE_GLOBAL,
                p_erase=P_ERASING_GLOBAL,
                hflip_p=H_FLIP_GLOBAL,
                vflip_p=V_FLIP_GLOBAL,
                rotate_p=P_ROTATE_GLOBAL,  
                crop_p=CROPPING,      
                loss_type="focal",
                alpha_focal=alpha_focal,
                gamma_focal=gamma_focal,
                fixed_resolution=fixed_res,
                p_levels=P_LEVELS_GLOBAL,
                p_exposure=P_EXPOSURE_GLOBAL
                # 🟢 Parâmetro de semente manual removido completamente!
            )
            
            print(f"\n🔍 [TESTE] Iniciando avaliação definitiva pós-treino completo...")
            f1_macro_teste = run_evaluation(
                run_path=pasta_output_run,
                dataset_path=current_dataset_path,
                model_name=model_name,
                loss_type="focal",
                fixed_resolution=fixed_res,
                target_threshold=0.5
            )
            
            duracao = (time.time() - t_inicio) / 60
            historico_runs.append({
                "status": "Sucesso ✅",
                "config": f"MODEL={model_name.upper()} | RES={img_res} | UNF={unfreeze_str}",
                "path": pasta_output_run,
                "tempo": f"{duracao:.1f} min",
                "f1_macro": f1_macro_teste
            })
            
        except KeyboardInterrupt:
            print("\n\n🛑 [INTERRUPÇÃO] Ctrl+C detectado pelo usuário!")
            duracao = (time.time() - t_inicio) / 60
            
            if pasta_output_run == "N/A" or not os.path.exists(pasta_output_run):
                print("⚠️ O treinamento foi interrompido antes da inicialização do diretório de checkpoints. Pulando teste.")
                historico_runs.append({
                    "status": "Interrompido 🛑 (Sem pesos)",
                    "config": f"MODEL={model_name.upper()} | RES={img_res}",
                    "path": "N/A",
                    "tempo": f"{duracao:.1f} min",
                    "f1_macro": 0.0
                })
            else:
                checkpoint_file = os.path.join(pasta_output_run, f"best_model_{model_name}.pth")
                if os.path.exists(checkpoint_file):
                    print(f"📦 Checkpoint parcial localizado em: {checkpoint_file}")
                    print("⚡ Forçando execução imediata do script de avaliação com o melhor modelo gerado até aqui...")
                    try:
                        f1_macro_teste = run_evaluation(
                            run_path=pasta_output_run,
                            dataset_path=current_dataset_path,
                            model_name=model_name,
                            loss_type="focal",
                            fixed_resolution=fixed_res,
                            target_threshold=0.5
                        )
                        status_str = "Interrompido 🛑 (Avaliado)"
                    except Exception as eval_err:
                        print(f"❌ Falha ao rodar avaliação do modelo parcial: {eval_err}")
                        f1_macro_teste = 0.0
                        status_str = "Interrompido 🛑 (Falha Avaliação)"
                else:
                    print("⚠️ Nenhum arquivo .pth foi salvo ainda (provavelmente interrompido na época 1).")
                    f1_macro_teste = 0.0
                    status_str = "Interrompido 🛑 (Sem pesos)"
                
                historico_runs.append({
                    "status": status_str,
                    "config": f"MODEL={model_name.upper()} | RES={img_res} | UNF={unfreeze_str}",
                    "path": pasta_output_run,
                    "tempo": f"{duracao:.1f} min",
                    "f1_macro": f1_macro_teste
                })
            
            torch.cuda.empty_cache()
            print("\n⏩ Avançando para o próximo experimento agendado na fila...")
            time.sleep(2)
            continue

        except Exception as e:
            print(f"\n[ERRO NO EXPERIMENTO]: {e}")
            historico_runs.append({
                "status": f"Erro ❌ ({type(e).__name__})",
                "config": f"MODEL={model_name.upper()} | RES={img_res}",
                "path": "N/A",
                "tempo": "N/A",
                "f1_macro": 0.0
            })
            torch.cuda.empty_cache()
            continue

    print("\n" + "=" * 80)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (RESNET/MOBILENET SIBGRAPI):")
    print("=" * 80)
    for run in historico_runs:
        f1_str = f" | Test F1-Macro: {run['f1_macro']:.4f}" if "f1_macro" in run else ""
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}{f1_str}")
        if run['path'] != "N/A":
            print(f"   └── Salvo em: {run['path']}")
    print("=" * 80)