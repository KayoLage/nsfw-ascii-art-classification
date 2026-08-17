# ResNet/main.py

import os
import sys
import json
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
from utils import aggregate_cv_metrics  # 🟢 Agregador de métricas da validação cruzada K-Fold

# ============================================================
# CONFIGURAÇÕES DE FALLBACK (PARÂMETROS GLOBAIS)
# ============================================================
EPOCHS          = 150
WARMUP_EPOCHS   = 5
LR_DEFAULT      = 5e-5
WEIGHT_DECAY    = 5e-2
PATIENCE        = 40
ALPHA_FOCAL     = 0.25
GAMMA_FOCAL     = 2.0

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
CROPPING          = (0.5, 0.10)   # Tupla customizada: (probabilidade, intensidade)
P_ERASING_GLOBAL  = 0.20          # Ativando o nosso apagador binário customizado (P&B)
P_ROTATE_GLOBAL   = 0.50          # Probabilidade global de rotação discreta de 90°
P_LEVELS_GLOBAL   = 0.30
P_EXPOSURE_GLOBAL = 0.30
# ============================================================= #

EXPERIMENTOS = [

    {
        "model_name": "resnet50",
        "unfreeze": -1,
        "batch": 32,
        "lr": 5e-4,
        "img_res": 224,
        "loss_type": "ce",
    },

    {
        "model_name": "mobilenet_v3_large",
        "unfreeze": -1,
        "batch": 32,
        "lr": 3e-4,  # confirmado com os hiperparâmetros originais do artigo (não é 5e-4 do ResNet50)
        "img_res": 224,
        "loss_type": "ce",
    },

]

# Restringe a EXPERIMENTOS a um único model_name, no mesmo padrão do CV_N_FOLDS:
# útil para retreinar apenas um modelo (ex.: depois de corrigir um hiperparâmetro
# de um deles) sem reprocessar o outro, que já é determinístico (seed fixa) e não
# mudou. Sem a env var, roda a lista inteira como sempre.
_SOMENTE_MODELO = os.environ.get("CV_SOMENTE_MODELO")
if _SOMENTE_MODELO:
    EXPERIMENTOS = [e for e in EXPERIMENTOS if e["model_name"] == _SOMENTE_MODELO]
    if not EXPERIMENTOS:
        raise SystemExit(f"❌ CV_SOMENTE_MODELO='{_SOMENTE_MODELO}' não bate com nenhum model_name em EXPERIMENTOS.")

if __name__ == "__main__":
    print("============================================================")
    print("🤖 PIPELINE MULTI-ARQUITETURA EM LOTE ACTIVATED (SIBGRAPI 2026)")
    print(f"📋 Total de experimentos agendados: {len(EXPERIMENTOS)} | Folds por experimento: {N_FOLDS}")
    print("============================================================")

    # seta seed global
    set_global_seed()

    reports_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../reports"))
    os.makedirs(reports_dir, exist_ok=True)

    historico_runs = []

    for idx, exp in enumerate(EXPERIMENTOS, start=1):
        model_name  = exp["model_name"]
        unfreeze    = exp["unfreeze"]
        batch       = exp["batch"]
        lr          = exp.get("lr", LR_DEFAULT)
        img_res     = exp["img_res"]
        loss_type   = exp["loss_type"]

        res   = (img_res, img_res)
        unfreeze_str = "FULL BACKBONE (-1)" if unfreeze == -1 else f"{unfreeze} BLOCK(S)"

        fold_metrics = []

        # Nome único da varredura, calculado UMA vez antes do laço para que os
        # N_FOLDS folds deste experimento caiam todos na mesma pasta
        # runs/<modelo>/runs_<timestamp>_<k>folds/.
        run_group = f"runs_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{N_FOLDS}folds"
        print(f"📁 Varredura de CV agrupada em: runs/{model_name}/{run_group}/")

        for fold in range(N_FOLDS):
            current_dataset_path = CV_DATASET_TEMPLATE.format(fold=fold)

            print(f"\n⚡ [EXP {idx}/{len(EXPERIMENTOS)} | FOLD {fold + 1}/{N_FOLDS}] CONFIG:")
            print(f"   ➔ MODELO: {model_name.upper()} | RES: {img_res}x{img_res} | UNFREEZE: {unfreeze_str}")
            print(f"   ➔ AUGS FIXAS: Rot90 p={P_ROTATE_GLOBAL} | Crop={CROPPING} | Scale={SCALE_GLOBAL} | Levels p={P_LEVELS_GLOBAL} | Exposure p={P_EXPOSURE_GLOBAL} | Erase={P_ERASING_GLOBAL}")
            print(f"   ➔ PASTA DO DATASET: {current_dataset_path}")
            print("-" * 60)

            if not os.path.exists(current_dataset_path):
                print(f"❌ Dataset {current_dataset_path} não encontrado (rode prepare_data/prepare_kfold_data.py). Pulando fold.")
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
                    scale=SCALE_GLOBAL,
                    p_erase=P_ERASING_GLOBAL,
                    hflip_p=H_FLIP_GLOBAL,
                    vflip_p=V_FLIP_GLOBAL,
                    rotate_p=P_ROTATE_GLOBAL,
                    crop_p=CROPPING,
                    loss_type=loss_type,
                    alpha_focal=ALPHA_FOCAL,
                    gamma_focal=GAMMA_FOCAL,
                    res=res,
                    p_levels=P_LEVELS_GLOBAL,
                    p_exposure=P_EXPOSURE_GLOBAL,
                    fold=fold,
                    run_group=run_group
                )

                print(f"\n🔍 [TESTE] Iniciando avaliação definitiva pós-treino completo (fold {fold})...")
                f1_macro_teste = run_evaluation(
                    run_path=pasta_output_run,
                    dataset_path=current_dataset_path,
                    model_name=model_name,
                    loss_type=loss_type,
                    res=res,
                    target_threshold=0.5
                )

                with open(os.path.join(pasta_output_run, "test_metrics.json"), "r", encoding="utf-8") as f:
                    fold_metrics.append({**json.load(f), "fold": fold})

                duracao = (time.time() - t_inicio) / 60
                historico_runs.append({
                    "status": "Sucesso ✅",
                    "config": f"MODEL={model_name.upper()} | RES={img_res} | UNF={unfreeze_str} | FOLD={fold}",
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
                        "config": f"MODEL={model_name.upper()} | RES={img_res} | FOLD={fold}",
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
                                res=res,
                                target_threshold=0.5
                            )
                            with open(os.path.join(pasta_output_run, "test_metrics.json"), "r", encoding="utf-8") as f:
                                fold_metrics.append({**json.load(f), "fold": fold})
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
                        "config": f"MODEL={model_name.upper()} | RES={img_res} | UNF={unfreeze_str} | FOLD={fold}",
                        "path": pasta_output_run,
                        "tempo": f"{duracao:.1f} min",
                        "f1_macro": f1_macro_teste
                    })

                torch.cuda.empty_cache()
                print("\n⏩ Avançando para o próximo fold/experimento agendado na fila...")
                time.sleep(2)
                continue

            except Exception as e:
                print(f"\n[ERRO NO EXPERIMENTO]: {e}")
                historico_runs.append({
                    "status": f"Erro ❌ ({type(e).__name__})",
                    "config": f"MODEL={model_name.upper()} | RES={img_res} | FOLD={fold}",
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
            cv_summary["run_group_dir"] = os.path.abspath(f"runs/{model_name}/{run_group}")
            cv_path = os.path.join(reports_dir, f"test_metrics_{model_name}_cv.json")
            with open(cv_path, "w", encoding="utf-8") as f:
                json.dump(cv_summary, f, indent=4, ensure_ascii=False)

            print(f"\n📊 [CV] {model_name.upper()} — {len(fold_metrics)}/{N_FOLDS} folds concluídos:")
            print(f"   F1-Macro:  {cv_summary['f1_macro_mean']:.4f} ± {cv_summary['f1_macro_std']:.4f}")
            print(f"   Accuracy:  {cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}")
            print(f"   💾 Resumo salvo em: {cv_path}")
        else:
            print(f"\n⚠️ [CV] Nenhum fold concluído com sucesso para {model_name.upper()}. Resumo não gerado.")

    print("\n" + "=" * 80)
    print("🏁 RESUMO FINAL DAS RODADAS EM LOTE (RESNET/MOBILENET SIBGRAPI):")
    print("=" * 80)
    for run in historico_runs:
        f1_str = f" | Test F1-Macro: {run['f1_macro']:.4f}" if "f1_macro" in run else ""
        print(f"🔹 {run['config']} -> {run['status']} | Tempo: {run['tempo']}{f1_str}")
        if run['path'] != "N/A":
            print(f"   └── Salvo em: {run['path']}")
    print("=" * 80)
