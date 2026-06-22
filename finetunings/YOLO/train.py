# train.py
import os
import random
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from custom_yolo import WeightedClassificationTrainer
from evaluate import run_evaluation

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_training(dataset_path="../../dataset_yolo_res224", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, warmup_epochs=3, weight_decay=5e-4, momentum=0.937, 
                 imgsz=224, batch=64, optimizer="AdamW", lr0=5e-4, lrf=1e-2, 
                 freeze=None, patience=40, label_smoothing=0.1,
                 loss_type="focal", alpha_focal=0.80, gamma_focal=2.0):

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "="*80)
    print(f"🚀 INICIANDO TREINO YOLO - CONFIGURAÇÃO DE LOSS: {loss_type.upper()}")
    print("="*80 + "\n")

    set_seed(42)
    
    # Injeção das propriedades na classe do Trainer antes do disparo
    WeightedClassificationTrainer.loss_type = loss_type
    WeightedClassificationTrainer.alpha_focal = alpha_focal
    WeightedClassificationTrainer.gamma_focal = gamma_focal

    run_name = f"run_{curr_time_data}_{model_version}_freeze{freeze}_res{imgsz}_loss_{loss_type}"
    if loss_type == "focal":
        run_name += f"_a{alpha_focal}_g{gamma_focal}"
    if label_smoothing != 0:
        run_name += f"_lbSmooth{label_smoothing}"

    model = YOLO(modelo_base)
    
    model.train(
        data=dataset_path,
        project=os.path.abspath("runs"),  
        name=run_name,
        device=0,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        warmup_epochs=warmup_epochs,
        cos_lr=True,
        weight_decay=weight_decay,
        momentum=momentum,
        trainer=WeightedClassificationTrainer, 
        workers=8,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        patience=patience,
        freeze=freeze,
        label_smoothing=label_smoothing, 
        
        # Augmentations geométricas seguras
        fliplr=0.0, flipud=0.0, translate=0.1, degrees=0.0, scale=0.15, erasing=0.2,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, auto_augment=None,
    )

    # Coleta os caminhos do diretório da run atual antes de matar o objeto
    run_save_dir = Path(model.trainer.save_dir)
    csv_path = Path(model.trainer.csv)
    
    # Resgata o histórico bruto acumulado na memória pelo nosso Custom Trainer e Validator
    custom_train_losses = getattr(model.trainer, "custom_train_losses", [])
    custom_val_losses = getattr(model.trainer, "custom_val_losses", [])

    # ==============================================================================
    # PROCESSO SEGURO DE PLOTAGEM GRÁFICA (LOSS E F1-MACRO EVOLUTION)
    # ==============================================================================
    if csv_path.exists():
        try:
            df_yolo = pd.read_csv(csv_path)
            df_yolo.columns = df_yolo.columns.str.strip()
            total_epochs = len(df_yolo)
            
            # ─── 1. GRÁFICO DE LOSS UNIFICADO (TREINO X VALIDAÇÃO) ───
            if custom_train_losses:
                print(f"🖼️  Gerando gráfico científico de loss unificado...")
                steps_per_epoch = len(custom_train_losses) // total_epochs
                if steps_per_epoch == 0: steps_per_epoch = 1
                
                train_loss_epochs = [
                    np.mean(custom_train_losses[i * steps_per_epoch : (i + 1) * steps_per_epoch])
                    for i in range(total_epochs)
                ]
                
                available_epochs_loss = min(len(train_loss_epochs), len(custom_val_losses))
                
                if available_epochs_loss > 0:
                    epochs_axis = np.arange(1, available_epochs_loss + 1)
                    plt.figure(figsize=(10, 6))
                    plt.plot(epochs_axis, train_loss_epochs[:available_epochs_loss], label="Nossa Loss de Treino", color="#1f77b4", linewidth=2)
                    plt.plot(epochs_axis, custom_val_losses[:available_epochs_loss], label="Nossa Loss de Validação", color="#d62728", marker="o", markersize=4, linewidth=2)
                    plt.xlabel("Épocas", fontsize=12)
                    plt.ylabel("Valor da Perda (Loss)", fontsize=12)
                    plt.title(f"Curva de Aprendizado Customizada ({loss_type.upper()})", fontsize=14, fontweight="bold")
                    plt.legend(fontsize=11)
                    plt.grid(True, linestyle="--", alpha=0.5)
                    plt.savefig(run_save_dir / "results_loss_custom.png", dpi=300, bbox_inches="tight")
                    plt.close()
                    print("✅ [SUCESSO] Gráfico 'results_loss_custom.png' salvo.")

            # ─── 2. GRÁFICO HISTÓRICO DE F1-MACRO UNIVERSAL (NOVO!) ───
            # Extrai a métrica injetada pelo nosso validador direto do arquivo CSV consolidado do YOLO
            f1_macro_column = "metrics/f1_macro"
            if f1_macro_column in df_yolo.columns:
                print(f"🖼️  Gerando gráfico histórico de F1-Macro Universal...")
                f1_scores = df_yolo[f1_macro_column].values
                epochs_axis_f1 = np.arange(1, len(f1_scores) + 1)
                
                plt.figure(figsize=(10, 6))
                plt.plot(epochs_axis_f1, f1_scores, label="F1-Macro (Validação)", color="#2ca02c", marker="s", markersize=4, linewidth=2)
                plt.xlabel("Épocas", fontsize=12)
                plt.ylabel("Score F1-Macro", fontsize=12)
                plt.title("Evolução Histórica do F1-Macro de Validação (YOLO)", fontsize=14, fontweight="bold")
                plt.legend(fontsize=11)
                plt.grid(True, linestyle="--", alpha=0.5)
                
                plt.savefig(run_save_dir / "results_f1_macro_custom.png", dpi=300, bbox_inches="tight")
                plt.close()
                print("✅ [SUCESSO] Gráfico 'results_f1_macro_custom.png' salvo com integridade total.")
                
        except Exception as e:
            print(f"⚠️ Erro ao gerar os gráficos customizados: {e}")

    # Limpeza obrigatória de memória
    run_path = str(run_save_dir)
    del model
    torch.cuda.empty_cache()

    # Dispara a avaliação final no conjunto de teste estático oculto
    dataset_test_path = os.path.join(dataset_path, "test")
    run_evaluation(
        run_path=run_path, 
        dataset_test_path=dataset_test_path, 
        target_threshold=0.5, 
        imgsz=imgsz
    )

    torch.cuda.empty_cache()
    return run_path

if __name__ == "__main__":
    run_training(loss_type="focal", alpha_focal=0.80, gamma_focal=2.0)