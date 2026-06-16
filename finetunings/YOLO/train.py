# train.py

import os
import random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from ultralytics import YOLO
from custom_yolo import WeightedClassificationTrainer

# =========================================================================
# 🪐 FUNÇÃO DE REPRODUCIBILIDADE E SEMENTES ESTÁVEIS
# =========================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Importações lazy para evitar dependências circulares de escopo
from evaluate import run_evaluation, find_optimal_threshold

def run_training(dataset_path="../../dataset_yolo", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, warmup_epochs=3, weight_decay=5e-4, momentum=0.937, imgsz=224, batch=64, optimizer="AdamW", lr0=5e-4, lrf=1e-2, freeze=None, patience=40):

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 🪐 Execução sequencial das duas frentes experimentais para a tabela do artigo
    STRATEGIES = ["Strategy_A_F1_Fixed", "Strategy_B_Loss_Tuned"]

    run_path = ""
    for strategy in STRATEGIES:
        print("\n" + "="*80)
        print(f"🚀 ATIVANDO EXPERIMENTO YOLO: {strategy.upper()}")
        print("="*80 + "\n")

        # Reseta sementes aleatórias para garantir igualdade matemática na inicialização
        set_seed(42)

        run_name = f"run_{curr_time_data}_{strategy}_{model_version}_freeze{freeze}_res{imgsz}"

        model = YOLO(modelo_base)
        
        # Dispara o ciclo de treinamento nativo do YOLO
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
            trainer=WeightedClassificationTrainer, # Sem label smoothing injetado internamente
            workers=8,
            optimizer=optimizer,
            lr0=lr0,
            lrf=lrf,
            patience=patience,
            freeze=freeze,
            
            # Augmentations bloqueadas e simétricas conformadas
            fliplr=0.5, flipud=0.5, translate=0.05, degrees=0.0, scale=0.0, erasing=0.0,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, auto_augment=None,
        )

        # 📥 Captura o caminho físico absoluto antes de desallocated o objeto model
        run_path = str(model.trainer.save_dir)
        
        # 🧼 REFINAMENTO DE VRAM: Deleta a estrutura de treino imediatamente para liberar memória
        del model
        torch.cuda.empty_cache()
        
        # =========================================================================
        # FLUXO CONCEITUAL DE LOGICA DE CORTE CONFORME A ESTRATÉGIA ATIVA
        # =========================================================================
        if strategy == "Strategy_A_F1_Fixed":
            optimal_th = 0.5
        else:
            # Estratégia B: Localiza a pasta 'val' para varrer o limiar ideal
            dataset_val_path = os.path.join(dataset_path, "val")
            optimal_th = find_optimal_threshold(model_path=os.path.join(run_path, "weights", "best.pt"), 
                                                dataset_val_path=dataset_val_path, 
                                                imgsz=imgsz, 
                                                run_path=run_path)

        # Dispara o teste cego definitivo livre de vazamento de dados
        dataset_test_path = os.path.join(dataset_path, "test")
        run_evaluation(run_path=run_path, dataset_test_path=dataset_test_path, target_threshold=optimal_th, strategy_name=strategy, imgsz=imgsz)

        # Garante a faxina de VRAM completa antes de passar para a próxima rodada
        torch.cuda.empty_cache()

    return run_path

if __name__ == "__main__":
    run_training()