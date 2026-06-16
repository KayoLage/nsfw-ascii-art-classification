import os
import random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from ultralytics import YOLO
from custom_yolo import WeightedClassificationTrainer
from evaluate import run_evaluation

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_training(dataset_path="../../dataset_yolo", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, warmup_epochs=3, weight_decay=5e-4, momentum=0.937, 
                 imgsz=224, batch=64, optimizer="AdamW", lr0=5e-4, lrf=1e-2, 
                 freeze=None, patience=40):

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "="*80)
    print(f"🚀 INICIANDO TREINO YOLO - OTIMIZAÇÃO FOCO: F1-MACRO")
    print("="*80 + "\n")

    set_seed(42)
    run_name = f"run_{curr_time_data}_{model_version}_freeze{freeze}_res{imgsz}"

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
        trainer=WeightedClassificationTrainer, 
        workers=8,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        patience=patience,
        freeze=freeze,
        
        # Augmentations geométricas seguras para ASCII Art
        fliplr=0.0, flipud=0.0, translate=0.1, degrees=0.0, scale=0.15, erasing=0.2,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, auto_augment=None,
    )

    # Captura a pasta de saída do experimento
    run_path = str(model.trainer.save_dir)
    
    del model
    torch.cuda.empty_cache()
    
    # Dispara o teste cego definitivo direto no limiar 0.5
    dataset_test_path = os.path.join(dataset_path, "test")
    run_evaluation(
        run_path=run_path, 
        dataset_test_path=dataset_test_path, 
        target_threshold=0.5, 
        strategy_name="F1_Macro_Fixed", 
        imgsz=imgsz
    )

    torch.cuda.empty_cache()
    return run_path

if __name__ == "__main__":
    run_training()