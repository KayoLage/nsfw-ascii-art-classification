# train.py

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

def run_training(dataset_path="../../dataset_yolo_res224", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, warmup_epochs=3, weight_decay=5e-4, momentum=0.937, 
                 imgsz=224, batch=64, optimizer="AdamW", lr0=5e-4, lrf=1e-2, 
                 freeze=None, patience=40, label_smoothing=0.1,
                 loss_type="focal", alpha_focal=0.80, gamma_focal=2.0): # ➔ Novos Parâmetros Dinâmicos

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "="*80)
    print(f"🚀 INICIANDO TREINO YOLO - CONFIGURAÇÃO DE LOSS: {loss_type.upper()}")
    print("="*80 + "\n")

    set_seed(42)
    
    # Injeção cirúrgica de propriedades estáticas na classe do Trainer antes da chamada do modelo
    WeightedClassificationTrainer.loss_type = loss_type
    WeightedClassificationTrainer.alpha_focal = alpha_focal
    WeightedClassificationTrainer.gamma_focal = gamma_focal

    # Monta a nomenclatura da run contendo os detalhes exatos da Loss selecionada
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
        trainer=WeightedClassificationTrainer, # Utiliza nossa classe modificada
        workers=8,
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        patience=patience,
        freeze=freeze,
        label_smoothing=label_smoothing, 
        
        # Augmentations geométricas seguras para ASCII Art
        fliplr=0.0, flipud=0.0, translate=0.1, degrees=0.0, scale=0.15, erasing=0.2,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, auto_augment=None,
    )

    run_path = str(model.trainer.save_dir)
    
    del model
    torch.cuda.empty_cache()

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
    # Exemplo de chamada alternando para Cross Entropy ponderada por Raiz Quadrada:
    # run_training(loss_type="ce")
    
    # Chamada padrão utilizando a Focal Loss configurada com o Alpha correto para os seus 20%
    run_training(loss_type="focal", alpha_focal=0.80, gamma_focal=2.0)