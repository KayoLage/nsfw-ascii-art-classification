# YOLO/train.py

import os
import sys
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from ultralytics import YOLO
from custom_yolo import WeightedClassificationTrainer
from data_augs import AugmentedClassificationDataset

# Mapeia as duas subpastas superiores para os subprocessos herdarem o caminho da raiz corretamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from set_global_seed import set_global_seed, SEED_GLOBAL 

def run_training(dataset_path="../../dataset_yolo_res224", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, warmup_epochs=3, weight_decay=5e-4, momentum=0.937,
                 imgsz=224, batch=32, optimizer="AdamW", lr0=5e-4, lrf=1e-2,
                 freeze=None, patience=40, label_smoothing=0.0,
                 loss_type="focal", alpha_focal=0.25, gamma_focal=2.0,
                 H_FLIP=0.00, V_FLIP=0.00, scale=0.10, rotate_p=0.00, crop_p=(0.0, 0.00), erasing_p=0.0, levels_p=0.0, exposure_p=0.0):

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    os.environ["YOLO_LOSS_TYPE"] = str(loss_type)
    os.environ["YOLO_ALPHA_FOCAL"] = str(alpha_focal)
    os.environ["YOLO_GAMMA_FOCAL"] = str(gamma_focal)

    # Guardando o dicionário completo para salvar no JSON colhendo a constante SEED_GLOBAL
    hyperparameters = {
        "dataset_path": dataset_path,
        "modelo_base": modelo_base,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "imgsz": imgsz,
        "batch": batch,
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "freeze": freeze,
        "patience": patience,
        "label_smoothing": label_smoothing,
        "loss_type": loss_type,
        "alpha_focal": alpha_focal,
        "gamma_focal": gamma_focal,
        "H_FLIP": H_FLIP,
        "V_FLIP": V_FLIP,
        "scale": scale,
        "rotate_p": rotate_p,
        "crop_p": crop_p,
        "erasing_p": erasing_p,
        "levels_p": levels_p,
        "exposure_p": exposure_p,
        "seed": SEED_GLOBAL
    }

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Força o reset completo e determinístico de hardware a cada nova execução do loop
    set_global_seed()

    # Injeção dinâmica direto nos motores do modelo e do dataset unificado
    WeightedClassificationTrainer.loss_type = loss_type
    WeightedClassificationTrainer.alpha_focal = alpha_focal
    WeightedClassificationTrainer.gamma_focal = gamma_focal
    
    AugmentedClassificationDataset.rotate_p = rotate_p
    AugmentedClassificationDataset.crop_p = crop_p 
    AugmentedClassificationDataset.erasing_p = erasing_p
    AugmentedClassificationDataset.levels_p = levels_p
    AugmentedClassificationDataset.exposure_p = exposure_p
    
    # Monta o nome da run de forma dinâmica
    run_name = f"run_{curr_time_data}_{model_version}_freeze{freeze}_res{imgsz}_loss_{loss_type}"

    if loss_type == "focal":
        run_name += f"_a{alpha_focal}_g{gamma_focal}"
    if label_smoothing != 0:
        run_name += f"_lbSmooth{label_smoothing}"

    p_crop = crop_p[0] if isinstance(crop_p, (tuple, list)) else crop_p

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
        fliplr=H_FLIP,
        flipud=V_FLIP,
        scale=scale, 
        erasing=0.0, 
        degrees=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, auto_augment=None,
        seed=SEED_GLOBAL  # 🟢 Alinha os motores internos primitivos do próprio Ultralytics
    )

    run_save_dir = Path(model.trainer.save_dir)
    
    # Salva o arquivo no diretório oficial pós-inicialização
    json_path = run_save_dir / "train_hyperparameters.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(hyperparameters, f, indent=4, ensure_ascii=False)
    print(f"🟩 [CONFIG] Dicionário completo de hiperparâmetros e níveis do YOLO salvo em: {json_path}")

    run_path = str(run_save_dir)
    del model
    torch.cuda.empty_cache()

    return run_path