# train.py
import os
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from custom_yolo import WeightedClassificationTrainer

def run_training(dataset_path="../../dataset_yolo", modelo_base="../../yolov8n-cls.pt",
                 epochs=100, imgsz=224, batch=64, optimizer="AdamW", lr0=0.0005, patience=40):

    model_version = Path(modelo_base).stem.split("-cls")[0]
    curr_time_data = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{model_version}_{curr_time_data}_lr{lr0}_{optimizer}_res{imgsz}_ep{epochs}_pat{patience}"


    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Erro: A pasta '{dataset_path}' não foi encontrada.")

    print(f"--- Inicializando Treinamento com YOLO Classificação ---")
    print(f"Arquitetura: {modelo_base}")
    print(f"Identificador da Rodada: {run_name}\n")

    # 1. Carrega o modelo pré-treinado
    model = YOLO(modelo_base)

    # 2. Dispara o loop de treinamento
    model.train(
        data=dataset_path,
        project=os.path.abspath("runs"),  # Força salvar direto em runs/ sem o 'classify/' automático
        name=run_name,
        device=0,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        cos_lr=True,
        trainer=WeightedClassificationTrainer,
        workers=8,
        optimizer=optimizer,
        lr0=lr0,
        patience=patience,
        erasing=0.0,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.0,
        mixup=0.0,
        auto_augment=None,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    # Captura o caminho físico absoluto onde o YOLO salvou esta run específica
    run_path = str(model.trainer.save_dir)
    
    print("\n" + "=" * 60)
    print("Treinamento finalizado com sucesso!")
    print(f"Resultados salvos em: -> {run_path}")
    print("=" * 60)
    
    return run_path

# Mantém a retrocompatibilidade: se rodar 'python3 train.py' isolado, ele funciona normal
if __name__ == "__main__":
    run_training()